"""Bounded repair of isolated IK spikes in retargeted qpos.

Retargeted clips fail the kinematic gates mostly on isolated frames where the IK jumped to another solution branch (well
under 1% of frames, runs of 1 to 12 frames). Those runs are detected with backward differences of the qpos against the
gates' limits and replaced by a quintic bridge between the last good frame before and the first good frame after. A
bridge must satisfy every kinematic limit; otherwise the run is widened up to a cap and finally left as it is and
reported, so a clip is never silently rewritten.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from holosoma_retargeting.cascaded_retargeting.bvh import Array
from holosoma_retargeting.cascaded_retargeting.motion import backward_difference, continuous_quaternions

ROOT_POS = slice(0, 3)
ROOT_QUAT = slice(3, 7)
JOINTS = slice(7, None)


def _quat_normalize(q: Array) -> Array:
    return np.asarray(q / np.linalg.norm(q, axis=-1, keepdims=True))


def _quat_conj(q: Array) -> Array:
    out = np.array(q, dtype=np.float64, copy=True)
    out[..., 1:] *= -1.0
    return out


def _quat_mul(a: Array, b: Array) -> Array:
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        axis=-1,
    )


def _quat_to_rotvec(q: Array) -> Array:
    q = _quat_normalize(np.asarray(q, dtype=np.float64))
    q = np.where(q[..., :1] < 0.0, -q, q)
    vector_norm = np.linalg.norm(q[..., 1:], axis=-1)
    angle = 2.0 * np.arctan2(vector_norm, np.clip(q[..., 0], -1.0, 1.0))
    scale = np.where(vector_norm > 1.0e-12, angle / np.maximum(vector_norm, 1.0e-12), 2.0)
    return np.asarray(q[..., 1:] * scale[..., None])


def _rotvec_to_quat(r: Array) -> Array:
    angle = np.linalg.norm(r, axis=-1)
    half = 0.5 * angle
    scale = np.where(angle > 1.0e-12, np.sin(half) / np.maximum(angle, 1.0e-12), 0.5)
    return np.concatenate((np.cos(half)[..., None], r * scale[..., None]), axis=-1)


def _root_angular_velocity(quat_wxyz: Array, fps: int) -> Array:
    q = continuous_quaternions(quat_wxyz)
    result = np.zeros((len(q), 3), dtype=np.float64)
    if len(q) > 1:
        result[1:] = _quat_to_rotvec(_quat_mul(q[1:], _quat_conj(q[:-1]))) * fps
        result[0] = result[1]
    return result


def kinematic_violations(qpos: Array, fps: int, limits: dict[str, float]) -> Array:
    """Per-frame mask of frames over any kinematic gate (velocity at t from t-1..t, acceleration from t-2..t)."""
    qpos = np.asarray(qpos, dtype=np.float64)
    root_lin_vel = backward_difference(qpos[:, ROOT_POS], fps)
    root_ang_vel = _root_angular_velocity(qpos[:, ROOT_QUAT], fps)
    joint_vel = backward_difference(qpos[:, JOINTS], fps)
    root_lin_acc = backward_difference(root_lin_vel, fps)
    root_ang_acc = backward_difference(root_ang_vel, fps)
    joint_acc = backward_difference(joint_vel, fps)
    bad = np.linalg.norm(root_lin_vel, axis=1) > limits["root_linear_speed_m_s"]
    bad |= np.linalg.norm(root_ang_vel, axis=1) > limits["root_angular_speed_rad_s"]
    bad |= np.max(np.abs(joint_vel), axis=1) > limits["actuated_joint_speed_rad_s"]
    bad |= np.linalg.norm(root_lin_acc, axis=1) > limits["root_linear_acceleration_m_s2"]
    bad |= np.linalg.norm(root_ang_acc, axis=1) > limits["root_angular_acceleration_rad_s2"]
    bad |= np.max(np.abs(joint_acc), axis=1) > limits["actuated_joint_acceleration_rad_s2"]
    return np.asarray(bad)


def _violation_runs(bad: Array, merge_gap: int) -> list[tuple[int, int]]:
    indices = np.flatnonzero(bad)
    if len(indices) == 0:
        return []
    runs = []
    start = previous = int(indices[0])
    for value in indices[1:]:
        index = int(value)
        if index - previous > merge_gap:
            runs.append((start, previous))
            start = index
        previous = index
    runs.append((start, previous))
    return runs


def _quintic(p0: Array, v0: Array, p1: Array, v1: Array, count: int, duration: float) -> Array:
    """Quintic Hermite bridge with zero end accelerations; interior points only."""
    tau = (np.arange(1, count + 1, dtype=np.float64) / (count + 1))[:, None]
    t3, t4, t5 = tau**3, tau**4, tau**5
    h0 = 1.0 - 10.0 * t3 + 15.0 * t4 - 6.0 * t5
    h1 = tau - 6.0 * t3 + 8.0 * t4 - 3.0 * t5
    h2 = 10.0 * t3 - 15.0 * t4 + 6.0 * t5
    h3 = -4.0 * t3 + 7.0 * t4 - 3.0 * t5
    return np.asarray(h0 * p0 + h1 * duration * v0 + h2 * p1 + h3 * duration * v1)


def _bridge(qpos: Array, a: int, b: int, fps: int, joint_lower: Array, joint_upper: Array) -> Array:
    """``qpos`` with frames a+1..b-1 replaced by a bridge from frame a to frame b."""
    out = np.array(qpos, dtype=np.float64, copy=True)
    count = b - a - 1
    if count <= 0:
        return out
    duration = (b - a) / fps
    va = (out[a] - out[a - 1]) * fps if a >= 1 else np.zeros(out.shape[1])
    vb = (out[b + 1] - out[b]) * fps if b + 1 < len(out) else np.zeros(out.shape[1])
    for part in (ROOT_POS, JOINTS):
        out[a + 1 : b, part] = _quintic(out[a, part], va[part], out[b, part], vb[part], count, duration)
    out[a + 1 : b, JOINTS] = np.clip(out[a + 1 : b, JOINTS], joint_lower, joint_upper)
    quats = continuous_quaternions(out[:, ROOT_QUAT])
    qa = quats[a]
    rb = _quat_to_rotvec(_quat_mul(quats[b], _quat_conj(qa)))
    wa = _quat_to_rotvec(_quat_mul(quats[a], _quat_conj(quats[a - 1]))) * fps if a >= 1 else np.zeros(3)
    wb = _quat_to_rotvec(_quat_mul(quats[b + 1], _quat_conj(quats[b]))) * fps if b + 1 < len(out) else np.zeros(3)
    rotvecs = _quintic(np.zeros(3), wa, rb, wb, count, duration)
    out[a + 1 : b, ROOT_QUAT] = _quat_normalize(_quat_mul(_rotvec_to_quat(rotvecs), qa))
    return out


def repair_kinematic_spikes(
    qpos: Array,
    *,
    fps: int,
    limits: dict[str, float],
    joint_lower: Array,
    joint_upper: Array,
    max_extension_frames: int = 12,
    merge_gap_frames: int = 2,
    max_passes: int = 3,
) -> tuple[Array, dict[str, Any]]:
    """Repair isolated kinematic spikes; frames outside bridged runs are returned bit-identical."""
    source = np.asarray(qpos, dtype=np.float64)
    frame_count = len(source)
    current = np.array(source, copy=True)
    before = kinematic_violations(current, fps, limits)
    segments: list[dict[str, Any]] = []
    unrepaired = 0
    for _ in range(max_passes):
        bad = kinematic_violations(current, fps, limits)
        runs = [
            run
            for run in _violation_runs(bad, merge_gap_frames)
            if not any(
                seg["run_start"] <= run[0] and run[1] <= seg["run_end"] and not seg["repaired"] for seg in segments
            )
        ]
        if not runs:
            break
        for run_start, run_end in runs:
            repaired = False
            attempt = current
            a_eff = b_eff = extension = 0
            for extension in range(max_extension_frames + 1):
                # speed[t] spans frames t-1..t and accel[t] spans t-2..t, so run_start-1 is the earliest frame
                # that can carry the jump.
                a = run_start - 2 - extension
                b = run_end + 1 + extension
                if a < 0 and b > frame_count - 1:
                    break
                if a < 0:
                    attempt = np.array(current, copy=True)
                    attempt[:b] = attempt[b]
                    a_eff, b_eff = 0, b
                elif b > frame_count - 1:
                    attempt = np.array(current, copy=True)
                    attempt[a + 1 :] = attempt[a]
                    a_eff, b_eff = a, frame_count - 1
                else:
                    attempt = _bridge(current, a, b, fps, joint_lower, joint_upper)
                    a_eff, b_eff = a, b
                window = slice(max(a_eff - 2, 0), min(b_eff + 3, frame_count))
                check = kinematic_violations(attempt[window], fps, limits)
                # The first two frames of the window difference against frames outside it.
                if not (check[2:].any() if window.start > 0 else check.any()):
                    repaired = True
                    break
            record: dict[str, Any] = {"run_start": int(run_start), "run_end": int(run_end), "repaired": repaired}
            if repaired:
                changed = np.flatnonzero(np.any(attempt != current, axis=1))
                record["bridged_start"] = int(changed.min()) if len(changed) else int(a_eff)
                record["bridged_end"] = int(changed.max()) if len(changed) else int(b_eff)
                record["extension"] = int(extension)
                current = attempt
            else:
                unrepaired += 1
            segments.append(record)
    after = kinematic_violations(current, fps, limits)
    changed_frames = np.flatnonzero(np.any(current != source, axis=1))
    joint_delta = np.abs(current[:, JOINTS] - source[:, JOINTS])
    root_pos_delta = np.linalg.norm(current[:, ROOT_POS] - source[:, ROOT_POS], axis=1)
    root_rot_delta = np.linalg.norm(
        _quat_to_rotvec(
            _quat_mul(_quat_normalize(current[:, ROOT_QUAT]), _quat_conj(_quat_normalize(source[:, ROOT_QUAT])))
        ),
        axis=1,
    )
    report = {
        "fps": int(fps),
        "frame_count": int(frame_count),
        "violation_frames_before": int(before.sum()),
        "violation_frames_after": int(after.sum()),
        "segment_count": len(segments),
        "unrepaired_segment_count": int(unrepaired),
        "repaired_frame_count": len(changed_frames),
        "repaired_frame_fraction": float(len(changed_frames) / max(frame_count, 1)),
        "max_joint_adjustment_rad": float(joint_delta.max()) if frame_count else 0.0,
        "max_root_position_adjustment_m": float(root_pos_delta.max()) if frame_count else 0.0,
        "max_root_rotation_adjustment_rad": float(root_rot_delta.max()) if frame_count else 0.0,
        "max_extension_frames": int(max_extension_frames),
        "segments": segments,
    }
    return current, report
