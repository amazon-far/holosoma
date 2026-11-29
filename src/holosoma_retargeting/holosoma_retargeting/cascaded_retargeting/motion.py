"""Retargeted qpos -> Holosoma motion arrays (the ``MotionLoader`` NPZ schema, 30 G1 bodies at 50 Hz)."""

from __future__ import annotations

import io
from fractions import Fraction
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from holosoma_retargeting.cascaded_retargeting.bvh import Array

FPS = 50
BODY_NAMES = (
    "pelvis",
    "left_hip_pitch_link",
    "left_hip_roll_link",
    "left_hip_yaw_link",
    "left_knee_link",
    "left_ankle_pitch_link",
    "left_ankle_roll_link",
    "right_hip_pitch_link",
    "right_hip_roll_link",
    "right_hip_yaw_link",
    "right_knee_link",
    "right_ankle_pitch_link",
    "right_ankle_roll_link",
    "waist_yaw_link",
    "waist_roll_link",
    "torso_link",
    "left_shoulder_pitch_link",
    "left_shoulder_roll_link",
    "left_shoulder_yaw_link",
    "left_elbow_link",
    "left_wrist_roll_link",
    "left_wrist_pitch_link",
    "left_wrist_yaw_link",
    "right_shoulder_pitch_link",
    "right_shoulder_roll_link",
    "right_shoulder_yaw_link",
    "right_elbow_link",
    "right_wrist_roll_link",
    "right_wrist_pitch_link",
    "right_wrist_yaw_link",
)
KEYS = (
    "fps",
    "joint_pos",
    "joint_vel",
    "body_pos_w",
    "body_quat_w",
    "body_lin_vel_w",
    "body_ang_vel_w",
    "joint_names",
    "body_names",
)


def backward_difference(values: Array, fps: int = FPS) -> Array:
    """``(v[t] - v[t-1]) * fps``; the first frame repeats the second."""
    result = np.zeros_like(values)
    if len(values) > 1:
        result[1:] = np.diff(values, axis=0) * fps
        result[0] = result[1]
    return result


def continuous_quaternions(quat_wxyz: Array) -> Array:
    """Each quaternion's sign chosen to stay in the hemisphere of the previous one."""
    result = np.asarray(quat_wxyz, dtype=np.float64).copy()
    for index in range(1, len(result)):
        if np.dot(result[index - 1], result[index]) < 0.0:
            result[index] *= -1.0
    return result


def resample_qpos(qpos: Array, source_fps: float = FPS, target_fps: int = FPS) -> Array:
    """Linear interpolation of positions and joints, SLERP of the root quaternion.

    The corpus clips passed through this at 50 -> 50 Hz too, so their root quaternions carry the SLERP's rounding.
    """
    qpos = np.asarray(qpos, dtype=np.float64)
    if qpos.ndim != 2 or qpos.shape[1] != 36 or len(qpos) < 1:
        raise ValueError(f"invalid qpos shape: {qpos.shape}")
    if not np.isfinite(qpos).all():
        raise ValueError("qpos contains non-finite values")
    if len(qpos) == 1:
        return qpos.copy()
    source_rate = Fraction(str(float(source_fps)))
    target_count = (len(qpos) - 1) * target_fps * source_rate.denominator // source_rate.numerator + 1
    source_times = np.arange(len(qpos), dtype=np.float64) / float(source_fps)
    target_times = np.arange(target_count, dtype=np.float64) / float(target_fps)
    result = np.empty((target_count, qpos.shape[1]), dtype=np.float64)
    for column in (0, 1, 2, *range(7, qpos.shape[1])):
        result[:, column] = np.interp(target_times, source_times, qpos[:, column])
    rotations = Rotation.from_quat(continuous_quaternions(qpos[:, 3:7])[:, (1, 2, 3, 0)])
    result[:, 3:7] = Slerp(source_times, rotations)(target_times).as_quat()[:, (3, 0, 1, 2)]
    return result


def _shortest_arc_angular_velocity(quat_wxyz: Array, fps: int) -> Array:
    quaternions = continuous_quaternions(quat_wxyz)
    result = np.zeros((len(quaternions), 3), dtype=np.float64)
    for index in range(1, len(quaternions)):
        w0, x0, y0, z0 = quaternions[index - 1]
        w1, x1, y1, z1 = quaternions[index]
        relative = np.asarray(
            (
                w1 * w0 + x1 * x0 + y1 * y0 + z1 * z0,
                -w1 * x0 + x1 * w0 - y1 * z0 + z1 * y0,
                -w1 * y0 + x1 * z0 + y1 * w0 - z1 * x0,
                -w1 * z0 - x1 * y0 + y1 * x0 + z1 * w0,
            ),
            dtype=np.float64,
        )
        relative /= np.linalg.norm(relative)
        vector_norm = np.linalg.norm(relative[1:])
        if vector_norm > 1.0e-12:
            angle = 2.0 * np.arctan2(vector_norm, np.clip(relative[0], -1.0, 1.0))
            result[index] = relative[1:] / vector_norm * angle * fps
    if len(result) > 1:
        result[0] = result[1]
    return result


def angular_velocity(quat_wxyz: Array, fps: int = FPS) -> Array:
    """World-frame angular velocity of the shortest arc between consecutive frames; the first frame repeats the second.

    ``quat_wxyz`` is ``(frames, 4)`` or ``(frames, bodies, 4)``.
    """
    quaternions = np.asarray(quat_wxyz, dtype=np.float64)
    if quaternions.ndim == 2:
        return _shortest_arc_angular_velocity(quaternions, fps)
    return np.stack(
        [_shortest_arc_angular_velocity(quaternions[:, body], fps) for body in range(quaternions.shape[1])], axis=1
    )


class HolosomaMotionWriter:
    """Forward kinematics and finite-difference velocities of qpos on the G1 scene the retargeting ran on."""

    def __init__(self, scene_xml: Path) -> None:
        self.model = mujoco.MjModel.from_xml_path(str(scene_xml))
        self.data = mujoco.MjData(self.model)
        self.body_ids = []
        for name in BODY_NAMES:
            body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
            if body < 0:
                raise ValueError(f"{scene_xml}: missing body {name}")
            self.body_ids.append(body)
        if self.model.nq != 36 or self.model.jnt_type[0] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError(f"{scene_xml}: expected a floating-base G1 with 29 joints")
        self.joint_names = tuple(
            mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, joint) for joint in range(1, self.model.njnt)
        )

    def forward(self, qpos: Array) -> tuple[Array, Array]:
        positions = np.zeros((len(qpos), len(self.body_ids), 3))
        quaternions = np.zeros((len(qpos), len(self.body_ids), 4))
        for frame, values in enumerate(np.asarray(qpos, dtype=np.float64)):
            self.data.qpos[:] = values
            self.data.qvel[:] = 0.0
            mujoco.mj_forward(self.model, self.data)
            positions[frame] = self.data.xpos[self.body_ids]
            quaternions[frame] = self.data.xquat[self.body_ids]
        return positions, quaternions

    def arrays(self, qpos: Array) -> dict[str, Array]:
        qpos = resample_qpos(qpos)
        body_pos, body_quat = self.forward(qpos)
        joint_vel = np.concatenate(
            (backward_difference(qpos[:, :3]), angular_velocity(qpos[:, 3:7]), backward_difference(qpos[:, 7:])), axis=1
        )
        return {
            "fps": np.asarray(FPS, dtype=np.int64),
            "joint_pos": qpos.astype(np.float32),
            "joint_vel": joint_vel.astype(np.float32),
            "body_pos_w": body_pos.astype(np.float32),
            "body_quat_w": body_quat.astype(np.float32),
            "body_lin_vel_w": backward_difference(body_pos).astype(np.float32),
            "body_ang_vel_w": angular_velocity(body_quat).astype(np.float32),
            "joint_names": np.asarray(self.joint_names),
            "body_names": np.asarray(BODY_NAMES),
        }

    def validate(self, arrays: dict[str, Array]) -> dict[str, float | int]:
        """Structural checks on the stored (float32) arrays: finite values, quaternion norms and joint limits."""
        if tuple(arrays) != KEYS:
            raise ValueError(f"unexpected motion keys {tuple(arrays)}")
        for key in KEYS[1:7]:
            if not np.isfinite(arrays[key]).all():
                raise ValueError(f"{key} contains non-finite values")
        joint_pos = np.asarray(arrays["joint_pos"], dtype=np.float64)
        frames = len(joint_pos)
        if frames < 2 or joint_pos.shape[1] != 36 or arrays["body_pos_w"].shape != (frames, len(BODY_NAMES), 3):
            raise ValueError("motion arrays have inconsistent shapes")
        lower = self.model.jnt_range[1:, 0]
        upper = self.model.jnt_range[1:, 1]
        joints = joint_pos[:, 7:]
        violation = np.maximum(np.maximum(lower - joints, joints - upper), 0.0)
        return {
            "frames": frames,
            "fps": FPS,
            "max_root_quaternion_norm_error": float(np.max(np.abs(np.linalg.norm(joint_pos[:, 3:7], axis=1) - 1.0))),
            "max_body_quaternion_norm_error": float(
                np.max(np.abs(np.linalg.norm(np.asarray(arrays["body_quat_w"], dtype=np.float64), axis=2) - 1.0))
            ),
            "max_joint_limit_violation_rad": float(np.max(violation)),
        }


def npz_bytes(arrays: dict[str, Array]) -> bytes:
    stream = io.BytesIO()
    ordered: dict[str, Any] = {key: arrays[key] for key in KEYS}
    np.savez_compressed(stream, **ordered)
    return stream.getvalue()
