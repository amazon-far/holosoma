"""Source-contact model for QC: which bodies the human has on the ground, the root-height lift they allow, and the
hand-on-leg contacts that are exempt from the persistent self-collision gate.

For kneeling, lying, crawling or getting up, the knees, hands or torso carry the body while the feet are in the air.
The source motion decides which bodies are in contact (height above the clip's ground and speed), and every contacting
body that is near the ground caps how far the root may be lifted. Penetration stays a hard reject; floating is
checked per contact body.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from holosoma_retargeting.cascaded_retargeting.bvh import Array

# Source joint -> G1 body whose collision geometry touches the ground.
CONTACT_BODIES: dict[str, str] = {
    "LeftFoot": "left_ankle_roll_link",
    "RightFoot": "right_ankle_roll_link",
    "LeftShin": "left_knee_link",
    "RightShin": "right_knee_link",
    "LeftHand": "left_wrist_yaw_link",
    "RightHand": "right_wrist_yaw_link",
    "Hips": "pelvis",
    "Chest": "torso_link",
}
# Source joint-centre height above the ground below which the body counts as in contact.
SOURCE_CONTACT_HEIGHT_M: dict[str, float] = {
    "LeftFoot": 0.035,
    "RightFoot": 0.035,
    "LeftShin": 0.10,
    "RightShin": 0.10,
    "LeftHand": 0.06,
    "RightHand": 0.06,
    "Hips": 0.15,
    "Chest": 0.20,
}
SOURCE_CONTACT_SPEED_M_S = 0.25
# Robot geometry height under which a source-contact body is treated as supporting.
SUPPORT_MAX_HEIGHT_M: dict[str, float] = {
    "LeftFoot": 0.02,
    "RightFoot": 0.02,
    "LeftShin": 0.05,
    "RightShin": 0.05,
    "LeftHand": 0.05,
    "RightHand": 0.05,
    "Hips": 0.05,
    "Chest": 0.05,
}
# A source-contact body whose robot geometry is higher than this is floating.
FLOATING_HEIGHT_M: dict[str, float] = {
    "LeftFoot": 0.05,
    "RightFoot": 0.05,
    "LeftShin": 0.05,
    "RightShin": 0.05,
    "LeftHand": 0.08,
    "RightHand": 0.08,
    "Hips": 0.10,
    "Chest": 0.10,
}
# Bodies whose floating is a gate; the others are reported only.
GATED_FLOATING_BODIES = ("LeftFoot", "RightFoot", "LeftShin", "RightShin")

# Hands resting on the thighs or knees (kneeling, sitting) are genuine contact that the G1's thick thighs turn into
# 30-80 mm of "self-collision": such frames do not count toward the persistence gate (the depth cap still applies).
HAND_LEG_SOURCE_DISTANCE_M = 0.12
HAND_BODY_TOKENS = ("wrist_yaw_link",)
LEG_BODY_TOKENS = ("hip_roll_link", "knee_link")


def source_contacts_multi(positions_by_name: dict[str, Array], fps: int) -> dict[str, Any]:
    """Per-body source contact traces; the ground is the 1st percentile of the lowest contact joint."""
    names = [name for name in CONTACT_BODIES if name in positions_by_name]
    if not names:
        raise ValueError("no contact joints available")
    stack = np.stack([np.asarray(positions_by_name[name], dtype=np.float64) for name in names])
    if stack.ndim != 3 or stack.shape[2] != 3 or not np.isfinite(stack).all():
        raise ValueError("contact joint positions must be finite (N, T, 3) traces")
    ground_z = float(np.quantile(np.min(stack[:, :, 2], axis=0), 0.01))
    contacts = {}
    for index, name in enumerate(names):
        positions = stack[index]
        speed = np.zeros(len(positions), dtype=np.float64)
        if len(positions) > 1:
            speed[1:] = np.linalg.norm(np.diff(positions, axis=0), axis=1) * fps
            speed[0] = speed[1]
        contacts[name] = (positions[:, 2] <= ground_z + SOURCE_CONTACT_HEIGHT_M[name]) & (
            speed <= SOURCE_CONTACT_SPEED_M_S
        )
    return {"ground_z_m": ground_z, "bodies": names, "contacts": contacts}


def contact_aware_root_z_correction(
    all_min_z: Array,
    body_min_z: dict[str, Array],
    source_contact: dict[str, Array],
    *,
    target_clearance_m: float,
    airborne_clearance_m: float,
    fps: int,
    max_correction_m: float,
    max_velocity_m_s: float,
    max_acceleration_m_s2: float,
    penetration_tolerance_m: float = 0.0,
) -> tuple[Array, dict[str, Any]]:
    """Root-Z lift that clears the ground, capped by every source-contact body that is supporting.

    A supporting body may rise until it would count as floating. Frames that need more than the cap by at most
    ``penetration_tolerance_m`` are clipped to the cap; more than that raises. The lift is then smoothed so it changes
    no faster than the velocity and acceleration bounds allow.
    """
    all_min_z = np.asarray(all_min_z, dtype=np.float64)
    frame_count = len(all_min_z)
    required = np.maximum(0.0, target_clearance_m - all_min_z)
    cap = np.full(frame_count, max_correction_m, dtype=np.float64)
    support_counts = np.zeros(frame_count, dtype=np.int64)
    nonfoot_support = np.zeros(frame_count, dtype=np.int64)
    capping_body = np.full(frame_count, "", dtype=object)
    for name, values in body_min_z.items():
        contact = np.asarray(source_contact.get(name, np.zeros(frame_count, dtype=bool)), dtype=bool)
        z = np.asarray(values, dtype=np.float64)
        supporting = contact & (z <= SUPPORT_MAX_HEIGHT_M[name])
        ceiling = max(float(airborne_clearance_m), FLOATING_HEIGHT_M[name])
        body_cap = np.where(supporting, np.maximum(0.0, ceiling - z), max_correction_m)
        capping_body[body_cap < cap] = name
        cap = np.minimum(cap, body_cap)
        support_counts += supporting.astype(np.int64)
        if name not in ("LeftFoot", "RightFoot"):
            nonfoot_support += supporting.astype(np.int64)
    shortfall = required - cap
    over = shortfall > 1.0e-9
    hard = shortfall > penetration_tolerance_m + 1.0e-9
    if np.any(hard):
        first = int(np.flatnonzero(hard)[0])
        raise ValueError(
            "root-Z projection required lift exceeds contact-aware support cap: "
            f"frame={first} required={required[first]:.9f} cap={cap[first]:.9f} "
            f"capping_body={capping_body[first]} count={int(np.count_nonzero(hard))}"
        )
    clipped_frames = int(np.count_nonzero(over))
    max_residual = float(np.max(shortfall[over])) if clipped_frames else 0.0
    step = min(max_velocity_m_s / fps, max_acceleration_m_s2 / (2.0 * fps * fps))
    correction = np.minimum(required, cap)
    for index in range(1, frame_count):
        correction[index] = max(correction[index], correction[index - 1] - step)
    for index in range(frame_count - 2, -1, -1):
        correction[index] = max(correction[index], correction[index + 1] - step)
    correction = np.minimum(correction, cap + penetration_tolerance_m)
    corrected = correction > 1.0e-12
    max_step = float(np.max(np.abs(np.diff(correction)))) if frame_count > 1 else 0.0
    max_acceleration = float(np.max(np.abs(np.diff(correction, n=2)))) * fps * fps if frame_count > 2 else 0.0
    report = {
        "mode": "contact_aware",
        "applied": bool(np.any(corrected)),
        "corrected_frame_count": int(np.count_nonzero(corrected)),
        "max_correction_m": float(np.max(correction)),
        "max_correction_step_m": max_step,
        "max_correction_velocity_m_s": max_step * fps,
        "max_correction_acceleration_m_s2": max_acceleration,
        "frames_with_nonfoot_support": int(np.count_nonzero(nonfoot_support)),
        "frames_without_support": int(np.count_nonzero(support_counts == 0)),
        "support_bodies": sorted(body_min_z),
        "clipped_frame_count": clipped_frames,
        "max_residual_penetration_m": max_residual,
        "penetration_tolerance_m": float(penetration_tolerance_m),
    }
    return correction, report


def floating_metrics(contact: Array, height: Array, threshold_m: float) -> dict[str, float | int]:
    contact = np.asarray(contact, dtype=bool)
    floating = contact & (np.asarray(height, dtype=np.float64) > threshold_m)
    contact_count = int(np.count_nonzero(contact))
    floating_count = int(np.count_nonzero(floating))
    return {
        "contact_frame_count": contact_count,
        "floating_frame_count": floating_count,
        "floating_contact_fraction": floating_count / contact_count if contact_count else 0.0,
        "max_consecutive_floating_frames": maximum_true_run(floating),
        "floating_height_threshold_m": threshold_m,
    }


def floating_by_body(source_contact: dict[str, Array], body_min_z: dict[str, Array]) -> dict[str, dict[str, Any]]:
    out = {}
    for name, values in body_min_z.items():
        z = np.asarray(values)
        contact = np.asarray(source_contact.get(name, np.zeros(len(z), dtype=bool)), dtype=bool)
        out[name] = {**floating_metrics(contact, z, FLOATING_HEIGHT_M[name]), "gated": name in GATED_FLOATING_BODIES}
    return out


def maximum_true_run(values: Array) -> int:
    values = np.asarray(values, dtype=bool)
    if values.ndim != 1:
        raise ValueError("boolean trace must be one-dimensional")
    maximum = current = 0
    for value in values:
        current = current + 1 if value else 0
        maximum = max(maximum, current)
    return maximum


def _point_segment_distance(points: Array, a: Array, b: Array) -> Array:
    ab = b - a
    denominator = np.maximum(np.sum(ab * ab, axis=-1), 1.0e-12)
    t = np.clip(np.sum((points - a) * ab, axis=-1) / denominator, 0.0, 1.0)
    return np.asarray(np.linalg.norm(points - (a + t[:, None] * ab), axis=-1))


def source_hand_leg_contacts(positions_by_name: dict[str, Array]) -> dict[str, Array]:
    """Per hand: frames where the source hand is within ``HAND_LEG_SOURCE_DISTANCE_M`` of a thigh or shin axis."""
    positions = {name: np.asarray(value, dtype=np.float64) for name, value in positions_by_name.items()}
    segments = []
    for side in ("Left", "Right"):
        if f"{side}Leg" in positions and f"{side}Shin" in positions:
            segments.append((positions[f"{side}Leg"], positions[f"{side}Shin"]))
        if f"{side}Shin" in positions and f"{side}Foot" in positions:
            segments.append((positions[f"{side}Shin"], positions[f"{side}Foot"]))
    out: dict[str, Array] = {}
    for hand in ("LeftHand", "RightHand"):
        if hand not in positions or not segments:
            continue
        near = np.zeros(len(positions[hand]), dtype=bool)
        for a, b in segments:
            near |= _point_segment_distance(positions[hand], a, b) <= HAND_LEG_SOURCE_DISTANCE_M
        out[hand] = near
    return out


def hand_leg_pair(body_a: str, body_b: str) -> str | None:
    """``LeftHand``/``RightHand`` when the body pair is a hand against a thigh or shin."""
    for hand_body, leg_body in ((body_a, body_b), (body_b, body_a)):
        if any(token in hand_body for token in HAND_BODY_TOKENS) and any(
            token in leg_body for token in LEG_BODY_TOKENS
        ):
            return "LeftHand" if hand_body.startswith("left") else "RightHand"
    return None
