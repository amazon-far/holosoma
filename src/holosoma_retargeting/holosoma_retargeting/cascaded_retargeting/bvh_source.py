"""Source motion packages: loading, frame calibration, the 50 Hz timeline, retargeting targets and source contacts."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from holosoma_retargeting.cascaded_retargeting import bvh, soma_assets
from holosoma_retargeting.cascaded_retargeting.bvh import Array
from holosoma_retargeting.cascaded_retargeting.motion import continuous_quaternions
from holosoma_retargeting.cascaded_retargeting.support import (
    CONTACT_BODIES,
    source_contacts_multi,
    source_hand_leg_contacts,
)

TARGET_FPS = 50
SOURCE_JOINT_COUNT = 55
BVH_NAME = "motion_actor.bvh"
METADATA_NAME = "metadata.json"

# Source joint names -> the soma-retargeter skeleton names the G1 tables are written for.
JOINT_RENAMES = {
    "Spine2": "Chest",
    "LeftUpLeg": "LeftLeg",
    "LeftLeg": "LeftShin",
    "RightUpLeg": "RightLeg",
    "RightLeg": "RightShin",
}
TARGET_NAMES = (
    "Hips",
    "Chest",
    "LeftLeg",
    "RightLeg",
    "LeftShin",
    "RightShin",
    "LeftFoot",
    "RightFoot",
    "LeftArm",
    "RightArm",
    "LeftForeArm",
    "RightForeArm",
    "LeftHand",
    "RightHand",
)
REQUIRED_JOINTS = frozenset((*TARGET_NAMES, "LeftToeBase", "RightToeBase"))
ANATOMICAL_JOINTS = frozenset(
    (*REQUIRED_JOINTS, "Neck1", "LeftHandMiddle1", "RightHandMiddle1"),
)
_ZUP_FROM_YUP = np.asarray(((1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.0, 1.0, 0.0)), dtype=np.float64)


@dataclasses.dataclass(frozen=True)
class SourcePackage:
    """One motion package: ``<motion_id>/motion_actor.bvh`` and ``<motion_id>/metadata.json``."""

    motion_id: str
    bvh_path: Path
    metadata: dict[str, Any]
    sha256: str
    frames: int
    fps: float

    @property
    def mirrored(self) -> bool:
        return bool(self.metadata.get("mirrored", False))


@dataclasses.dataclass(frozen=True)
class SourceTargets:
    """Per-frame retargeting targets on the 50 Hz timeline plus the source contact traces QC needs."""

    frames: list[dict[str, list[Array]]]
    contacts: dict[str, Array]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_package(directory: Path) -> SourcePackage:
    bvh_path = directory / BVH_NAME
    metadata_path = directory / METADATA_NAME
    if not bvh_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError(f"{directory}: expected {BVH_NAME} and {METADATA_NAME}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    motion_id = str(metadata.get("motion_id", ""))
    if motion_id != directory.name or metadata.get("frame_lu") != f"{metadata.get('frame')}-{metadata.get('lu')}":
        raise ValueError(f"{metadata_path}: motion_id/frame/lu do not match the package directory")
    frames, frame_time = bvh.read_timing(bvh_path)
    fps = 1.0 / frame_time
    if frames != int(metadata["frame_count"]):
        raise ValueError(f"{bvh_path}: {frames} frames, metadata lists {metadata['frame_count']}")
    if not np.isclose(fps, float(metadata["fps"]), rtol=0.0, atol=0.02):
        raise ValueError(f"{bvh_path}: {fps} Hz, metadata lists {metadata['fps']}")
    height_m = float(metadata["actor_metadata"]["height_cm"]) * 0.01
    if not 1.2 <= height_m <= 2.2:
        raise ValueError(f"{metadata_path}: implausible actor height {height_m} m")
    return SourcePackage(motion_id, bvh_path, metadata, _sha256(bvh_path), frames, fps)


def find_packages(root: Path) -> list[Path]:
    """Package directories under ``root`` (a package itself, or any tree of them)."""
    if (root / BVH_NAME).is_file():
        return [root]
    return sorted(path.parent for path in root.rglob(BVH_NAME))


def target_sample_times(frame_count: int, source_fps: float, target_fps: int = TARGET_FPS) -> Array:
    """Times of the 50 Hz samples that fit inside the source clip, starting at its first frame."""
    if frame_count < 1 or not np.isfinite(source_fps) or source_fps <= 0.0:
        raise ValueError("source frame count and FPS must be positive")
    if frame_count == 1:
        return np.zeros(1, dtype=np.float64)
    duration = (frame_count - 1) / source_fps
    count = int(np.floor(duration * target_fps + 1.0e-9)) + 1
    return np.arange(count, dtype=np.float64) / target_fps


def normalized_continuous_quaternions(quaternions: Array) -> Array:
    """Normalized quaternions with each sign chosen to stay in the hemisphere of the previous one."""
    result = np.asarray(quaternions, dtype=np.float64).copy()
    norms = np.linalg.norm(result, axis=1, keepdims=True)
    if np.any(norms <= 1.0e-12):
        raise ValueError("source animation contains a zero quaternion")
    result /= norms
    return continuous_quaternions(result)


def resample_vectors(values: Array, source_fps: float, target_fps: int = TARGET_FPS) -> Array:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim < 2 or len(values) < 1 or not np.isfinite(values).all():
        raise ValueError(f"invalid vector samples: {values.shape}")
    target_times = target_sample_times(len(values), source_fps, target_fps)
    if len(values) == 1:
        return values.copy()
    source_times = np.arange(len(values), dtype=np.float64) / source_fps
    flattened = values.reshape(len(values), -1)
    result = np.empty((len(target_times), flattened.shape[1]), dtype=np.float64)
    for column in range(flattened.shape[1]):
        result[:, column] = np.interp(target_times, source_times, flattened[:, column])
    return result.reshape((len(target_times), *values.shape[1:]))


def resample_quaternions_wxyz(values: Array, source_fps: float, target_fps: int = TARGET_FPS) -> Array:
    values = normalized_continuous_quaternions(values)
    target_times = target_sample_times(len(values), source_fps, target_fps)
    if len(values) == 1:
        return values.copy()
    source_times = np.arange(len(values), dtype=np.float64) / source_fps
    target_xyzw = Slerp(source_times, Rotation.from_quat(values[:, (1, 2, 3, 0)]))(target_times).as_quat()
    return np.asarray(target_xyzw[:, (3, 0, 1, 2)])


def yup_to_zup_positions(values_cm: Array) -> Array:
    """Y-up centimetres -> Z-up metres."""
    return np.asarray((np.asarray(values_cm, dtype=np.float64) @ _ZUP_FROM_YUP.T) * 0.01)


def yup_to_zup_quaternions_wxyz(values: Array) -> Array:
    source = Rotation.from_quat(normalized_continuous_quaternions(values)[:, (1, 2, 3, 0)])
    return np.asarray((Rotation.from_matrix(_ZUP_FROM_YUP) * source).as_quat()[:, (3, 0, 1, 2)])


def _normalized(values: Array, label: str) -> Array:
    norms = np.linalg.norm(values, axis=-1, keepdims=True)
    if np.any(norms <= 1.0e-8):
        raise ValueError(f"cannot construct anatomical frame: degenerate {label}")
    return np.asarray(values / norms)


def _orthonormal_frames(primary: Array, secondary_hint: Array, fallback_hint: Array, label: str) -> Array:
    x_axis = _normalized(primary, f"{label} primary axis")
    y_axis = secondary_hint - (np.sum(secondary_hint * x_axis, axis=-1, keepdims=True) * x_axis)
    degenerate = np.linalg.norm(y_axis, axis=-1) <= 1.0e-8
    if np.any(degenerate):
        fallback = fallback_hint - (np.sum(fallback_hint * x_axis, axis=-1, keepdims=True) * x_axis)
        y_axis[degenerate] = fallback[degenerate]
    y_axis = _normalized(y_axis, f"{label} secondary axis")
    z_axis = _normalized(np.cross(x_axis, y_axis), f"{label} tertiary axis")
    y_axis = np.cross(z_axis, x_axis)
    return np.stack((x_axis, y_axis, z_axis), axis=-1)


def anatomical_joint_frames(global_positions: Array, joint_names: tuple[str, ...]) -> dict[str, Array]:
    """Per-joint frames built from limb directions: x along the bone, y from the body's lateral/vertical axes."""
    positions = np.asarray(global_positions, dtype=np.float64)
    if positions.ndim == 2:
        positions = positions[None]
    if positions.ndim != 3 or positions.shape[2] != 3:
        raise ValueError(f"invalid global-position shape: {positions.shape}")
    if len(joint_names) != positions.shape[1] or len(joint_names) != len(set(joint_names)):
        raise ValueError("joint names must be unique and match the position array")
    index = {name: joint_index for joint_index, name in enumerate(joint_names)}
    missing = sorted(ANATOMICAL_JOINTS - index.keys())
    if missing:
        raise ValueError(f"anatomical frame construction is missing joints: {missing}")

    def at(name: str) -> Array:
        return np.asarray(positions[:, index[name]])

    constant_x = np.broadcast_to((1.0, 0.0, 0.0), (len(positions), 3))
    constant_y = np.broadcast_to((0.0, 1.0, 0.0), (len(positions), 3))
    hips = _orthonormal_frames(at("LeftLeg") - at("RightLeg"), at("Chest") - at("Hips"), constant_y, "hips")
    chest = _orthonormal_frames(at("LeftArm") - at("RightArm"), at("Neck1") - at("Chest"), hips[:, :, 1], "chest")
    frames = {"Hips": hips, "Chest": chest}
    for side in ("Left", "Right"):
        frames[f"{side}Arm"] = _orthonormal_frames(
            at(f"{side}ForeArm") - at(f"{side}Arm"), chest[:, :, 2], hips[:, :, 1], f"{side.lower()} upper arm"
        )
        frames[f"{side}ForeArm"] = _orthonormal_frames(
            at(f"{side}Hand") - at(f"{side}ForeArm"), chest[:, :, 2], hips[:, :, 1], f"{side.lower()} forearm"
        )
        frames[f"{side}Hand"] = _orthonormal_frames(
            at(f"{side}HandMiddle1") - at(f"{side}Hand"), chest[:, :, 1], chest[:, :, 2], f"{side.lower()} hand"
        )
        frames[f"{side}Leg"] = _orthonormal_frames(
            at(f"{side}Shin") - at(f"{side}Leg"), hips[:, :, 2], constant_x, f"{side.lower()} upper leg"
        )
        frames[f"{side}Shin"] = _orthonormal_frames(
            at(f"{side}Foot") - at(f"{side}Shin"), hips[:, :, 2], constant_x, f"{side.lower()} shin"
        )
        frames[f"{side}Foot"] = _orthonormal_frames(
            at(f"{side}ToeBase") - at(f"{side}Foot"), hips[:, :, 1], hips[:, :, 0], f"{side.lower()} foot"
        )
    return frames


def rest_positions(offsets: Array, parents: Array) -> Array:
    """Joint positions of the rest skeleton: the ``OFFSET`` chain with every rotation at identity."""
    positions = np.empty_like(np.asarray(offsets, dtype=np.float64))
    for joint, parent in enumerate(parents):
        if parent < 0:
            positions[joint] = offsets[joint]
        else:
            positions[joint] = positions[parent] + offsets[joint]
    return positions


def joint_orientation_offsets(
    rest: Array, joint_names: tuple[str, ...], frame_offsets: dict[str, Array]
) -> dict[str, Array]:
    """Per-joint rotation that maps this skeleton's rest joint frames onto the reference skeleton's joint frames."""
    calibrated_joints = soma_assets.tables().calibrated_joints
    if set(frame_offsets) != set(calibrated_joints):
        raise ValueError("canonical joint-frame offsets are incomplete")
    frames = anatomical_joint_frames(rest, joint_names)
    return {
        name: np.asarray(frames[name][0] @ np.asarray(frame_offsets[name], dtype=np.float64))
        for name in calibrated_joints
    }


def foot_ground_z(left: Array, right: Array) -> float:
    """The ground height estimated from the feet alone: the 1st percentile of both foot heights."""
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    if left.shape != right.shape or left.ndim != 2 or left.shape[1] != 3:
        raise ValueError(f"foot position shapes do not match: {left.shape}/{right.shape}")
    if len(left) < 1 or not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("foot position traces are empty or non-finite")
    return float(np.quantile(np.concatenate((left[:, 2], right[:, 2])), 0.01))


def retarget_targets(package: SourcePackage) -> SourceTargets:
    """Calibrated, Z-up, 50 Hz position/orientation targets for the 14 tracked joints, and the source contacts.

    The source's native joint rotations are kept; one static rotation per joint, derived from the rest skeleton and the
    reference skeleton's rest pose, maps them onto the joint frames the G1 tables expect.
    """
    motion = bvh.read_bvh(package.bvh_path)
    if len(motion.names) != SOURCE_JOINT_COUNT or len(set(motion.names)) != SOURCE_JOINT_COUNT:
        raise ValueError(f"the source must have {SOURCE_JOINT_COUNT} unique articulated joints")
    if motion.frame_count != package.frames:
        raise ValueError(f"{package.bvh_path}: frame count changed between header and motion block")
    names = tuple(JOINT_RENAMES.get(name, name) for name in motion.names)
    if len(set(names)) != len(names):
        raise ValueError("source joint renames are not unique")
    index = {name: position for position, name in enumerate(names)}
    missing = sorted(REQUIRED_JOINTS - index.keys())
    if missing:
        raise ValueError(f"the source is missing joints: {missing}")

    # The translation channels are complete local translations; OFFSET only describes the rest skeleton.
    global_positions_cm, global_rotations = bvh.forward_kinematics(motion)
    offsets = joint_orientation_offsets(
        rest_positions(motion.offsets, motion.parents),
        names,
        soma_assets.tables().zero_pose_frame_offsets,
    )
    resampled: dict[str, tuple[Array, Array]] = {}
    for name in TARGET_NAMES:
        joint = index[name]
        positions = resample_vectors(yup_to_zup_positions(global_positions_cm[:, joint]), package.fps)
        calibrated = global_rotations[:, joint] @ offsets[name]
        orientation_wxyz = Rotation.from_matrix(calibrated).as_quat()[:, (3, 0, 1, 2)]
        orientations = resample_quaternions_wxyz(yup_to_zup_quaternions_wxyz(orientation_wxyz), package.fps)
        resampled[name] = (positions, orientations)

    frame_count = len(resampled["Hips"][0])
    frames = [
        {name: [values[0][frame], values[1][frame]] for name, values in resampled.items()}
        for frame in range(frame_count)
    ]
    positions_by_name = {name: values[0] for name, values in resampled.items()}
    ground_z = foot_ground_z(positions_by_name["LeftFoot"], positions_by_name["RightFoot"])
    contacts: dict[str, Any] = {"ground_z_m": ground_z}
    multi = source_contacts_multi({name: positions_by_name[name] for name in CONTACT_BODIES}, TARGET_FPS)
    contacts["contact_bodies"] = np.asarray(multi["bodies"])
    contacts["contact_matrix"] = np.stack([multi["contacts"][body] for body in multi["bodies"]])
    hand_leg = source_hand_leg_contacts(positions_by_name)
    contacts["hand_leg_bodies"] = np.asarray(sorted(hand_leg))
    contacts["hand_leg_matrix"] = (
        np.stack([hand_leg[hand] for hand in sorted(hand_leg)]) if hand_leg else np.zeros((0, frame_count), bool)
    )
    contacts["source_joint_names"] = np.asarray(TARGET_NAMES)
    contacts["source_joint_positions"] = np.stack([positions_by_name[name] for name in TARGET_NAMES], axis=1)
    return SourceTargets(frames, contacts)
