"""Clip formats of the released corpus and their validation.

A dense clip is a Holosoma motion NPZ, the format ``holosoma.managers.command.terms.wbt.MotionLoader`` reads. A compact
clip keeps what the dense arrays are computed from: the root pose and joint positions of every frame, plus one bit
per frame and body that fixes the sign of each body quaternion (q and -q are the same rotation, but finite
differences of quaternions see the difference). ``holosoma_tracker.data.kinematics.expand`` rebuilds the dense clip.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import tempfile
import zipfile
from pathlib import Path
from typing import Any, BinaryIO, TypeAlias

import numpy as np
import numpy.typing as npt

from holosoma_tracker.eval.motiondecode import fetch

Array: TypeAlias = npt.NDArray[Any]

FPS = 50
ROOT_DIMS = 7
# The released clips' joint and body order, frozen with the corpus: the core G1's dof_names, and its body_names without
# the two foot contact points.
JOINT_NAMES = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)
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
QPOS_DIMS = ROOT_DIMS + len(JOINT_NAMES)
QVEL_DIMS = QPOS_DIMS - 1
FLIP_BYTES = math.ceil(len(BODY_NAMES) / 8)

DENSE_KEYS = (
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
COMPACT_KEYS = ("fps", "joint_pos", "body_quat_flip", "joint_names", "body_names")
FORMATS = ("compact", "dense")
QUATERNION_NORM_TOLERANCE = 1e-4
SIGNATURE_TOLERANCE = 1e-6
# The one definition is the MotionDecode fetcher's, which runs as a plain script.
sha256_file = fetch.sha256_file


def load_npz(path: Path | BinaryIO) -> dict[str, Array]:
    with np.load(path, allow_pickle=False) as archive:
        return {name: np.asarray(archive[name]) for name in archive.files}


def npz_bytes(arrays: dict[str, Array]) -> bytes:
    """A deflated NPZ with fixed member timestamps, so equal arrays give equal bytes."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, values in arrays.items():
            member = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            member.compress_type = zipfile.ZIP_DEFLATED
            member.external_attr = 0o644 << 16
            with archive.open(member, "w", force_zip64=True) as output:
                np.lib.format.write_array(output, np.ascontiguousarray(values), allow_pickle=False)
    return buffer.getvalue()


def write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
        temporary.chmod(0o644)
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def write_npz(path: Path, arrays: dict[str, Array]) -> None:
    write_atomic(path, npz_bytes(arrays))


def content_sha256(arrays: dict[str, Array]) -> str:
    """Hash of array names, dtypes, shapes and bytes; independent of the NPZ container, which embeds write times."""
    digest = hashlib.sha256()
    for name in sorted(arrays):
        values = np.ascontiguousarray(arrays[name])
        if values.dtype.hasobject:
            raise RuntimeError(f"Array {name!r} has an object dtype")
        for part in (name.encode(), values.dtype.str.encode(), json.dumps(list(values.shape)).encode()):
            digest.update(part)
            digest.update(b"\0")
        digest.update(values.tobytes())
        digest.update(b"\0")
    return digest.hexdigest()


def joint_pos_signature(joint_pos: Array) -> list[float]:
    """Mean, root mean square and two fixed projections of ``joint_pos`` over all frames and columns.

    Float32 rounding moves them by well under ``SIGNATURE_TOLERANCE``; a different clip, frame grid or offset moves
    them far more.
    """
    values = np.asarray(joint_pos, dtype=np.float64)
    frame = np.arange(values.shape[0], dtype=np.float64)[:, None]
    column = np.arange(values.shape[1], dtype=np.float64)[None, :]
    count = values.size
    return [
        float(values.sum() / count),
        float(np.sqrt(np.square(values).sum() / count)),
        float((values * np.sin(0.37 * frame + 1.3 * column)).sum() / count),
        float((values * np.cos(0.11 * frame - 0.7 * column)).sum() / count),
    ]


def parse_fps(value: Array, *, name: str) -> float:
    array = np.asarray(value)
    if array.size != 1 or array.dtype.kind not in "iuf":
        raise RuntimeError(f"{name}: fps must be a numeric scalar, got shape={array.shape} dtype={array.dtype}")
    fps = float(array.item())
    if fps != FPS:
        raise RuntimeError(f"{name}: fps={fps:g}, expected {FPS}")
    return fps


def _names(arrays: dict[str, Array], key: str, expected: tuple[str, ...], *, name: str) -> None:
    values = arrays[key]
    if values.dtype.kind != "U" or tuple(str(item) for item in values.tolist()) != expected:
        raise RuntimeError(f"{name}: {key} differ from the G1 {key.split('_')[0]} list")


def _require(
    arrays: dict[str, Array], key: str, shape: tuple[int, ...], dtype: type[np.generic], *, name: str
) -> Array:
    values = arrays[key]
    if values.shape != shape or values.dtype != dtype:
        raise RuntimeError(f"{name}: {key} has shape={values.shape} dtype={values.dtype}, expected {shape} {dtype}")
    if values.dtype.kind == "f" and not np.isfinite(values).all():
        raise RuntimeError(f"{name}: {key} contains non-finite values")
    return values


def _check_keys(arrays: dict[str, Array], expected: tuple[str, ...], *, name: str, extra: bool) -> None:
    missing = sorted(set(expected) - set(arrays))
    unexpected = sorted(set(arrays) - set(expected))
    if missing or (unexpected and not extra):
        raise RuntimeError(f"{name}: missing keys {missing}, unexpected keys {unexpected}")


def _frame_count(arrays: dict[str, Array], *, name: str) -> int:
    joint_pos = arrays["joint_pos"]
    if joint_pos.ndim != 2 or joint_pos.shape[0] < 2:
        raise RuntimeError(f"{name}: joint_pos must be (frames >= 2, {QPOS_DIMS}), got {joint_pos.shape}")
    return int(joint_pos.shape[0])


def _check_quaternions(values: Array, *, name: str, key: str) -> None:
    error = float(np.max(np.abs(np.linalg.norm(values.astype(np.float64), axis=-1) - 1.0)))
    if error > QUATERNION_NORM_TOLERANCE:
        raise RuntimeError(f"{name}: {key} quaternion norm error {error:.3g} exceeds {QUATERNION_NORM_TOLERANCE}")


def validate_dense(arrays: dict[str, Array], *, name: str, extra_keys: bool = False) -> int:
    """Check one Holosoma motion against the corpus schema; returns its frame count.

    ``extra_keys`` accepts keys beyond the schema (the release drops them).
    """
    _check_keys(arrays, DENSE_KEYS, name=name, extra=extra_keys)
    parse_fps(arrays["fps"], name=name)
    frames = _frame_count(arrays, name=name)
    bodies = len(BODY_NAMES)
    _require(arrays, "joint_pos", (frames, QPOS_DIMS), np.float32, name=name)
    _require(arrays, "joint_vel", (frames, QVEL_DIMS), np.float32, name=name)
    _require(arrays, "body_pos_w", (frames, bodies, 3), np.float32, name=name)
    _require(arrays, "body_quat_w", (frames, bodies, 4), np.float32, name=name)
    _require(arrays, "body_lin_vel_w", (frames, bodies, 3), np.float32, name=name)
    _require(arrays, "body_ang_vel_w", (frames, bodies, 3), np.float32, name=name)
    _names(arrays, "joint_names", JOINT_NAMES, name=name)
    _names(arrays, "body_names", BODY_NAMES, name=name)
    _check_quaternions(arrays["joint_pos"][:, 3:ROOT_DIMS], name=name, key="joint_pos root")
    _check_quaternions(arrays["body_quat_w"], name=name, key="body_quat_w")
    return frames


def validate_compact(arrays: dict[str, Array], *, name: str) -> int:
    """Check one compact clip; returns its frame count."""
    _check_keys(arrays, COMPACT_KEYS, name=name, extra=False)
    parse_fps(arrays["fps"], name=name)
    frames = _frame_count(arrays, name=name)
    joint_pos = _require(arrays, "joint_pos", (frames, QPOS_DIMS), np.float32, name=name)
    _require(arrays, "body_quat_flip", (frames, FLIP_BYTES), np.uint8, name=name)
    _names(arrays, "joint_names", JOINT_NAMES, name=name)
    _names(arrays, "body_names", BODY_NAMES, name=name)
    _check_quaternions(joint_pos[:, 3:ROOT_DIMS], name=name, key="joint_pos root")
    return frames


def validate(arrays: dict[str, Array], fmt: str, *, name: str) -> int:
    if fmt == "compact":
        return validate_compact(arrays, name=name)
    if fmt == "dense":
        return validate_dense(arrays, name=name)
    raise RuntimeError(f"Unknown clip format {fmt!r}; expected one of {FORMATS}")


def pack_flips(flips: Array) -> Array:
    """(frames, bodies) booleans -> (frames, FLIP_BYTES) uint8, big-endian bit order as numpy.packbits."""
    return np.packbits(np.asarray(flips, dtype=bool), axis=-1)


def unpack_flips(packed: Array) -> Array:
    return np.unpackbits(np.asarray(packed, dtype=np.uint8), axis=-1, count=len(BODY_NAMES)).astype(bool)


def compact_arrays(joint_pos: Array, flips: Array) -> dict[str, Array]:
    return {
        "fps": np.asarray(FPS, dtype=np.float32),
        "joint_pos": np.ascontiguousarray(joint_pos, dtype=np.float32),
        "body_quat_flip": pack_flips(flips),
        "joint_names": np.asarray(JOINT_NAMES),
        "body_names": np.asarray(BODY_NAMES),
    }
