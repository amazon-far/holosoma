"""Minimal BVH reader for skeletons whose every joint carries six channels.

The packages this pipeline reads carry three translation and three rotation channels on every joint. The
translation channels hold the full local translation of the joint (they are not added to the ``OFFSET``), and every
joint uses the same rotation order. This reader parses exactly that layout and refuses anything else, so a file it
accepts is interpreted unambiguously.
"""

from __future__ import annotations

import dataclasses
import re
from pathlib import Path
from typing import Any, TypeAlias

import numpy as np
import numpy.typing as npt
from scipy.spatial.transform import Rotation

Array: TypeAlias = npt.NDArray[Any]

_POSITION_CHANNELS = ("Xposition", "Yposition", "Zposition")
_ROTATION_AXES = {"Xrotation": "X", "Yrotation": "Y", "Zrotation": "Z"}
_FRAMES = re.compile(r"^Frames:\s*(\d+)$")
_FRAME_TIME = re.compile(r"^Frame Time:\s*([0-9.eE+-]+)$")


@dataclasses.dataclass(frozen=True)
class BvhMotion:
    """A parsed BVH file.

    ``translations`` and ``rotations`` are the per-frame local channel values: translations in the file's unit, and
    rotation matrices built from the Euler channels as intrinsic rotations in channel order.
    """

    names: tuple[str, ...]
    parents: Array
    offsets: Array
    rotation_order: str
    frame_time: float
    translations: Array
    rotations: Array

    @property
    def frame_count(self) -> int:
        return int(self.translations.shape[0])

    @property
    def fps(self) -> float:
        return 1.0 / self.frame_time


def read_timing(path: Path) -> tuple[int, float]:
    """``(frames, frame_time)`` from the header, without reading the motion block."""
    frames: int | None = None
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            stripped = line.strip()
            if frames is None and (match := _FRAMES.match(stripped)):
                frames = int(match.group(1))
            elif frames is not None and (match := _FRAME_TIME.match(stripped)):
                frame_time = float(match.group(1))
                if frame_time <= 0.0:
                    break
                return frames, frame_time
    raise ValueError(f"{path}: incomplete BVH timing header")


def read_bvh(path: Path) -> BvhMotion:
    lines = path.read_text(encoding="utf-8").splitlines()
    names: list[str] = []
    parents: list[int] = []
    offsets: list[list[float]] = []
    stack: list[int] = []
    rotation_order = ""
    pending: int | None = None
    in_end_site = False
    index = 0
    while index < len(lines):
        tokens = lines[index].split()
        index += 1
        if not tokens or tokens[0] == "HIERARCHY":
            continue
        keyword = tokens[0]
        if keyword == "MOTION":
            break
        if keyword in ("ROOT", "JOINT"):
            if len(tokens) != 2 or (keyword == "ROOT") != (not names):
                raise ValueError(f"{path}:{index}: unexpected {keyword}")
            names.append(tokens[1])
            parents.append(stack[-1] if stack else -1)
            offsets.append([0.0, 0.0, 0.0])
            pending = len(names) - 1
        elif keyword == "End" and tokens[1:] == ["Site"]:
            in_end_site = True
            pending = None
        elif keyword == "{":
            if pending is not None:
                stack.append(pending)
                pending = None
            elif not in_end_site:
                raise ValueError(f"{path}:{index}: unexpected brace")
        elif keyword == "}":
            if in_end_site:
                in_end_site = False
            elif stack:
                stack.pop()
            else:
                raise ValueError(f"{path}:{index}: unbalanced brace")
        elif keyword == "OFFSET":
            # Some exporters append a rest rotation to OFFSET; only the translation is read.
            if len(tokens) < 4:
                raise ValueError(f"{path}:{index}: OFFSET needs three values")
            if not in_end_site:
                offsets[stack[-1]] = [float(value) for value in tokens[1:4]]
        elif keyword == "CHANNELS":
            channels = tokens[2:]
            if in_end_site or len(channels) != int(tokens[1]) or len(channels) != 6:
                raise ValueError(f"{path}:{index}: every joint must have six channels")
            if tuple(channels[:3]) != _POSITION_CHANNELS or any(name not in _ROTATION_AXES for name in channels[3:]):
                raise ValueError(f"{path}:{index}: expected X/Y/Z position channels followed by three rotations")
            order = "".join(_ROTATION_AXES[name] for name in channels[3:])
            if rotation_order and order != rotation_order:
                raise ValueError(f"{path}:{index}: mixed rotation orders {rotation_order} and {order}")
            rotation_order = order
        else:
            raise ValueError(f"{path}:{index}: unexpected line {lines[index - 1]!r}")
    if not names or stack or in_end_site or not rotation_order:
        raise ValueError(f"{path}: incomplete BVH hierarchy")
    if index + 2 > len(lines):
        raise ValueError(f"{path}: missing BVH motion header")
    frames_match = _FRAMES.match(lines[index].strip())
    time_match = _FRAME_TIME.match(lines[index + 1].strip())
    if frames_match is None or time_match is None:
        raise ValueError(f"{path}: malformed BVH motion header")
    frame_count = int(frames_match.group(1))
    frame_time = float(time_match.group(1))
    if frame_count < 1 or frame_time <= 0.0:
        raise ValueError(f"{path}: invalid frame count or frame time")
    rows = [line for line in lines[index + 2 :] if line.strip()]
    if len(rows) != frame_count:
        raise ValueError(f"{path}: header lists {frame_count} frames, found {len(rows)}")
    values = np.asarray(" ".join(rows).split(), dtype=np.float64)
    joint_count = len(names)
    if values.size != frame_count * joint_count * 6:
        raise ValueError(f"{path}: motion block does not hold six channels per joint and frame")
    channel_values = values.reshape(frame_count, joint_count, 6)
    if not np.isfinite(channel_values).all():
        raise ValueError(f"{path}: motion block contains non-finite values")
    rotations = Rotation.from_euler(rotation_order, channel_values[:, :, 3:].reshape(-1, 3), degrees=True).as_matrix()
    return BvhMotion(
        names=tuple(names),
        parents=np.asarray(parents, dtype=np.int64),
        offsets=np.asarray(offsets, dtype=np.float64),
        rotation_order=rotation_order,
        frame_time=frame_time,
        translations=np.ascontiguousarray(channel_values[:, :, :3]),
        rotations=rotations.reshape(frame_count, joint_count, 3, 3),
    )


def forward_kinematics(motion: BvhMotion) -> tuple[Array, Array]:
    """Global joint positions ``(T, J, 3)`` and rotation matrices ``(T, J, 3, 3)``; parents precede children."""
    positions = np.empty_like(motion.translations)
    rotations = np.empty_like(motion.rotations)
    for joint, parent in enumerate(motion.parents):
        if parent < 0:
            positions[:, joint] = motion.translations[:, joint]
            rotations[:, joint] = motion.rotations[:, joint]
            continue
        if parent >= joint:
            raise ValueError("BVH parents must precede their children")
        positions[:, joint] = positions[:, parent] + np.einsum(
            "fij,fj->fi", rotations[:, parent], motion.translations[:, joint]
        )
        rotations[:, joint] = rotations[:, parent] @ motion.rotations[:, joint]
    return positions, rotations
