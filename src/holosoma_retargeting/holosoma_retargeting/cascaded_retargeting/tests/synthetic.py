"""A synthetic HiPHI-style package: the 55-joint skeleton layout, six channels per joint, Y-up centimetres, 90 Hz."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from holosoma_retargeting.cascaded_retargeting.config import default_scene_xml

G1_SCENE = default_scene_xml()

_FINGERS = ("Thumb", "Index", "Middle", "Ring", "Pinky")


def skeleton() -> list[tuple[str, str | None, tuple[float, float, float]]]:
    """(joint, parent, rest offset in cm) in BVH order; +X is the actor's left, +Z forward."""
    joints: list[tuple[str, str | None, tuple[float, float, float]]] = [("Hips", None, (0.0, 0.0, 0.0))]
    parent = "Hips"
    for name, length in (("Spine", 4.0), ("Spine1", 7.0), ("Spine2", 7.0), ("Spine3", 8.0), ("Spine4", 18.0)):
        joints.append((name, parent, (0.0, length, 0.0)))
        parent = name
    joints += [
        ("Neck", "Spine4", (0.0, 8.0, 0.0)),
        ("Neck1", "Neck", (0.0, 4.0, 1.0)),
        ("Head", "Neck1", (0.0, 8.0, 0.0)),
    ]
    for side, sign in (("Left", 1.0), ("Right", -1.0)):
        joints += [
            (f"{side}Shoulder", "Spine4", (sign * 4.0, 6.0, 0.0)),
            (f"{side}Arm", f"{side}Shoulder", (sign * 12.0, 0.0, 0.0)),
            (f"{side}ForeArm", f"{side}Arm", (sign * 27.0, -3.0, 0.0)),
            (f"{side}Hand", f"{side}ForeArm", (sign * 24.0, -2.0, 0.0)),
        ]
        for finger_index, finger in enumerate(_FINGERS):
            joint_parent = f"{side}Hand"
            for segment in range(1, 4):
                lateral = 9.0 if segment == 1 else 3.0
                offset = (sign * lateral, 0.0, 2.0 - finger_index if segment == 1 else 0.0)
                joints.append((f"{side}Hand{finger}{segment}", joint_parent, offset))
                joint_parent = f"{side}Hand{finger}{segment}"
    for side, sign in (("Left", 1.0), ("Right", -1.0)):
        joints += [
            (f"{side}UpLeg", "Hips", (sign * 9.0, -5.0, 0.0)),
            (f"{side}Leg", f"{side}UpLeg", (0.0, -42.0, 0.5)),
            (f"{side}Foot", f"{side}Leg", (0.0, -40.0, -1.0)),
            (f"{side}ToeBase", f"{side}Foot", (0.0, -6.0, 13.0)),
        ]
    return joints


def bvh_text(frames: int, fps: float = 90.0, order: str = "Zrotation Xrotation Yrotation") -> str:
    joints = skeleton()
    children: dict[str | None, list[int]] = {}
    for index, (_, parent, _) in enumerate(joints):
        children.setdefault(parent, []).append(index)
    lines = ["HIERARCHY"]

    def emit(index: int, depth: int) -> None:
        name, parent, offset = joints[index]
        pad = "    " * depth
        lines.append(f"{pad}{'ROOT' if parent is None else 'JOINT'} {name}")
        lines.append(f"{pad}{{")
        lines.append(f"{pad}    OFFSET {offset[0]:.6f} {offset[1]:.6f} {offset[2]:.6f}")
        lines.append(f"{pad}    CHANNELS 6 Xposition Yposition Zposition {order}")
        for child in children.get(name, []):
            emit(child, depth + 1)
        if name not in children:
            lines.extend(
                [
                    f"{pad}    End Site",
                    f"{pad}    {{",
                    f"{pad}        OFFSET 0.000000 1.000000 0.000000",
                    f"{pad}    }}",
                ]
            )
        lines.append(f"{pad}}}")

    emit(0, 0)
    lines += ["MOTION", f"Frames: {frames}", f"Frame Time: {1.0 / fps:.6f}"]
    time = np.arange(frames) / fps
    for t in time:
        values = []
        for name, parent, offset in joints:
            translation = (0.0, 95.0, 30.0 * t) if parent is None else offset
            angle = 10.0 * np.sin(2.0 * np.pi * 0.8 * t) if name.endswith(("Arm", "Leg", "UpLeg")) else 0.0
            values += [*translation, angle, 0.5 * angle, 0.0]
        lines.append(" ".join(f"{value:.6f}" for value in values))
    return "\n".join(lines) + "\n"


def write_package(root: Path, motion_id: str = "Gesture-wave_0001", frames: int = 30, fps: float = 90.0) -> Path:
    package = root / "Gesture" / "wave" / motion_id
    package.mkdir(parents=True)
    (package / "motion_actor.bvh").write_text(bvh_text(frames, fps))
    metadata = {
        "motion_id": motion_id,
        "frame": "Gesture",
        "lu": "wave",
        "frame_lu": "Gesture-wave",
        "frame_count": frames,
        "fps": round(1.0 / float(f"{1.0 / fps:.6f}"), 4),
        "mirrored": motion_id.endswith("__mirror"),
        "actor_id": "A000",
        "actor_metadata": {"height_cm": 175},
    }
    (package / "metadata.json").write_text(json.dumps(metadata))
    return package
