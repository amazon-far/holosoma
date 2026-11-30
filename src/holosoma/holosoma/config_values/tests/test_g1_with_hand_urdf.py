from __future__ import annotations

import re
from pathlib import Path

import pytest
import yourdfpy  # type: ignore[import-untyped]

import holosoma

pytestmark = pytest.mark.no_sim

G1_DIR = Path(holosoma.__file__).resolve().parent / "data" / "robots" / "g1"
WITH_HAND = G1_DIR / "g1_29dof_with_hand.urdf"


def _joint_types(urdf: Path) -> dict[str, str]:
    robot = yourdfpy.URDF.load(str(urdf), load_meshes=False, build_scene_graph=False)
    return {name: joint.type for name, joint in robot.joint_map.items()}


def test_with_hand_urdf_keeps_the_29_actuated_joints_and_fixes_the_hands() -> None:
    hand_joints = _joint_types(WITH_HAND)
    body_joints = _joint_types(G1_DIR / "g1_29dof.urdf")

    revolute = {name for name, kind in hand_joints.items() if kind == "revolute"}
    assert revolute == {name for name, kind in body_joints.items() if kind == "revolute"}
    assert len(revolute) == 29
    assert all(kind == "fixed" for name, kind in hand_joints.items() if "hand" in name)


def test_with_hand_urdf_meshes_exist() -> None:
    meshes = set(re.findall(r'filename="([^"]+)"', WITH_HAND.read_text(encoding="utf-8")))

    assert meshes
    assert [name for name in sorted(meshes) if not (G1_DIR / name).is_file()] == []
