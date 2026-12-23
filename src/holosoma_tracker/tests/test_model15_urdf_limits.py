"""The URDF of the Model 15 robot (``robots/g1_29dof_with_hand.urdf``): the G1 29-DoF joints with fixed hands, the
Model 15 joint limits, the fixed joints kept as bodies, and holosoma's G1 meshes, resolved through the
``@holosoma_tracker`` paths."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yourdfpy  # type: ignore[import-untyped]

import holosoma
from holosoma.utils.path import resolve_path
from holosoma_tracker.robots.g1_model15 import load_g1_model15
from holosoma_tracker.robots.urdf import G1_WITH_HAND_MERGED_PATH, G1_WITH_HAND_PATH, G1_WITH_HAND_URDF

G1_DIR = Path(holosoma.__file__).resolve().parent / "data" / "robots" / "g1"


def _joints(urdf: Path) -> dict[str, yourdfpy.Joint]:
    robot = yourdfpy.URDF.load(str(urdf), load_meshes=False, build_scene_graph=False)
    return dict(robot.joint_map)


def test_the_with_hand_urdf_limits_equal_the_model15_table() -> None:
    limits = {name: joint.limit for name, joint in _joints(G1_WITH_HAND_URDF).items() if joint.type == "revolute"}
    plant = load_g1_model15()["joints"]

    assert set(limits) == {joint["name"] for joint in plant}
    for joint in plant:
        limit = limits[joint["name"]]
        assert limit is not None, joint["name"]
        assert limit.effort == pytest.approx(joint["effort_limit"]), joint["name"]
        assert limit.velocity == pytest.approx(joint["velocity_limit"]), joint["name"]
        assert limit.lower == pytest.approx(joint["range"][0], abs=1e-4), joint["name"]
        assert limit.upper == pytest.approx(joint["range"][1], abs=1e-4), joint["name"]


def test_the_with_hand_urdf_keeps_the_29_actuated_joints_and_fixes_the_hands() -> None:
    hand_joints = {name: joint.type for name, joint in _joints(G1_WITH_HAND_URDF).items()}
    body_joints = {name: joint.type for name, joint in _joints(G1_DIR / "g1_29dof.urdf").items()}

    revolute = {name for name, kind in hand_joints.items() if kind == "revolute"}
    assert revolute == {name for name, kind in body_joints.items() if kind == "revolute"}
    assert len(revolute) == 29
    assert all(kind == "fixed" for name, kind in hand_joints.items() if "hand" in name)


def test_the_resolved_urdf_names_holosomas_meshes_by_absolute_path() -> None:
    resolved = Path(resolve_path(G1_WITH_HAND_PATH))
    meshes = set(re.findall(r'filename="([^"]+)"', resolved.read_text(encoding="utf-8")))

    assert meshes
    assert all(Path(mesh).is_absolute() and Path(mesh).parent.resolve() == G1_DIR / "meshes" for mesh in meshes)
    assert [mesh for mesh in sorted(meshes) if not Path(mesh).is_file()] == []
    assert _joints(resolved).keys() == _joints(G1_WITH_HAND_URDF).keys()


def test_the_fixed_joints_with_mass_are_kept_unless_merged() -> None:
    urdf = yourdfpy.URDF.load(str(G1_WITH_HAND_URDF), load_meshes=False, build_scene_graph=False)
    with_mass = {
        name
        for name, joint in urdf.joint_map.items()
        if joint.type == "fixed" and urdf.link_map[joint.child].inertial is not None
    }
    kept = set(re.findall(r'<joint name="([^"]+)" type="fixed" dont_collapse="true">', G1_WITH_HAND_URDF.read_text()))

    assert kept == with_mass and len(kept) == 21
    merged = Path(resolve_path(G1_WITH_HAND_MERGED_PATH)).read_text(encoding="utf-8")
    marked = Path(resolve_path(G1_WITH_HAND_PATH)).read_text(encoding="utf-8")
    assert "dont_collapse" not in merged
    assert merged == marked.replace(' dont_collapse="true"', "")
