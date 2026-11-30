"""The URDF of the Model 15 robot (``g1/g1_29dof_with_hand.urdf``) carries the Model 15 joint limits."""

from __future__ import annotations

from pathlib import Path

import pytest
import yourdfpy  # type: ignore[import-untyped]

import holosoma
from holosoma_tracker.robots.g1_model15 import load_g1_model15

pytestmark = pytest.mark.no_sim

WITH_HAND = Path(holosoma.__file__).resolve().parent / "data" / "robots" / "g1" / "g1_29dof_with_hand.urdf"


def test_the_with_hand_urdf_limits_equal_the_model15_table() -> None:
    robot = yourdfpy.URDF.load(str(WITH_HAND), load_meshes=False, build_scene_graph=False)
    limits = {name: joint.limit for name, joint in robot.joint_map.items() if joint.type == "revolute"}
    plant = load_g1_model15()["joints"]

    assert set(limits) == {joint["name"] for joint in plant}
    for joint in plant:
        limit = limits[joint["name"]]
        assert limit is not None, joint["name"]
        assert limit.effort == pytest.approx(joint["effort_limit"]), joint["name"]
        assert limit.velocity == pytest.approx(joint["velocity_limit"]), joint["name"]
        assert limit.lower == pytest.approx(joint["range"][0], abs=1e-4), joint["name"]
        assert limit.upper == pytest.approx(joint["range"][1], abs=1e-4), joint["name"]
