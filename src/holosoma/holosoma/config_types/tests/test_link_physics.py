"""Config-layer unit tests for ``RobotAssetConfig.link_physics`` (pure, no simulator).

``link_physics`` applies a shared ``PhysicsConfig`` to robot links cross-backend. These tests
cover the config contract:

- ``link_physics`` rejects ``mass``;
- ``config_types.scene`` does not import ``config_types.robot``;
- the nested ``PhysicsConfig`` survives the tyro CLI round-trip for every robot preset.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import pydantic
import pytest

from holosoma.config_types.robot import RobotAssetConfig
from holosoma.config_types.scene import PhysicsConfig

pytestmark = pytest.mark.no_sim

# The 12 required RobotAssetConfig fields, so each test only varies link_physics. Values are
# arbitrary since no asset is loaded here.
_BASE: dict[str, Any] = {
    "asset_root": "x",
    "collapse_fixed_joints": True,
    "replace_cylinder_with_capsule": True,
    "flip_visual_attachments": False,
    "thickness": 0.01,
    "urdf_file": "u.urdf",
    "usd_file": None,
    "xml_file": "x.xml",
    "robot_type": "r",
    "enable_self_collisions": False,
    "default_dof_drive_mode": 3,
    "fix_base_link": False,
}


# --------------------------------------------------------------------------------------------
# Validator: mass on link_physics is rejected; density is allowed.
# --------------------------------------------------------------------------------------------


def test_link_physics_mass_rejected() -> None:
    # ValidationError subclasses ValueError; match the validator's message.
    with pytest.raises(pydantic.ValidationError, match="applies to all links"):
        RobotAssetConfig(**_BASE, link_physics=PhysicsConfig(mass=2.0))


def test_link_physics_density_allowed() -> None:
    cfg = RobotAssetConfig(**_BASE, link_physics=PhysicsConfig(density=500.0))
    assert cfg.link_physics is not None
    assert cfg.link_physics.density == 500.0
    assert cfg.link_physics.mass is None


# --------------------------------------------------------------------------------------------
# No circular import: robot.py imports scene.py for PhysicsConfig; scene.py must not import robot.
# --------------------------------------------------------------------------------------------


def test_no_circular_import() -> None:
    import holosoma.config_types.scene as scene_mod

    # scene.py source contains no robot import.
    scene_text = Path(scene_mod.__file__).read_text()
    assert "config_types.robot" not in scene_text and "import robot" not in scene_text

    # Both import orders succeed in a fresh interpreter.
    for first, second in (
        ("holosoma.config_types.robot", "holosoma.config_types.scene"),
        ("holosoma.config_types.scene", "holosoma.config_types.robot"),
    ):
        proc = subprocess.run(
            [sys.executable, "-c", f"import {first}; import {second}"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"import {first} then {second} failed:\n{proc.stderr}"


# --------------------------------------------------------------------------------------------
# tyro CLI round-trip: the nested PhysicsConfig survives parsing for every robot preset.
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("robot_key", ["g1-29dof", "t1-29dof-waist-wrist", "g1-29dof-w-object"])
def test_tyro_cli_round_trips_link_physics(robot_key: str) -> None:
    import tyro

    from holosoma.config_types.run_sim import RunSimConfig

    cfg = tyro.cli(
        RunSimConfig,
        args=["simulator:mujoco", f"robot:{robot_key}", "terrain:terrain-locomotion-plane", "scene:empty"],
    )
    # The nested PhysicsConfig survives the CLI surface.
    assert isinstance(cfg.robot.asset.link_physics, PhysicsConfig)
    assert cfg.robot.asset.link_physics.physx is not None
    assert cfg.robot.asset.link_physics.physx.linear_damping == 0.0
