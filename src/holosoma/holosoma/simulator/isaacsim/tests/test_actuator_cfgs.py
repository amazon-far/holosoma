"""Isaac Sim actuator groups for the explicit-torque drive and the native PD drive."""

from __future__ import annotations

from dataclasses import replace

import pytest

import holosoma.config_values.robot as robot_values
from holosoma.config_values.loco.g1.action import g1_29dof_joint_pos

pytestmark = pytest.mark.isaacsim
pytest.importorskip("isaaclab")

ROBOT = robot_values.g1_29dof
CONTROLLER = g1_29dof_joint_pos.terms["joint_control"].controller
assert CONTROLLER is not None


def test_explicit_torque_builds_zero_gain_ideal_pd_groups() -> None:
    from isaaclab.actuators import IdealPDActuatorCfg

    from holosoma.simulator.isaacsim.isaacsim_articulation_cfg import build_actuator_cfgs

    groups = build_actuator_cfgs(ROBOT)
    assert groups and all(isinstance(group, IdealPDActuatorCfg) for group in groups.values())
    assert all(group.stiffness == 0.0 and group.damping == 0.0 for group in groups.values())


def test_native_pd_drive_builds_implicit_groups_with_the_controller_gains() -> None:
    from isaaclab.actuators import ImplicitActuatorCfg

    from holosoma.simulator.isaacsim.isaacsim_articulation_cfg import build_actuator_cfgs

    assert CONTROLLER is not None
    drive = replace(CONTROLLER, control_mode="implicit_position_target")
    groups = build_actuator_cfgs(ROBOT, drive)
    assert groups and all(isinstance(group, ImplicitActuatorCfg) for group in groups.values())
    kp, kd = drive.resolve_gains(ROBOT)
    stiffness = {name: value for group in groups.values() for name, value in group.stiffness.items()}
    damping = {name: value for group in groups.values() for name, value in group.damping.items()}
    assert stiffness == dict(zip(ROBOT.dof_names, kp))
    assert damping == dict(zip(ROBOT.dof_names, kd))
