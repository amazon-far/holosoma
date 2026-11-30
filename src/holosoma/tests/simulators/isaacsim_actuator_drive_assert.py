"""Headless checks of the Isaac Lab actuator groups for the explicit-torque drive and the native PD drive."""

from __future__ import annotations

import argparse
import dataclasses
import sys
import traceback
from pathlib import Path

if sys.path and sys.path[0].endswith("tests/simulators"):
    sys.path.pop(0)


def _check_explicit_torque_groups() -> None:
    from isaaclab.actuators import IdealPDActuatorCfg

    from holosoma.config_values.robot import g1_29dof
    from holosoma.simulator.isaacsim.isaacsim_articulation_cfg import build_actuator_cfgs

    groups = build_actuator_cfgs(g1_29dof)
    assert groups and all(isinstance(group, IdealPDActuatorCfg) for group in groups.values())
    assert all(group.stiffness == 0.0 and group.damping == 0.0 for group in groups.values())


def _check_native_pd_drive_groups() -> None:
    from isaaclab.actuators import ImplicitActuatorCfg

    from holosoma.config_values.loco.g1.action import g1_29dof_joint_pos
    from holosoma.config_values.robot import g1_29dof
    from holosoma.simulator.isaacsim.isaacsim_articulation_cfg import build_actuator_cfgs

    controller = g1_29dof_joint_pos.terms["joint_control"].controller
    assert controller is not None
    drive = dataclasses.replace(controller, control_mode="implicit_position_target")
    groups = build_actuator_cfgs(g1_29dof, drive)
    assert groups and all(isinstance(group, ImplicitActuatorCfg) for group in groups.values())
    kp, kd = drive.resolve_gains(g1_29dof)
    stiffness = {name: value for group in groups.values() for name, value in group.stiffness.items()}
    damping = {name: value for group in groups.values() for name, value in group.damping.items()}
    assert stiffness == dict(zip(g1_29dof.dof_names, kp, strict=True))
    assert damping == dict(zip(g1_29dof.dof_names, kd, strict=True))


def main() -> int:
    parser = argparse.ArgumentParser(description="IsaacSim actuator drive assertion harness.")
    parser.add_argument("--result-file", default=None, help="write 'OK' here after all checks pass")
    args = parser.parse_args()

    from isaaclab.app import AppLauncher

    simulation_app = AppLauncher(headless=True).app
    try:
        _check_explicit_torque_groups()
        _check_native_pd_drive_groups()
    except BaseException:
        print("ISAACSIM ACTUATOR DRIVE ASSERT FAILED:\n" + traceback.format_exc(), flush=True)
        simulation_app.close()
        return 1

    if args.result_file:
        Path(args.result_file).write_text("OK\n")
    simulation_app.close()
    return 0


if __name__ == "__main__":
    from tests.simulators._sim_harness import run_and_hard_exit

    run_and_hard_exit(main)
