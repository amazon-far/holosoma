from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from holosoma_tracker.robots.g1_model15 import load_g1_model15
from holosoma_tracker.robots.scenes import ROBOT_PRESET, write_g1_29dof_model15_scene

mujoco = pytest.importorskip("mujoco")


def _assert_model15_plant(scene: Path) -> None:
    model = mujoco.MjModel.from_xml_path(str(scene))
    plant = load_g1_model15()
    friction = float(plant["simulation"]["joint_friction"])
    actuator_of_joint = {int(model.actuator_trnid[a, 0]): a for a in range(model.nu)}
    assert model.nu == len(plant["joints"]) == 29
    for joint in plant["joints"]:
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint["name"])
        assert joint_id >= 0, joint["name"]
        dof = model.jnt_dofadr[joint_id]
        effort = float(joint["effort_limit"])
        np.testing.assert_allclose(model.jnt_range[joint_id], joint["range"], rtol=1e-7, err_msg=joint["name"])
        np.testing.assert_allclose(model.dof_armature[dof], joint["armature"], rtol=1e-7, err_msg=joint["name"])
        np.testing.assert_allclose(model.dof_frictionloss[dof], friction, err_msg=joint["name"])
        np.testing.assert_allclose(model.jnt_actfrcrange[joint_id], [-effort, effort], err_msg=joint["name"])
        actuator = actuator_of_joint[joint_id]
        np.testing.assert_allclose(model.actuator_ctrlrange[actuator], [-effort, effort], err_msg=joint["name"])


def test_model15_scene_carries_the_plant_file(tmp_path: Path) -> None:
    _assert_model15_plant(write_g1_29dof_model15_scene(tmp_path))


def test_sim2sim_simulates_the_model15_plant_for_exports_that_record_it() -> None:
    sim2sim = pytest.importorskip(
        "holosoma_inference.tracking.mujoco_sim",
        reason="needs the tracker sim2sim runner (holosoma_inference.tracking.mujoco_sim)",
    )
    scene, robot = sim2sim.select_scene(sim2sim.MujocoSimConfig(), ROBOT_PRESET)
    assert robot == ROBOT_PRESET
    _assert_model15_plant(scene)


def test_the_sim2sim_bridge_presents_the_model15_motors_in_the_sdk_motor_order() -> None:
    from holosoma.config_values.robot import g1_29dof
    from holosoma_tracker.config_values.robot import g1_29dof_model15

    robot = g1_29dof_model15
    assert robot.dof_names != g1_29dof.dof_names  # the articulation order differs from the motor order
    assert robot.bridge.controlled_dof_names == tuple(g1_29dof.dof_names)
    assert sorted(robot.bridge.controlled_dof_names) == sorted(robot.dof_names)
    assert robot.bridge.sdk_robot_type == g1_29dof.asset.robot_type


def test_the_tracker_sim2sim_simulator_preset_resolves_with_a_lighter_bridge() -> None:
    from dataclasses import replace

    from holosoma.config_types.run_sim import RunSimConfig
    from holosoma.config_values.run_sim import RUN_SIM_REGISTRY, mujoco
    from holosoma.utils.config_registry import load_plugins, parse_config

    load_plugins()
    preset = RUN_SIM_REGISTRY["mujoco-tracker-sim2sim"]
    bridge = preset.config.bridge
    assert bridge.enabled
    assert bridge.transport_decimation == 4
    assert bridge.publish_odom is False
    # Everything else is run_sim's bridged MuJoCo sim2sim.
    assert replace(preset, config=replace(preset.config, bridge=mujoco.config.bridge)) == mujoco
    args = ["simulator:mujoco-tracker-sim2sim", "robot:g1-29dof-model15"]
    parsed = parse_config(RunSimConfig, args=args)
    assert parsed.simulator.config.bridge.transport_decimation == 4
    assert parsed.simulator.config.bridge.publish_odom is False
    assert parsed.robot.asset.robot_type == "g1_29dof_model15"
