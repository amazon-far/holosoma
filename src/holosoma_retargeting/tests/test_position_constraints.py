# Copyright 2026 Dimensional Inc.
# SPDX-License-Identifier: Apache-2.0

from itertools import product
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from holosoma_retargeting.src.interaction_mesh_retargeter import InteractionMeshRetargeter


@pytest.fixture
def constrained_robot(tmp_path):
    (tmp_path / "robot_w_box.xml").write_text("""
    <mujoco><worldbody>
      <body name="robot" pos="0 0 1"><freejoint/>
        <geom size="0.05" mass="1" contype="0" conaffinity="0"/>
        <body name="hand" pos="0.2 0 0">
          <joint name="slide" type="slide" axis="1 0 0" range="-0.1 0.1"/>
          <geom size="0.02" mass="0.1" contype="0" conaffinity="0"/>
          <body name="marker_x" pos="0.08 0 0"/>
          <body name="marker_y" pos="0 0.06 0"/>
        </body>
      </body>
      <body name="box"><freejoint/>
        <geom type="box" size="0.1 0.1 0.1" mass="1" contype="0" conaffinity="0"/>
      </body>
    </worldbody></mujoco>
    """)
    return SimpleNamespace(
        ROBOT_URDF_FILE=str(tmp_path / "robot.urdf"),
        OBJECT_NAME="box",
        ROBOT_DOF=1,
        DEMO_JOINTS=["hand"],
        JOINTS_MAPPING={"hand": "hand"},
        FOOT_STICKING_LINKS=[],
        MANUAL_LB={},
        MANUAL_UB={},
        MANUAL_COST={},
        NOMINAL_TRACKING_INDICES=list(range(8)),
    )


@pytest.mark.parametrize("object_yaw", [0.0, 0.6])
def test_contact_landmark_wins_over_competing_nominal_pose(constrained_robot, tmp_path, object_yaw):
    retargeter = InteractionMeshRetargeter(
        constrained_robot,
        None,
        activate_foot_sticking=False,
        position_tolerances={"hand": 0.002},
        w_nominal_tracking_init=1000,
    )
    initial = retargeter.robot_model.qpos0.copy()[None]
    initial[0, -7:] = [0.2, -0.4, 0.1, np.cos(object_yaw / 2), 0, 0, np.sin(object_yaw / 2)]
    objects = initial[:, -7:].copy()
    points = 0.1 * np.array(list(product((-1, 1), repeat=3)))
    result = tmp_path / "result.npz"
    retargeter.retarget_motion(
        np.array([[[0.5, 0, 1]]]),
        objects,
        objects,
        points,
        points,
        [{"left": False, "right": False}],
        q_nominal_list=initial,
        dest_res_path=str(result),
    )
    retargeter.robot_data.qpos[:] = np.load(result)["qpos"][0]
    mujoco.mj_forward(retargeter.robot_model, retargeter.robot_data)
    error_world = retargeter.robot_data.body("hand").xpos - [0.5, 0, 1]
    error_object = retargeter.robot_data.body("box").xmat.reshape(3, 3).T @ error_world
    assert np.max(np.abs(error_object)) <= 0.00201


def test_impossible_contact_is_rejected(constrained_robot, tmp_path):
    initial = np.array([0, 0, 1, 1, 0, 0, 0, 0.0])
    constrained_robot.MANUAL_LB = {str(i): float(q) for i, q in enumerate(initial)}
    constrained_robot.MANUAL_UB = constrained_robot.MANUAL_LB.copy()
    retargeter = InteractionMeshRetargeter(
        constrained_robot,
        None,
        activate_foot_sticking=False,
        position_tolerances={"hand": 0.002},
    )
    objects = retargeter.robot_model.qpos0[None, -7:].copy()
    points = 0.1 * np.array(list(product((-1, 1), repeat=3)))
    with pytest.raises(RuntimeError, match="infeasible|did not converge"):
        retargeter.retarget_motion(
            np.array([[[0.5, 0, 1]]]),
            objects,
            objects,
            points,
            points,
            [{"left": False, "right": False}],
            q_a_init=initial,
            dest_res_path=str(tmp_path / "unreachable.npz"),
        )
    assert not (tmp_path / "unreachable.npz").exists()


@pytest.mark.parametrize("tolerance", [0, -0.1, np.nan, np.inf])
def test_invalid_contact_tolerance_rejected(constrained_robot, tolerance):
    with pytest.raises(ValueError, match="finite positive metres"):
        InteractionMeshRetargeter(constrained_robot, None, position_tolerances={"hand": tolerance})


def test_unknown_contact_frame_rejected(constrained_robot):
    with pytest.raises(ValueError, match="mapped demonstration joints"):
        InteractionMeshRetargeter(constrained_robot, None, position_tolerances={"missing": 0.002})


def test_finite_rigid_rotation_recovers_linearization_feasibility(constrained_robot, tmp_path):
    names = ["hand", "marker_x", "marker_y"]
    constrained_robot.DEMO_JOINTS = names
    constrained_robot.JOINTS_MAPPING = {name: name for name in names}
    retargeter = InteractionMeshRetargeter(
        constrained_robot,
        None,
        activate_foot_sticking=False,
        position_tolerances=dict.fromkeys(names, 0.0002),
    )
    angle = np.pi / 4
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    targets = np.array([[0, 0, 0], [0.08, 0, 0], [0, 0.06, 0]]) @ rotation.T + [0.2, 0, 1]
    objects = retargeter.robot_model.qpos0[None, -7:].copy()
    points = 0.1 * np.array(list(product((-1, 1), repeat=3)))
    result = tmp_path / "rotated.npz"
    retargeter.retarget_motion(
        targets[None],
        objects,
        objects,
        points,
        points,
        [{"left": False, "right": False}],
        q_a_init=retargeter.robot_model.qpos0[:-7].copy(),
        dest_res_path=str(result),
    )
    retargeter.robot_data.qpos[:] = np.load(result)["qpos"][0]
    mujoco.mj_forward(retargeter.robot_model, retargeter.robot_data)
    actual = np.stack([retargeter.robot_data.body(name).xpos for name in names])
    assert np.max(np.abs(actual - targets)) <= 0.00021
