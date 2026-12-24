"""Velocities written by the motion converter, on a small free-floating robot."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

pytest.importorskip("mujoco")
pytest.importorskip("holosoma_retargeting")

from holosoma_retargeting.config_types.data_conversion import DataConversionConfig
from holosoma_retargeting.config_types.robot import RobotConfig
from holosoma_retargeting.data_conversion.convert_data_format_mj import run_simulator

ROBOT = """
<body name="base" pos="0 0 1"><freejoint/>
  <geom size="0.05"/>
  <body name="hand" pos="0.3 0.1 -0.2">
    <joint name="elbow" type="hinge" axis="0 1 0"/>
    <geom size="0.02"/>
  </body>
</body>
"""
BOX = '<body name="box" pos="1 0 0.5"><freejoint/><geom type="box" size="0.1 0.2 0.3"/></body>'

FPS = 50
FRAMES = 40
BASE_ANG_VEL = np.array([0.8, -0.3, 0.5])  # world frame, rad/s
BOX_ANG_VEL = np.array([-0.4, 0.6, 0.2])


def spinning_pose(position, lin_vel, start_euler, ang_vel):
    """Free-joint positions (wxyz) of a body with constant world-frame velocities."""
    times = np.arange(FRAMES)[:, None] / FPS
    rotation = Rotation.from_rotvec(times * ang_vel) * Rotation.from_euler("xyz", start_euler)
    return np.hstack([position + times * lin_vel, rotation.as_quat(scalar_first=True)])


@pytest.mark.parametrize("has_object", [False, True])
def test_body_velocities_match_the_body_poses(tmp_path, has_object):
    scene = "robot_w_largebox.xml" if has_object else "robot.xml"
    (tmp_path / scene).write_text(f"<mujoco><worldbody>{ROBOT}{BOX if has_object else ''}</worldbody></mujoco>")
    elbow = np.linspace(-0.5, 0.7, FRAMES)[:, None]
    qpos = [spinning_pose([0, 0, 1], np.array([0.4, 0.1, 0.0]), [0.2, 0.1, np.pi / 2], BASE_ANG_VEL), elbow]
    if has_object:
        qpos.append(spinning_pose([1, 0, 0.5], np.array([0.0, 0.3, 0.1]), [0.3, 0.0, -2.0], BOX_ANG_VEL))
    np.savez(tmp_path / "motion.npz", qpos=np.hstack(qpos), fps=FPS)

    run_simulator(
        DataConversionConfig(
            input_file=str(tmp_path / "motion.npz"),
            output_name=str(tmp_path / "converted.npz"),
            output_fps=FPS,
            object_name="largebox" if has_object else "ground",
            has_dynamic_object=has_object,
            headless=True,
            robot_config=RobotConfig(robot_type="g1", robot_urdf_file=str(tmp_path / "robot.urdf")),
            joint_names=["elbow"],
        )
    )

    with np.load(tmp_path / "converted.npz") as motion:
        names = motion["body_names"].tolist()
        # Every body's center of mass is at its origin here, so body_pos_w differentiates to body_lin_vel_w.
        expected_lin_vel = np.gradient(motion["body_pos_w"], 1 / FPS, axis=0)
        np.testing.assert_allclose(motion["body_lin_vel_w"][2:-2], expected_lin_vel[2:-2], atol=5e-3)
        base_ang_vel = motion["body_ang_vel_w"][:, names.index("base")]
        np.testing.assert_allclose(base_ang_vel, np.broadcast_to(BASE_ANG_VEL, base_ang_vel.shape), atol=5e-3)
        if has_object:
            box_ang_vel = motion["body_ang_vel_w"][:, names.index("box")]
            np.testing.assert_allclose(box_ang_vel, np.broadcast_to(BOX_ANG_VEL, box_ang_vel.shape), atol=5e-3)
            np.testing.assert_allclose(motion["object_ang_vel_w"], box_ang_vel, atol=5e-3)
