"""World root-pose sources: motion capture, simulator odometry, and the sample checks."""

from __future__ import annotations

import numpy as np
import pytest

from holosoma_inference.tracking.root_source import (
    MocapRootSource,
    RootPose,
    SimOdometryRootSource,
    validate_root_pose,
)


def test_the_mocap_source_keeps_the_newest_pose_and_a_finite_difference_velocity():
    now = [0.0]
    mocap = MocapRootSource("/pelvis", monotonic=lambda: now[0])
    assert mocap.sample() is None and mocap.sample_age_s() is None
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    mocap.update(np.array([0.0, 0.0, 0.8]), 10.00, quat_wxyz=identity)
    assert mocap.sample().lin_vel_w is None
    mocap.update(np.array([0.02, 0.0, 0.8]), 10.02, quat_wxyz=2 * identity)
    np.testing.assert_allclose(mocap.sample().lin_vel_w, [1.0, 0.0, 0.0])
    np.testing.assert_allclose(mocap.sample().quat_wxyz, identity)
    mocap.update(np.full(3, np.nan), 10.04, quat_wxyz=np.zeros(4))  # a lost rigid body: ignored, and the sample ages
    np.testing.assert_allclose(mocap.sample().position, [0.02, 0.0, 0.8])
    now[0] = 0.3
    assert mocap.sample_age_s() == pytest.approx(0.3)


def test_the_sim_source_reads_the_interface_odometry_and_goes_stale():
    class _Interface:
        has_root_odometry = True
        odometry = None

        def get_root_odometry(self):
            return self.odometry

    now = [0.0]
    interface = _Interface()
    sim = SimOdometryRootSource(interface, monotonic=lambda: now[0])
    assert sim.sample() is None, "nothing published yet"
    yaw = np.pi / 2
    interface.odometry = ([1.0, 2.0, 0.8], [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)], [0.5, 0.0, 0.0])
    pose = sim.sample()
    np.testing.assert_allclose(pose.lin_vel_w, [0.0, 0.5, 0.0], atol=1e-12)  # body x is world y
    assert pose.quat_wxyz is None, "odometry shares the IMU's world frame"
    now[0] = 1.0
    sim.sample()
    assert sim.sample_age_s() == pytest.approx(1.0), "an unchanged sample ages"
    interface.odometry = ([1.0, 2.0, 0.81], interface.odometry[1], interface.odometry[2])
    sim.sample()
    assert sim.sample_age_s() == 0.0


def test_root_samples_must_be_live_and_finite():
    with pytest.raises(RuntimeError, match="No world root sample"):
        validate_root_pose(None, None, 0.5)
    with pytest.raises(RuntimeError, match="not finite"):
        validate_root_pose(RootPose(np.array([np.nan, 0, 0]), None), 0.0, 0.5)
    with pytest.raises(RuntimeError, match="0.600 s old"):
        validate_root_pose(RootPose(np.zeros(3), None), 0.6, 0.5)
    validate_root_pose(RootPose(np.zeros(3), None), 5.0, 0.0)  # max_age_s <= 0 skips the age
