from __future__ import annotations

import dataclasses
from typing import Any

import mujoco
import numpy as np
import pytest

from holosoma_retargeting.cascaded_retargeting import qc
from holosoma_retargeting.cascaded_retargeting.config import GateConfig
from holosoma_retargeting.cascaded_retargeting.motion import HolosomaMotionWriter, angular_velocity, backward_difference
from holosoma_retargeting.cascaded_retargeting.smoothing import one_euro_filter
from holosoma_retargeting.cascaded_retargeting.spike_repair import kinematic_violations, repair_kinematic_spikes
from holosoma_retargeting.cascaded_retargeting.support import contact_aware_root_z_correction, floating_by_body
from holosoma_retargeting.cascaded_retargeting.tests import synthetic


def _standing(frames: int) -> np.ndarray:
    model = mujoco.MjModel.from_xml_path(str(synthetic.G1_SCENE))
    return np.tile(model.qpos0, (frames, 1))


def test_one_euro_is_causal_and_damps_tremor() -> None:
    rng = np.random.default_rng(0)
    slow = np.linspace(0.0, 1.0, 200)[:, None]
    tremor = slow + 0.01 * rng.standard_normal((200, 1))
    filtered = one_euro_filter(tremor, fps=50, mincutoff_hz=1.2, beta=0.4)
    assert filtered[0, 0] == tremor[0, 0]
    assert np.std(np.diff(filtered[:, 0], n=2)) < 0.2 * np.std(np.diff(tremor[:, 0], n=2))
    prefix = one_euro_filter(tremor[:120], fps=50, mincutoff_hz=1.2, beta=0.4)
    np.testing.assert_array_equal(prefix, filtered[:120])


def test_spike_repair_bridges_an_isolated_spike_and_leaves_other_frames() -> None:
    qpos = _standing(100)
    qpos[:, 7:] += 0.3 * np.sin(np.linspace(0.0, 2.0, 100))[:, None]
    qpos[50, 10] += 1.0
    limits = GateConfig().kinematic_limits()
    assert kinematic_violations(qpos, 50, limits).any()
    lower = np.full(29, -np.inf)
    upper = np.full(29, np.inf)
    repaired, report = repair_kinematic_spikes(qpos, fps=50, limits=limits, joint_lower=lower, joint_upper=upper)
    assert not kinematic_violations(repaired, 50, limits).any()
    assert report["unrepaired_segment_count"] == 0 and 0 < report["repaired_frame_count"] <= 10
    changed = np.flatnonzero(np.any(repaired != qpos, axis=1))
    np.testing.assert_array_equal(repaired[: changed.min()], qpos[: changed.min()])
    np.testing.assert_array_equal(repaired[changed.max() + 1 :], qpos[changed.max() + 1 :])


def test_root_lift_clears_the_ground_within_the_support_cap() -> None:
    frames = 40
    contact = np.ones(frames, dtype=bool)
    settings: dict[str, Any] = {
        "target_clearance_m": 0.003,
        "airborne_clearance_m": 0.05,
        "fps": 50,
        "max_correction_m": 0.25,
        "max_velocity_m_s": 3.0,
        "max_acceleration_m_s2": 150.0,
    }
    feet = np.full(frames, -0.010)
    correction, report = contact_aware_root_z_correction(feet, {"LeftFoot": feet}, {"LeftFoot": contact}, **settings)
    np.testing.assert_allclose(correction, 0.013)
    assert report["corrected_frame_count"] == frames
    floating = floating_by_body({"LeftFoot": contact}, {"LeftFoot": feet + correction})
    assert floating["LeftFoot"]["floating_frame_count"] == 0
    planted = np.zeros(frames)
    with pytest.raises(ValueError, match="exceeds contact-aware support cap"):
        contact_aware_root_z_correction(np.full(frames, -0.2), {"LeftFoot": planted}, {"LeftFoot": contact}, **settings)


def test_auditor_reads_a_standing_g1() -> None:
    auditor = qc.CollisionAuditor(synthetic.G1_SCENE)
    qpos = _standing(3)
    heights = auditor.ground_heights(qpos)
    assert np.all(heights["nonfoot"] > heights["left_foot"])
    audit = auditor.audit(qpos)
    assert audit["self"]["max_depth_m"] < 0.03 and audit["ground"]["max_depth_m"] == 0.0
    lifted = qpos.copy()
    lifted[:, 2] -= float(np.min(heights["left_foot"]))
    np.testing.assert_allclose(auditor.ground_heights(lifted)["left_foot"], 0.0, atol=1e-12)


def test_motion_writer_uses_backward_differences() -> None:
    writer = HolosomaMotionWriter(synthetic.G1_SCENE)
    qpos = _standing(20)
    yaw = 0.5 * np.arange(20) / 50.0
    qpos[:, 3] = np.cos(yaw / 2)
    qpos[:, 6] = np.sin(yaw / 2)
    qpos[:, 0] = 0.02 * np.arange(20)
    arrays = writer.arrays(qpos)
    assert writer.validate(arrays)["frames"] == 20
    np.testing.assert_allclose(arrays["joint_vel"][:, :3], [[1.0, 0.0, 0.0]] * 20, atol=1e-5)
    np.testing.assert_allclose(arrays["body_ang_vel_w"][:, :, 2], 0.5, atol=1e-5)
    np.testing.assert_allclose(backward_difference(np.arange(4.0)[:, None], 50), [[50.0]] * 4)
    assert angular_velocity(qpos[:, 3:7]).shape == (20, 3)


def test_gates_report_every_failure() -> None:
    gates = GateConfig()
    frames = 100
    collision = {
        "ground": {"max_depth_m": 0.006},
        "self": {"max_depth_m": 0.031},
        "foot_min_z_m": {"left": np.zeros(frames), "right": np.full(frames, -0.006)},
        "self_collision_exemption": {"non_exempt_frames_by_depth": np.full(frames, 0.011)},
    }
    floating = {
        "left": {"floating_contact_fraction": 0.06, "max_consecutive_floating_frames": 1},
        "right": {"floating_contact_fraction": 0.0, "max_consecutive_floating_frames": 6},
    }
    kinematics = {
        "max_root_linear_speed_m_s": 1.0,
        "max_root_angular_speed_rad_s": 1.0,
        "max_actuated_joint_speed_rad_s": 26.0,
        "max_root_linear_acceleration_m_s2": 1.0,
        "max_root_angular_acceleration_rad_s2": 1.0,
        "max_actuated_joint_acceleration_rad_s2": 501.0,
        "actuated_joint_accel_sign_flip_fraction": 0.3,
        "actuated_joint_jerk_p99_rad_s3": 1.0e9,
    }
    structural, quality = qc.gate_reasons(
        gates,
        frames=frames,
        validation={"max_joint_limit_violation_rad": 1.0e-4},
        collision=collision,
        floating=floating,
        support_floating={"LeftShin": {"floating_contact_fraction": 0.5, "max_consecutive_floating_frames": 9}},
        kinematics=kinematics,
        spike_repair={"repaired_frame_fraction": 0.2},
    )
    assert structural == [
        "joint_limit",
        "nonfoot_ground_penetration",
        "right_foot_ground_penetration",
        "severe_self_collision_depth",
        "persistent_self_collision",
    ]
    assert quality == [
        "spike_repair_fraction",
        "LeftShin_floating_fraction",
        "LeftShin_floating_run",
        "left_foot_floating_fraction",
        "right_foot_floating_run",
        "actuated_joint_speed_rad_s",
        "actuated_joint_acceleration_rad_s2",
        "actuated_joint_accel_oscillation",
    ]
    jerk_gated = dataclasses.replace(gates, max_actuated_joint_jerk_p99_rad_s3=1.0)
    _, quality = qc.gate_reasons(
        jerk_gated,
        frames=frames,
        validation={"max_joint_limit_violation_rad": 0.0},
        collision=collision,
        floating=floating,
        support_floating={},
        kinematics=kinematics,
        spike_repair=None,
    )
    assert quality[-1] == "actuated_joint_jerk_p99"
