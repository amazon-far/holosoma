from __future__ import annotations

import copy
import math
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch

from holosoma.config_types.randomization import RandomizationTermCfg
from holosoma.config_types.simulator import JointDriveCfg
from holosoma.managers.action.terms.joint_control import native_joint_drive
from holosoma.utils.sampler import STAGE_RESET, STAGE_STEP, TermSampler
from holosoma_tracker.config_values.recipe import holosoma_local_action, holosoma_local_randomization
from holosoma_tracker.config_values.robot import G1_MODEL15_DOF_NAMES, g1_29dof_model15, g1_29dof_model15_controller
from holosoma_tracker.robots import g1_model15
from holosoma_tracker.terms.observation import constant, future_frame_indices, reserved_zeros
from holosoma_tracker.terms.randomization import (
    REFERENCE_PITCH_BIAS_TERM,
    ReferencePitchBias,
    bias_joint_pos,
    bias_ref_quat,
)

# ---------------------------------------------------------------------------------------------------- reference pitch


def test_bias_rotates_the_reference_about_the_ankles() -> None:
    bias = torch.tensor([0.1, -0.2])
    joint_pos = torch.zeros(2, 5, 29)
    biased = bias_joint_pos(joint_pos, bias, [13, 14])
    assert torch.all(biased[0, :, 13:15] == -0.1)
    assert torch.allclose(biased[1, :, 13:15], torch.tensor(0.2))
    assert torch.count_nonzero(biased[:, :, :13]) == 0
    identity = torch.tensor([0.0, 0.0, 0.0, 1.0]).expand(2, 5, 4)
    pitched = bias_ref_quat(identity, bias)
    expected = torch.tensor([[0.0, math.sin(0.05), 0.0, math.cos(0.05)], [0.0, math.sin(-0.1), 0.0, math.cos(-0.1)]])
    torch.testing.assert_close(pitched, expected[:, None, :].expand(2, 5, 4))


def _pitch_term(**params: Any) -> tuple[ReferencePitchBias, Any]:
    env = SimpleNamespace(
        num_envs=64,
        device="cpu",
        dt=0.02,
        is_evaluating=False,
        simulator=SimpleNamespace(dof_names=list(G1_MODEL15_DOF_NAMES)),
    )
    cfg = RandomizationTermCfg(func="holosoma_tracker.terms.randomization:ReferencePitchBias", params=params)
    term = ReferencePitchBias(cfg, env)
    term.setup(TermSampler.bind(0, REFERENCE_PITCH_BIAS_TERM, STAGE_RESET, torch.zeros(64, dtype=torch.long)))
    return term, env


def test_pitch_bias_starts_in_range_on_active_episodes_and_decays_to_its_target() -> None:
    term, env = _pitch_term(active_prob=0.5, initial_deg=[-2.0, 1.0], target_deg=[-8.0, 3.0], hold_s=[5.0, 20.0])
    degree = math.pi / 180.0
    assert 0 < int(term.active.sum()) < 64
    assert torch.all(term.bias[~term.active] == 0.0)
    active = term.bias[term.active]
    assert torch.all((active >= -2.0 * degree - 1e-6) & (active <= 1.0 * degree + 1e-6))
    gap = (term.target - term.bias).abs()
    term.step(TermSampler.bind(0, REFERENCE_PITCH_BIAS_TERM, STAGE_STEP, torch.zeros(64, dtype=torch.long)))
    torch.testing.assert_close((term.target - term.bias).abs(), gap * (1.0 - 0.02 / 3.0))
    assert term.ankle_pitch_indices() == [13, 14]
    env.is_evaluating = True
    term.step(TermSampler.bind(0, REFERENCE_PITCH_BIAS_TERM, STAGE_STEP, torch.zeros(64, dtype=torch.long)))
    assert torch.count_nonzero(term.bias) == 0


def test_pitch_bias_preset_is_configured_under_the_name_the_observations_read() -> None:
    names = [
        name
        for stage in ("setup_terms", "reset_terms", "step_terms")
        for name in getattr(holosoma_local_randomization, stage)
    ]
    assert names.count(REFERENCE_PITCH_BIAS_TERM) == 3


# ---------------------------------------------------------------------------------------------------- observation


def test_future_frames_stay_inside_the_clip() -> None:
    command = SimpleNamespace(
        motion=SimpleNamespace(motion_start_idx=torch.tensor([0, 10]), motion_end_idx=torch.tensor([10, 13])),
        motion_ids=torch.tensor([0, 0, 1]),
        time_steps=torch.tensor([0, 7, 11]),
    )
    frames = future_frame_indices(cast("Any", command))
    assert frames.tolist() == [[0, 2, 4, 6, 8], [7, 9, 9, 9, 9], [11, 12, 12, 12, 12]]


def test_reserved_and_constant_inputs() -> None:
    env = SimpleNamespace(num_envs=3, device="cpu")
    assert reserved_zeros(env, 240).shape == (3, 240)
    torch.testing.assert_close(constant(env, [1.0, 0.0, 0.0]), torch.tensor([[1.0, 0.0, 0.0]] * 3))


# ---------------------------------------------------------------------------------------------------- Model 15 plant


def test_model15_plant_gains_follow_its_convention() -> None:
    plant = g1_model15.load_g1_model15()
    assert plant["unitree_mode_machine"] == 15
    kp = g1_model15.joint_values("kp", G1_MODEL15_DOF_NAMES)
    omega = 2.0 * math.pi * 10.0
    armature = g1_model15.joint_values("armature", G1_MODEL15_DOF_NAMES)
    assert all(math.isclose(k, a * omega**2, rel_tol=1e-5) for k, a in zip(kp, armature, strict=False))
    tampered = copy.deepcopy(plant)
    tampered["joints"][0]["kp"] *= 1.01
    with pytest.raises(ValueError, match="gain convention"):
        g1_model15._validate(tampered)


def test_model15_preset_reads_the_plant_file() -> None:
    robot = g1_29dof_model15
    names = list(robot.dof_names)
    assert names == list(G1_MODEL15_DOF_NAMES)
    assert robot.dof_effort_limits == dict(zip(names, g1_model15.joint_values("effort_limit", names), strict=True))
    assert robot.dof_armature == dict(zip(names, g1_model15.joint_values("armature", names), strict=True))
    lower, upper = g1_model15.joint_ranges(names)
    assert robot.dof_pos_limits == dict(zip(names, zip(lower, upper, strict=True), strict=True))
    controller = g1_29dof_model15_controller
    assert controller.resolve_gains(robot) == (
        g1_model15.joint_values("kp", names),
        g1_model15.joint_values("kd", names),
    )
    assert native_joint_drive(holosoma_local_action, robot) == JointDriveCfg(
        stiffness=dict(zip(names, g1_model15.joint_values("kp", names), strict=True)),
        damping=dict(zip(names, g1_model15.joint_values("kd", names), strict=True)),
    )
    assert robot.asset.urdf_file == "@holosoma_tracker/robots/g1_29dof_with_hand.urdf"
