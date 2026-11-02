"""Torque-saturation logging in ``JointPositionActionTerm`` (no sim)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from holosoma.config_types.action import ActionTermCfg, JointControllerCfg
from holosoma.managers.action.terms.joint_control import JointPositionActionTerm

pytestmark = pytest.mark.no_sim

DOF_NAMES = ["hip_joint", "knee_joint", "ankle_joint"]
LIMITS = torch.tensor([10.0, 20.0, 5.0])
NUM_ENVS = 4
DECIMATION = 2


class _Simulator:
    def __init__(self) -> None:
        self.dof_pos = torch.zeros(NUM_ENVS, len(DOF_NAMES))
        self.dof_vel = torch.zeros(NUM_ENVS, len(DOF_NAMES))
        self.simulator_config = SimpleNamespace(sim=SimpleNamespace(control_decimation_steps=DECIMATION))

    def apply_torques_at_dof(self, torques: torch.Tensor) -> None:
        pass


def _term(*, per_joint: bool = False, clip: bool = True, limits: torch.Tensor = LIMITS) -> JointPositionActionTerm:
    """Torque-controlled term (action == requested torque), clipped to ``LIMITS``."""
    cfg = ActionTermCfg(
        func="holosoma.managers.action.terms.joint_control:JointPositionActionTerm",
        params={"log_torque_sat_per_joint": per_joint},
        controller=JointControllerCfg(control_type="T", clip_torques=clip),
    )
    env = SimpleNamespace(
        num_dof=len(DOF_NAMES),
        num_envs=NUM_ENVS,
        device="cpu",
        dof_names=DOF_NAMES,
        robot_config=SimpleNamespace(dof_names=DOF_NAMES, joint_tags={}),
        torque_limits=limits,
        log_dict={},
        _pending_torque_rfi=(False, 0.0),
        simulator=_Simulator(),
    )
    term = JointPositionActionTerm(cfg, env)
    term.setup()
    return term


def _step(term: JointPositionActionTerm, actions: torch.Tensor) -> None:
    term.process_actions(actions)
    for _ in range(DECIMATION):
        term.apply_actions()


# Envs 0-1 hit the hip limit (10), every env hits the ankle limit (5) on the negative side, and the knee
# request (19) stays below its limit (20).
SATURATING = torch.tensor([[12.0, 1.0, -6.0], [10.0, 1.0, -5.0], [1.0, 19.0, -9.0], [1.0, 19.0, -5.0]])


def test_step_logs_overall_and_worst_joint_fractions() -> None:
    term = _term()
    _step(term, SATURATING)

    log = term.env.log_dict
    assert float(log["torque_sat_frac"]) == pytest.approx(0.5)  # (0.5 + 0 + 1) / 3
    assert float(log["torque_sat_max"]) == pytest.approx(1.0)
    assert not any(key.startswith("torque_sat/") for key in log)


def test_clean_step_after_saturated_step_logs_zero() -> None:
    term = _term()
    _step(term, SATURATING)
    first = term.env.log_dict["torque_sat_frac"]
    _step(term, torch.zeros(NUM_ENVS, len(DOF_NAMES)))
    assert float(first) == pytest.approx(0.5)  # earlier step's logged value is not overwritten
    assert float(term.env.log_dict["torque_sat_frac"]) == pytest.approx(0.0)
    assert float(term.env.log_dict["torque_sat_max"]) == pytest.approx(0.0)


def test_per_joint_keys_behind_flag() -> None:
    term = _term(per_joint=True)
    _step(term, SATURATING)

    log = term.env.log_dict
    assert float(log["torque_sat/hip"]) == pytest.approx(0.5)
    assert float(log["torque_sat/knee"]) == pytest.approx(0.0)
    assert float(log["torque_sat/ankle"]) == pytest.approx(1.0)


def test_unclipped_requests_at_or_above_the_limit_count_as_saturated() -> None:
    term = _term(clip=False)
    actions = torch.zeros(NUM_ENVS, len(DOF_NAMES))
    actions[:, 1] = 25.0  # knee requests 25 > 20, applied unclipped
    _step(term, actions)
    assert float(term.env.log_dict["torque_sat_max"]) == pytest.approx(1.0)
    assert float(term.env.log_dict["torque_sat_frac"]) == pytest.approx(1.0 / 3.0)


def test_unbounded_and_zero_limit_joints_are_left_out_of_the_summary() -> None:
    limits = torch.tensor([10.0, float("inf"), 0.0])
    term = _term(limits=limits, per_joint=True)
    actions = torch.zeros(NUM_ENVS, len(DOF_NAMES))
    actions[:2, 0] = 50.0  # hip saturated in half the envs
    _step(term, actions)
    assert float(term.env.log_dict["torque_sat_max"]) == pytest.approx(0.5)
    assert float(term.env.log_dict["torque_sat_frac"]) == pytest.approx(0.5)
    assert float(term.env.log_dict["torque_sat/knee"]) == 0.0  # |tau| >= inf never holds
