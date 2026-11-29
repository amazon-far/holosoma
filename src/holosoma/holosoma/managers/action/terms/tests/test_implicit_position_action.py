"""No-sim tests for joint position control through the simulator's native (implicit) PD drive."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from holosoma.config_types.action import ActionTermCfg, JointControllerCfg
from holosoma.managers.action.terms.joint_control import JointPositionActionTerm, JointPositionTargetActionTerm

pytestmark = pytest.mark.no_sim


def _control(control_type: str = "P", control_mode: str = "explicit_torque") -> JointControllerCfg:
    return JointControllerCfg(
        control_type=control_type,  # type: ignore[arg-type]
        stiffness={"left_hip_pitch_joint": 40.0},
        damping={"left_hip_pitch_joint": 2.5},
        control_mode=control_mode,  # type: ignore[arg-type]
    )


def test_implicit_position_targets_require_position_control() -> None:
    with pytest.raises(ValueError, match="position control"):
        _control(control_type="T", control_mode="implicit_position_target")
    assert _control(control_mode="implicit_position_target").control_mode == "implicit_position_target"


@pytest.mark.parametrize(
    ("term_type", "control_mode"),
    [
        (JointPositionActionTerm, "implicit_position_target"),
        (JointPositionTargetActionTerm, "explicit_torque"),
    ],
)
def test_action_term_rejects_the_other_control_mode(
    term_type: type[JointPositionActionTerm], control_mode: str
) -> None:
    cfg = ActionTermCfg(func="unused", controller=_control(control_mode=control_mode))
    with pytest.raises(ValueError, match="requires controller.control_mode"):
        term_type(cfg, SimpleNamespace())


class _Simulator:
    def __init__(self) -> None:
        self.dof_pos = torch.tensor([[1.0, 2.0]])
        self.dof_vel = torch.tensor([[3.0, 4.0]])
        self.target: torch.Tensor | None = None

    def get_applied_torques_at_dof(self) -> torch.Tensor:
        return torch.tensor([[5.0, 6.0]])

    def apply_position_targets_at_dof(self, target: torch.Tensor) -> None:
        self.target = target.clone()


def test_implicit_action_sends_targets_and_reads_torques_after_the_physics_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    term = JointPositionTargetActionTerm.__new__(JointPositionTargetActionTerm)
    term._randomize_torque_rfi = False
    term._substep_idx = 0
    term._actions_after_delay = torch.tensor([[0.5, -0.5]])
    term.action_scales = torch.tensor([0.2, 0.4])
    term.torques = torch.zeros(1, 2)
    term.torques_substep = torch.zeros(1, 1, 2)
    term.dof_pos_substep = torch.zeros(1, 1, 2)
    term.dof_vel_substep = torch.zeros(1, 1, 2)
    simulator = _Simulator()
    term.env = SimpleNamespace(simulator=simulator, default_dof_pos=torch.tensor([[0.1, 0.2]]))
    monkeypatch.setattr(term, "_compute_torques", lambda _: pytest.fail("implicit control must not compute PD torque"))

    term.apply_actions()

    assert simulator.target is not None
    assert torch.equal(simulator.target, torch.tensor([[0.2, 0.0]]))
    assert torch.equal(term.dof_pos_substep, torch.tensor([[[1.0, 2.0]]]))
    assert torch.count_nonzero(term.torques) == 0

    term._capture_applied_torques()

    assert torch.equal(term.torques, torch.tensor([[5.0, 6.0]]))
    assert torch.equal(term.torques_substep, torch.tensor([[[5.0, 6.0]]]))
    assert term._substep_idx == 1


def test_implicit_action_rejects_torque_rfi() -> None:
    term = JointPositionTargetActionTerm.__new__(JointPositionTargetActionTerm)
    term._randomize_torque_rfi = True
    with pytest.raises(RuntimeError, match="Torque RFI"):
        term.apply_actions()
