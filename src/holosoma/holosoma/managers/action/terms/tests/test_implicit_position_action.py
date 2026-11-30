"""No-sim tests for the joint action term that drives the simulator's native PD drive."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import Any, cast

import pytest

from holosoma.config_types.action import ActionManagerCfg, ActionTermCfg, JointControllerCfg
from holosoma.config_values.loco.g1.action import g1_29dof_joint_pos
from holosoma.config_values.robot import g1_29dof
from holosoma.managers.action.terms.joint_control import JointPositionTargetActionTerm, native_joint_drive
from holosoma.managers.randomization.terms.locomotion import setup_torque_rfi

pytestmark = pytest.mark.no_sim

_NATIVE = "holosoma.managers.action.terms.joint_control:JointPositionTargetActionTerm"
_TERM = g1_29dof_joint_pos.terms["joint_control"]


def _action(**changes: Any) -> ActionManagerCfg:
    return replace(g1_29dof_joint_pos, terms={"joint_control": replace(_TERM, func=_NATIVE, **changes)})


def test_native_joint_drive_carries_the_resolved_controller_gains() -> None:
    drive = native_joint_drive(_action(), g1_29dof)

    assert _TERM.controller is not None
    stiffness, damping = _TERM.controller.resolve_gains(g1_29dof)
    assert drive is not None
    assert drive.stiffness == dict(zip(g1_29dof.dof_names, stiffness, strict=True))
    assert drive.damping == dict(zip(g1_29dof.dof_names, damping, strict=True))


def test_the_explicit_torque_term_and_no_action_config_need_no_native_drive() -> None:
    assert native_joint_drive(g1_29dof_joint_pos, g1_29dof) is None
    assert native_joint_drive(None, g1_29dof) is None


@pytest.mark.parametrize(
    "controller",
    [
        None,
        JointControllerCfg(control_type="T", stiffness={"#all": 1.0}, damping={"#all": 0.1}),
        JointControllerCfg(stiffness={"#all": 1.0}, damping={"#all": 0.1}, clip_torques=False),
    ],
)
def test_the_native_drive_needs_a_clipped_position_controller(controller: JointControllerCfg | None) -> None:
    with pytest.raises(ValueError, match="position \\(P\\) controller"):
        native_joint_drive(_action(controller=controller), g1_29dof)


def test_at_most_one_term_uses_the_native_drive() -> None:
    term = replace(_TERM, func=_NATIVE)
    with pytest.raises(ValueError, match="At most one"):
        native_joint_drive(ActionManagerCfg(terms={"a": term, "b": term}), g1_29dof)


def test_torque_rfi_rejects_the_native_drive() -> None:
    term = JointPositionTargetActionTerm.__new__(JointPositionTargetActionTerm)
    env = cast(
        "Any", SimpleNamespace(action_manager=SimpleNamespace(iter_terms=lambda: {"joint_control": term}.items()))
    )

    with pytest.raises(ValueError, match="Torque RFI needs JointPositionActionTerm"):
        setup_torque_rfi(env, cast("Any", None), enabled=True)


def test_an_action_term_cfg_names_the_native_term_by_class() -> None:
    assert ActionTermCfg(func=_NATIVE).func.endswith(":JointPositionTargetActionTerm")
