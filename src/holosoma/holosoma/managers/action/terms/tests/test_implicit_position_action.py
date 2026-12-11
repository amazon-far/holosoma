"""No-sim tests for the joint action term that drives the simulator's native PD drive."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch

from holosoma.config_types.action import ActionManagerCfg, ActionTermCfg, JointControllerCfg
from holosoma.config_values.loco.g1.action import g1_29dof_joint_pos
from holosoma.config_values.robot import g1_29dof
from holosoma.managers.action.terms.joint_control import JointPositionTargetActionTerm, native_joint_drive
from holosoma.managers.randomization.terms.locomotion import (
    ActuatorRandomizerState,
    configure_torque_rfi,
    setup_torque_rfi,
)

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


def _env_with_native_term(**fields: Any) -> Any:
    term = JointPositionTargetActionTerm.__new__(JointPositionTargetActionTerm)
    action_manager = SimpleNamespace(get_term=lambda _name: term, iter_terms=lambda: {"joint_control": term}.items())
    return cast("Any", SimpleNamespace(action_manager=action_manager, **fields))


def test_torque_rfi_rejects_the_native_drive() -> None:
    with pytest.raises(ValueError, match="Torque RFI needs JointPositionActionTerm"):
        setup_torque_rfi(_env_with_native_term(), cast("Any", None), enabled=True)


def test_enabling_torque_rfi_at_reset_rejects_the_native_drive() -> None:
    env = _env_with_native_term(
        _pending_torque_rfi=(False, 0.0), randomization_manager=SimpleNamespace(get_state=lambda _name: None)
    )
    configure_torque_rfi(env, None, sampler=cast("Any", None), enabled=False)

    with pytest.raises(ValueError, match="Torque RFI needs JointPositionActionTerm"):
        configure_torque_rfi(env, None, sampler=cast("Any", None), enabled=True)


@pytest.mark.parametrize(("pd_gain", "rfi_lim"), [(False, False), (True, False), (False, True)])
def test_the_actuator_randomizer_rejects_the_native_drive_only_when_it_scales(pd_gain: bool, rfi_lim: bool) -> None:
    env = _env_with_native_term(device="cpu", num_envs=1, num_dof=2)
    state = ActuatorRandomizerState(
        cast("Any", SimpleNamespace(params={"enable_pd_gain": pd_gain, "enable_rfi_lim": rfi_lim})), env
    )

    if pd_gain or rfi_lim:
        with pytest.raises(ValueError, match="enable_pd_gain or enable_rfi_lim"):
            state.setup(cast("Any", None))
    else:
        state.setup(cast("Any", None))


def _target_term(*, joint_drive: object, randomizer: object = None) -> JointPositionTargetActionTerm:
    names = list(g1_29dof.dof_names)
    sim = SimpleNamespace(sim=SimpleNamespace(control_decimation_steps=4))
    env = SimpleNamespace(
        num_dof=len(names),
        num_envs=1,
        device="cpu",
        dof_names=names,
        robot_config=g1_29dof,
        torque_limits=torch.ones(len(names)),
        default_dof_pos=torch.zeros(1, len(names)),
        simulator=SimpleNamespace(joint_drive=joint_drive, simulator_config=sim),
        randomization_manager=SimpleNamespace(get_state=lambda _name: randomizer),
        _pending_torque_rfi=(False, 0.0),
        hooks=SimpleNamespace(add=lambda *_args, **_kwargs: None),
    )
    return JointPositionTargetActionTerm(replace(_TERM, func=_NATIVE), cast("Any", env))


def test_the_native_term_needs_the_simulator_drive() -> None:
    _target_term(joint_drive=native_joint_drive(_action(), g1_29dof)).setup()

    with pytest.raises(ValueError, match="needs the simulator's native joint drive"):
        _target_term(joint_drive=None).setup()


@pytest.mark.parametrize(("pd_gain", "rfi_lim"), [(False, False), (True, False), (False, True)])
def test_the_native_term_rejects_an_actuator_randomizer_that_scales(pd_gain: bool, rfi_lim: bool) -> None:
    randomizer = SimpleNamespace(enable_pd_gain=pd_gain, enable_rfi_lim=rfi_lim)
    term = _target_term(joint_drive=native_joint_drive(_action(), g1_29dof), randomizer=randomizer)

    if pd_gain or rfi_lim:
        with pytest.raises(ValueError, match="enable_pd_gain or enable_rfi_lim"):
            term.setup()
    else:
        term.setup()


def test_an_action_term_cfg_names_the_native_term_by_class() -> None:
    assert ActionTermCfg(func=_NATIVE).func.endswith(":JointPositionTargetActionTerm")
