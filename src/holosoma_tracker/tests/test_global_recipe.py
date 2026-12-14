"""``holosoma-global``: the explicit-torque joint drive of its action term and its randomization state terms."""

from __future__ import annotations

from typing import Any

import pytest

from holosoma.managers.action.terms.joint_control import native_joint_drive
from holosoma.managers.randomization.terms.locomotion import PushRandomizerState
from holosoma.managers.utils import resolve_callable
from holosoma_tracker.config_values.experiment import holosoma_global, holosoma_global_superodom

EXP = holosoma_global


def test_the_action_term_drives_explicit_torques() -> None:
    assert EXP.action is not None
    # Explicit torque: the action term computes the PD torques itself.
    assert native_joint_drive(EXP.action, EXP.robot) is None


@pytest.mark.parametrize("experiment", [holosoma_global, holosoma_global_superodom], ids=["mocap", "super_odometry"])
def test_each_randomization_state_term_is_one_class_and_the_pushes_are_core(experiment: Any) -> None:
    # The randomization manager shares one instance per term name across its stages and rejects a second class.
    classes: dict[str, set[type]] = {}
    cfg = experiment.randomization
    for terms in (cfg.setup_terms, cfg.reset_terms, cfg.step_terms):
        for name, term in terms.items():
            func = resolve_callable(term.func, context="randomization term")
            if isinstance(func, type):
                classes.setdefault(name, set()).add(func)
    assert {name: found for name, found in classes.items() if len(found) > 1} == {}
    assert classes["push_randomizer_state"] == {PushRandomizerState}
