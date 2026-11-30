"""Saved configs with the earlier history-initialization spellings and the removed fields still reload."""

from __future__ import annotations

from typing import Any

import pytest

from holosoma.config_values.loco.g1.experiment import g1_29dof
from holosoma.utils.eval_utils import _experiment_config_from_saved

pytestmark = pytest.mark.no_sim


def _saved() -> dict[str, Any]:
    return g1_29dof.to_serializable_dict()


@pytest.mark.parametrize(("saved", "loaded"), [("zero", "zero_pad"), ("repeat_first", "repeat_first_valid_obs")])
def test_earlier_history_initialization_spellings_reload(saved: str, loaded: str) -> None:
    data = _saved()
    for group in data["observation"]["groups"].values():
        group["history_initialization"] = saved

    observation = _experiment_config_from_saved(data).observation

    assert observation is not None
    assert {group.history_initialization for group in observation.groups.values()} == {loaded}


def test_removed_fields_are_dropped() -> None:
    expected = _experiment_config_from_saved(_saved()).to_serializable_dict()
    data = _saved()
    data["training"] |= {"preprocess_hook": "my_package.hooks:prepare", "preprocess_hook_kwargs": "{}"}
    data["reward"]["check_finite"] = True
    for term in data["action"]["terms"].values():
        term["controller"]["control_mode"] = "explicit_torque"

    assert _experiment_config_from_saved(data).to_serializable_dict() == expected
