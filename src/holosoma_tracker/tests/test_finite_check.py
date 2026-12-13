"""The finite-check plugin stops on non-finite actions, processed actions or rewards."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from holosoma.config_values.experiment import get_annotated_experiment_config
from holosoma.hooks import Phase
from holosoma.utils.config_registry import parse_config
from holosoma_tracker.finite_check import FiniteCheckPlugin, FiniteCheckPluginConfig, finite_check


def _task(actions: torch.Tensor, processed: torch.Tensor, rewards: torch.Tensor) -> tuple[Any, list[Any]]:
    added: list[Any] = []
    term = SimpleNamespace(processed_actions=processed)
    manager = SimpleNamespace(action=actions, active_terms=["joint_control"], get_term=lambda _name: term)
    hooks = SimpleNamespace(add=lambda phase, callback, **kwargs: added.append((phase, callback, kwargs)))
    return SimpleNamespace(action_manager=manager, rew_buf=rewards, hooks=hooks), added


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        ("actions", r"Non-finite actions in envs \[1\]"),
        ("processed", r"Non-finite processed actions of 'joint_control' in envs \[1\]"),
        ("rewards", r"Non-finite rewards in envs \[1\]"),
    ],
)
def test_the_check_names_the_non_finite_values_and_envs(bad: str, message: str) -> None:
    values = {"actions": torch.zeros(3, 2), "processed": torch.zeros(3, 2), "rewards": torch.zeros(3)}
    task, added = _task(**values)
    plugin = FiniteCheckPlugin(FiniteCheckPluginConfig(every=4), task)
    ((phase, callback, kwargs),) = added
    assert (phase, callback, kwargs["every"]) == (Phase.FRAME_BEGIN, plugin.check, 4)
    plugin.check()
    values[bad][1] = float("nan") if bad != "rewards" else float("inf")
    with pytest.raises(FloatingPointError, match=message):
        plugin.check()


def test_the_check_is_a_plugin_preset() -> None:
    config: Any = parse_config(
        get_annotated_experiment_config, args=["exp:holosoma-local", "plugin.finite_check:finite-check"]
    )
    assert config.plugin == {"finite_check": finite_check}
