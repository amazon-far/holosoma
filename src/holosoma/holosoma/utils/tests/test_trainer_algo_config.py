"""A saved run reloads its ``algo.config`` as the config type its trainer declares."""

from __future__ import annotations

import dataclasses
import sys
import types
from typing import Any

import pytest
from pydantic.dataclasses import dataclass

from holosoma.agents.ppo.ppo import PPO
from holosoma.config_types.algo import PPOConfig
from holosoma.config_types.experiment import ExperimentConfig
from holosoma.utils.eval_utils import _experiment_config_from_saved

pytestmark = pytest.mark.no_sim


@dataclass(frozen=True)
class _ExtendedPPOConfig(PPOConfig):
    extra_weight: float = 0.5


class _ExtendedPPO(PPO):
    config: _ExtendedPPOConfig


@pytest.fixture
def saved(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    module = types.ModuleType("_trainer_algo_config_test")
    module._ExtendedPPO = _ExtendedPPO  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, module.__name__, module)
    experiment = ExperimentConfig()
    base: Any = experiment.algo
    fields = {field.name: getattr(base.config, field.name) for field in dataclasses.fields(PPOConfig)}
    algo = dataclasses.replace(
        base, _target_=f"{module.__name__}._ExtendedPPO", config=_ExtendedPPOConfig(**fields, extra_weight=2.0)
    )
    return dataclasses.replace(experiment, algo=algo).to_serializable_dict()


def test_a_trainer_config_subclass_keeps_its_fields_through_a_reload(saved: dict[str, Any]) -> None:
    config = _experiment_config_from_saved(saved).algo.config

    assert isinstance(config, _ExtendedPPOConfig)
    assert config.extra_weight == 2.0


def test_saved_fields_the_reloaded_type_does_not_define_raise(saved: dict[str, Any]) -> None:
    saved["algo"]["config"]["no_such_field"] = 1

    with pytest.raises(ValueError, match="no_such_field"):
        _experiment_config_from_saved(saved)
