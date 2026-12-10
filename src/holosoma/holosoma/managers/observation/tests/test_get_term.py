"""``ObservationManager.get_term`` returns a group's built term instances (no sim)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest

from holosoma.config_types.observation import ObservationManagerCfg, ObsGroupCfg, ObsTermCfg
from holosoma.managers.observation.base import FunctionTerm, ObservationTermBase
from holosoma.managers.observation.manager import ObservationManager
from holosoma.utils.safe_torch_import import torch

pytestmark = pytest.mark.no_sim

NUM_ENVS = 2
_HERE = "holosoma.managers.observation.tests.test_get_term"


class ReadCounter(ObservationTermBase):
    """A stateful term that counts its reads."""

    def __init__(self, cfg: Any, env: Any) -> None:
        super().__init__(cfg, env)
        self.reads = 0

    def read(self, env: Any, env_ids: torch.Tensor | None = None, **kwargs: Any) -> torch.Tensor:
        self.reads += 1
        values = torch.zeros(env.num_envs, 1)
        return values if env_ids is None else values[env_ids]


def env_value(env: Any) -> torch.Tensor:
    return env.value


def test_get_term_returns_the_built_term_instances() -> None:
    env = SimpleNamespace(num_envs=NUM_ENVS, device="cpu", value=torch.zeros(NUM_ENVS, 1))
    terms = {"counter": ObsTermCfg(func=f"{_HERE}:ReadCounter"), "value": ObsTermCfg(func=f"{_HERE}:env_value")}
    manager = ObservationManager(ObservationManagerCfg(groups={"policy": ObsGroupCfg(terms=terms)}), env, device="cpu")
    manager.new_frame()
    manager.step()

    # The manager imports this module by its dotted path, which can be a second copy of the module pytest imported.
    counter = manager.get_term("policy", "counter")
    assert type(counter).__name__ == "ReadCounter"
    assert cast("ReadCounter", counter).reads == 1
    assert isinstance(manager.get_term("policy", "value"), FunctionTerm)
    with pytest.raises(KeyError):
        manager.get_term("policy", "missing")
