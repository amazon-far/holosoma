"""Called terms: both kinds use their current config, zero-weight terms are left out, non-term classes are rejected."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest

from holosoma.config_types.reward import RewardManagerCfg, RewardTermCfg
from holosoma.config_types.termination import TerminationManagerCfg, TerminationTermCfg
from holosoma.managers.reward.base import RewardTermBase
from holosoma.managers.reward.manager import RewardManager
from holosoma.managers.termination.manager import TerminationManager
from holosoma.utils.safe_torch_import import torch

pytestmark = pytest.mark.no_sim


def _ones(env: Any, scale: float = 1.0) -> torch.Tensor:
    return torch.full((env.num_envs,), scale)


class _Counter(RewardTermBase):
    def __init__(self, cfg: RewardTermCfg, env: Any) -> None:
        super().__init__(cfg, env)
        self.calls = 0
        self.resets: list[Any] = []

    def on_episode_start(self, env_ids: torch.Tensor | None = None) -> None:
        self.resets.append(env_ids)

    def __call__(self, env: Any, **kwargs: Any) -> torch.Tensor:
        self.calls += 1
        return torch.ones(env.num_envs)


def test_reward_terms_use_the_config_set_after_construction() -> None:
    cfg = RewardManagerCfg(
        terms={
            "func": RewardTermCfg(func=f"{__name__}:_ones", params={"scale": 2.0}, weight=1.0),
            "cls": RewardTermCfg(func=f"{__name__}:_Counter", weight=3.0),
            "off": RewardTermCfg(func=f"{__name__}:_ones", weight=0.0),
        }
    )
    manager = RewardManager(cfg, SimpleNamespace(num_envs=2, max_episode_length_s=1.0), "cpu")
    counter = manager.get_term("cls")

    assert manager.active_terms == ["func", "cls"]
    assert [name for name, _ in manager.iter_terms()] == ["cls"]
    assert torch.equal(manager.compute(dt=0.5), torch.full((2,), 2.0 * 0.5 + 3.0 * 0.5))

    manager.set_term_cfg("func", replace(manager.get_term_cfg("func"), weight=4.0))
    assert torch.equal(manager.compute(dt=0.5), torch.full((2,), 8.0 * 0.5 + 3.0 * 0.5))
    assert counter.calls == 2

    manager.on_episode_start(torch.tensor([1]))
    assert [ids.tolist() for ids in counter.resets] == [[1]]
    with pytest.raises(KeyError, match="'off'"):
        manager.get_term_cfg("off")


class _NotATerm:
    def __init__(self, cfg: Any, env: Any) -> None:
        pass


@pytest.mark.parametrize(
    ("manager", "manager_cfg", "term_cfg", "base"),
    [
        (RewardManager, RewardManagerCfg, RewardTermCfg, "RewardTermBase"),
        (TerminationManager, TerminationManagerCfg, TerminationTermCfg, "TerminationTermBase"),
    ],
    ids=["reward", "termination"],
)
def test_a_class_that_is_not_a_term_is_rejected(manager: Any, manager_cfg: Any, term_cfg: Any, base: str) -> None:
    cfg = manager_cfg(terms={"bad": term_cfg(func=f"{__name__}:_NotATerm")})

    with pytest.raises(TypeError, match=f"'bad' must inherit from {base}"):
        manager(cfg, SimpleNamespace(num_envs=2, max_episode_length_s=1.0), "cpu")
