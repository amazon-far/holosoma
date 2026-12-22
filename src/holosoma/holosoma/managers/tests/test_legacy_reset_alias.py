"""Terms that still override or call ``reset`` keep working as ``on_episode_start``, with a deprecation warning."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from holosoma.managers.reward.base import RewardTermBase

pytestmark = pytest.mark.no_sim

IDS = torch.tensor([1])


class _New(RewardTermBase):
    def __init__(self, calls: list[str]) -> None:
        super().__init__(SimpleNamespace(), SimpleNamespace())  # type: ignore[arg-type]
        self.calls = calls

    def on_episode_start(self, env_ids: torch.Tensor | None = None) -> None:
        self.calls.append("new")

    def __call__(self, env: Any, **kwargs: Any) -> torch.Tensor:
        return torch.zeros(1)


def test_a_reset_override_runs_as_on_episode_start_and_reaches_its_parent() -> None:
    with pytest.warns(FutureWarning, match=r"_Legacy\.reset is deprecated; rename it on_episode_start"):

        class _Legacy(_New):
            def reset(self, env_ids: torch.Tensor | None = None) -> None:
                self.calls.append("legacy")
                super().reset(env_ids)

    class _NewOnLegacy(_Legacy):
        def on_episode_start(self, env_ids: torch.Tensor | None = None) -> None:
            self.calls.append("newest")
            super().on_episode_start(env_ids)

    calls: list[str] = []
    with pytest.warns(FutureWarning):
        _Legacy(calls).on_episode_start(IDS)
        _NewOnLegacy(calls).on_episode_start(IDS)

    assert calls == ["legacy", "new", "newest", "legacy", "new"]


def test_calling_reset_warns_and_runs_on_episode_start() -> None:
    calls: list[str] = []

    with pytest.warns(FutureWarning, match=r"_New\.reset is deprecated; call on_episode_start"):
        _New(calls).reset(IDS)

    assert calls == ["new"]
