"""Names deprecated until 2027-03-01 keep working with a FutureWarning, or fail loudly where they cannot."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from pydantic import TypeAdapter

from holosoma.config_types.command import CommandManagerCfg, CommandTermCfg
from holosoma.config_types.curriculum import CurriculumManagerCfg, CurriculumTermCfg
from holosoma.config_types.randomization import RandomizationManagerCfg, RandomizationTermCfg
from holosoma.envs.base_task.base_task import BaseTask
from holosoma.envs.policy_task import PolicyTask
from holosoma.managers.command.base import CommandTermBase
from holosoma.managers.command.manager import CommandManager
from holosoma.managers.curriculum import CurriculumManager
from holosoma.managers.curriculum.base import CurriculumTermBase
from holosoma.managers.reward.base import RewardTermBase

pytestmark = pytest.mark.no_sim

IDS = torch.tensor([1])


class _CommandTerm(CommandTermBase):
    def setup(self) -> None:
        pass

    def on_episode_start(self, env_ids: Any) -> None:
        pass

    def step(self) -> None:
        pass


class _RewardTerm(RewardTermBase):
    def __init__(self, calls: list[str]) -> None:
        super().__init__(SimpleNamespace(), SimpleNamespace())  # type: ignore[arg-type]
        self.calls = calls

    def on_episode_start(self, env_ids: torch.Tensor | None = None) -> None:
        self.calls.append("new")

    def __call__(self, env: Any, **kwargs: Any) -> torch.Tensor:
        return torch.zeros(1)


def _get_state() -> None:
    manager = CommandManager(
        CommandManagerCfg(setup_terms={"t": CommandTermCfg(func=f"{__name__}:_CommandTerm")}), SimpleNamespace(), "cpu"
    )
    assert manager.get_state("t") is manager.get_term("t")


def _call_reset() -> None:
    calls: list[str] = []
    _RewardTerm(calls).reset(IDS)
    assert calls == ["new"]


def _command_reset_terms() -> None:
    term = CommandTermCfg(func="m:f")
    cfg = dataclasses.replace(CommandManagerCfg(), reset_terms={"t": term})  # type: ignore[call-arg]
    assert cfg.episode_start_terms == {"t": term}
    assert "reset_terms" not in {f.name for f in dataclasses.fields(cfg)}


def _curriculum_reset_terms() -> None:
    term = CurriculumTermCfg(func="m:g")
    cfg = CurriculumManagerCfg(reset_terms={"t": term})  # type: ignore[call-arg]
    assert cfg.episode_end_terms == {"t": term}


def _saved_randomization_reset_terms() -> None:
    saved = {"reset_terms": {"t": {"func": "m:h"}}, "setup_terms": {}}
    cfg: RandomizationManagerCfg = TypeAdapter(RandomizationManagerCfg).validate_python(saved)
    assert cfg.episode_start_terms == {"t": RandomizationTermCfg(func="m:h")}


def _read_reset_terms() -> None:
    cfg = CommandManagerCfg(episode_start_terms={"t": CommandTermCfg(func="m:f")})
    assert cfg.reset_terms is cfg.episode_start_terms


def _task_with_curriculum() -> tuple[PolicyTask, CurriculumManager]:
    task = PolicyTask.__new__(PolicyTask)
    task.curriculum = CurriculumManager(CurriculumManagerCfg(), SimpleNamespace())
    return task, task.curriculum


def _curriculum_manager() -> None:
    task, curriculum = _task_with_curriculum()
    assert task.curriculum_manager is curriculum


def _synchronize_curriculum_state() -> None:
    task, curriculum = _task_with_curriculum()
    synced: list[tuple[str, int]] = []
    curriculum.synchronize = lambda *, device, world_size: synced.append((device, world_size))  # type: ignore[method-assign]
    task.synchronize_curriculum_state(device="cpu", world_size=2)
    assert synced == [("cpu", 2)]


@pytest.mark.parametrize(
    ("use", "match"),
    [
        (_get_state, r"CommandManager\.get_state is deprecated; use get_term"),
        (_call_reset, r"_RewardTerm\.reset is deprecated; call on_episode_start"),
        (_command_reset_terms, r"CommandManagerCfg\.reset_terms is deprecated; use episode_start_terms"),
        (_curriculum_reset_terms, r"CurriculumManagerCfg\.reset_terms is deprecated; use episode_end_terms"),
        (_saved_randomization_reset_terms, r"RandomizationManagerCfg\.reset_terms is deprecated"),
        (_read_reset_terms, r"CommandManagerCfg\.reset_terms is deprecated"),
        (_curriculum_manager, r"PolicyTask\.curriculum_manager is deprecated"),
        (_synchronize_curriculum_state, r"synchronize_curriculum_state is deprecated"),
    ],
    ids=lambda case: getattr(case, "__name__", "").lstrip("_") or None,
)
def test_deprecated_name_warns_and_still_works(use: Callable[[], None], match: str) -> None:
    with pytest.warns(FutureWarning, match=match) as warnings:
        use()

    assert any("2027-03-01" in str(warning.message) for warning in warnings)


def test_a_reset_override_runs_as_on_episode_start_and_reaches_its_parent() -> None:
    with pytest.warns(FutureWarning, match=r"_Legacy\.reset is deprecated; rename it on_episode_start"):

        class _Legacy(_RewardTerm):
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


def _both_term_names() -> None:
    term = CommandTermCfg(func="m:f")
    CommandManagerCfg(reset_terms={"a": term}, episode_start_terms={"b": term})  # type: ignore[call-arg]


def _curriculum_term_with_reset_and_step() -> None:
    class _Old(CurriculumTermBase):
        def setup(self) -> None:
            pass

        def reset(self, env_ids: Any) -> None:
            pass

        def step(self) -> None:
            pass


def _removed_task_override() -> None:
    class _OldTask(BaseTask):
        def _reset_task_managers(self, env_ids: object) -> None:
            pass


@pytest.mark.parametrize(
    ("use", "error", "match"),
    [
        (_both_term_names, ValueError, "sets both reset_terms and episode_start_terms"),
        (
            _curriculum_term_with_reset_and_step,
            TypeError,
            "implements reset and step: curriculum terms implement on_episode_end",
        ),
        (
            _removed_task_override,
            TypeError,
            r"_reset_task_managers: BaseTask does not call it; hook Phase.EPISODE_START",
        ),
    ],
    ids=["both_term_names", "curriculum_reset_and_step", "removed_task_override"],
)
def test_usage_that_cannot_be_forwarded_fails_loudly(
    use: Callable[[], None], error: type[Exception], match: str
) -> None:
    with pytest.raises(error, match=match):
        use()
