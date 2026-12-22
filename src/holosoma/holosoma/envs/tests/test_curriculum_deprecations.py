"""Code written for the curriculum on the task keeps working, with deprecation warnings (no sim)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from holosoma.config_types.curriculum import CurriculumManagerCfg
from holosoma.envs.policy_task import PolicyTask
from holosoma.managers.curriculum import CurriculumManager
from holosoma.managers.curriculum.base import CurriculumTermBase

pytestmark = pytest.mark.no_sim


def test_task_curriculum_access_reaches_the_installed_curriculum() -> None:
    task = PolicyTask.__new__(PolicyTask)
    curriculum = CurriculumManager(CurriculumManagerCfg(), SimpleNamespace())
    synced: list[tuple[str, int]] = []
    curriculum.synchronize = lambda *, device, world_size: synced.append((device, world_size))  # type: ignore[method-assign]
    task._metric_sources = [curriculum]

    with pytest.warns(FutureWarning, match="PolicyTask.curriculum_manager is deprecated"):
        assert task.curriculum_manager is curriculum
    with pytest.warns(FutureWarning, match="synchronize_curriculum_state is deprecated"):
        task.synchronize_curriculum_state(device="cpu", world_size=2)

    assert synced == [("cpu", 2)]


def test_a_curriculum_term_written_against_reset_and_step_fails_at_definition() -> None:
    with pytest.raises(TypeError, match="implements reset and step: curriculum terms implement on_episode_end"):

        class _Old(CurriculumTermBase):
            def setup(self) -> None:
                pass

            def reset(self, env_ids: Any) -> None:
                pass

            def step(self) -> None:
                pass
