"""Task options for subclasses: the manager resets of a frame without resets, the observation noise stream and the
episode-length tracker's update suppression (no sim)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from holosoma.envs.policy_task import PolicyTask
from holosoma.managers.curriculum.terms.locomotion import AverageEpisodeLengthTracker

pytestmark = pytest.mark.no_sim


def _recorder(calls: list[str], name: str, result: Any = None) -> Any:
    def reset(_ids: torch.Tensor) -> Any:
        calls.append(name)
        return result

    return reset


def _task(calls: list[str], *, every_frame: bool) -> Any:
    task: Any = object.__new__(PolicyTask)
    task.reset_managers_every_frame = every_frame
    task.extras = {}
    task.time_out_buf = torch.zeros(2, dtype=torch.bool)
    task.reward_manager = SimpleNamespace(reset=_recorder(calls, "reward", {}))
    for name in ("randomization", "action", "command", "curriculum", "termination"):
        setattr(task, f"{name}_manager", SimpleNamespace(reset=_recorder(calls, name)))
    return task


@pytest.mark.parametrize("every_frame", [True, False])
def test_a_frame_without_resets_resets_every_manager_unless_turned_off(every_frame: bool) -> None:
    calls: list[str] = []
    task = _task(calls, every_frame=every_frame)
    PolicyTask._reset_task_managers(task, torch.zeros(0, dtype=torch.long))
    managers = ["randomization", "action", "command", "curriculum", "termination"]
    expected = ["reward", *managers] if every_frame else ["reward"]
    assert calls == expected
    calls.clear()
    PolicyTask._reset_task_managers(task, torch.tensor([1]))
    assert calls == ["reward", *managers]
    assert task.extras["time_outs"] is task.time_out_buf


def test_set_average_sets_whether_the_next_update_is_skipped() -> None:
    tracker: Any = object.__new__(AverageEpisodeLengthTracker)
    tracker.env = SimpleNamespace(device="cpu")
    tracker.num_compute_average_epl = 1
    tracker.average_episode_length = torch.tensor(0.0)
    tracker._suppress_next_update = False
    tracker.set_average(10.0)
    tracker.update(torch.tensor([0]), torch.tensor([50.0]))
    assert tracker.get_average_value() == 10.0
    tracker.set_average(11.0)
    tracker.set_average(12.0, suppress_update=False)
    tracker.update(torch.tensor([0]), torch.tensor([50.0]))
    assert tracker.get_average_value() == 50.0


def test_command_and_randomization_terms_checkpoint_their_state() -> None:
    class _Term:
        value = 3

        def state_dict(self) -> dict[str, int]:
            return {"value": self.value}

        def load_state_dict(self, state: dict[str, int]) -> None:
            self.value = state["value"]

    term = _Term()
    stages = SimpleNamespace(setup_terms={"sampler": None}, reset_terms={"sampler": None}, step_terms={})
    task: Any = object.__new__(PolicyTask)
    task.curriculum_manager = SimpleNamespace(state_dict=dict)
    task.command_manager = SimpleNamespace(cfg=stages, get_state=lambda name: term if name == "sampler" else None)
    task.randomization_manager = SimpleNamespace(cfg=SimpleNamespace(), get_state=lambda _name: None)
    state = PolicyTask.get_checkpoint_state(task)
    assert state == {"command": {"sampler": {"value": 3}}}
    term.value = 0
    PolicyTask.load_checkpoint_state(task, state)
    assert term.value == 3
