"""``sim.all_envs_reset_together`` holds ended episodes and resets every env in one call (no sim)."""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch

from holosoma.config_types.robot import RobotConfig
from holosoma.config_types.termination import TerminationManagerCfg, TerminationTermCfg
from holosoma.envs.base_task.base_task import BaseTask
from holosoma.envs.policy_task import PolicyTask
from holosoma.hooks import HookRegistry, Phase
from holosoma.managers.termination.manager import TerminationManager
from holosoma.task_hooks import EpisodeEnd, FrameEnd

pytestmark = pytest.mark.no_sim

END_LENGTHS = torch.tensor([2, 5, 3, 5])


def ended(env: Any, **_: Any) -> dict[str, torch.Tensor]:
    return {"ended": env.episode_length_buf >= END_LENGTHS}


class _Task(BaseTask):
    """The frame bookkeeping of a task whose envs end their episodes at ``END_LENGTHS``."""

    def __init__(self) -> None:
        # Deliberately skips BaseTask.__init__, which needs a simulator.
        self.num_envs = len(END_LENGTHS)
        self.device = "cpu"
        self.hooks = HookRegistry()
        self.ended: list[tuple[list[int], list[int]]] = []
        self.hooks.add(
            Phase.EPISODE_END,
            lambda env_ids: self.ended.append((env_ids.tolist(), self.episode_length_buf[env_ids].tolist())),
        )
        self.robot_config = cast("RobotConfig", SimpleNamespace(default_dof_positions=dict))
        self.dof_names = []
        self._init_buffers()
        self._episode_open = torch.ones(self.num_envs, dtype=torch.bool)
        self.all_envs_reset_together = True
        self.randomization_manager = SimpleNamespace(step=lambda: None)  # type: ignore[assignment]
        cfg = TerminationManagerCfg(terms={"ended": TerminationTermCfg(func=f"{__name__}:ended")})
        self.termination_manager = TerminationManager(cfg, self, self.device)
        self.resets: list[list[int]] = []
        self._register_step_hooks()
        self.hooks.validate()

    def reset_envs_idx(self, env_ids: Any = None, target_states: Any = None, target_buf: Any = None) -> None:
        self.resets.append(env_ids.tolist())
        self.episode_length_buf[env_ids] = 0
        self._episode_open[env_ids] = True


def test_ended_envs_are_held_until_every_env_resets_in_one_call() -> None:
    task = _Task()
    dones = []
    for _ in range(5):
        task.hooks.emit(Phase.FRAME_END)
        dones.append(task.reset_buf.tolist())
        assert task.episode_end_mask_for("ended").long().tolist() == dones[-1]

    assert dones == [[0, 0, 0, 0], [1, 0, 0, 0], [1, 0, 1, 0], [1, 0, 1, 0], [1, 1, 1, 1]]
    # Each episode ends, with its length, on the frame it completes.
    assert task.ended == [([0], [2]), ([2], [3]), ([1, 3], [5, 5])]
    assert task.resets == [[0, 1, 2, 3]]


_TIMEOUT_CAPTURE_STEPS = {
    FrameEnd.EPISODE_LENGTH,
    FrameEnd.TERMINATION,
    FrameEnd.TIMEOUT_OBSERVATIONS,
    FrameEnd.RESET_COMPLETED_ENVS,
    FrameEnd.OBSERVATIONS,
}


class _Observations:
    """Each env's observation is the frame number it was taken on."""

    def __init__(self, task: _PolicyTask) -> None:
        self._task = task

    def new_frame(self) -> None:
        pass

    def step(self) -> dict[str, torch.Tensor]:
        return {"actor_obs": self._task.frame.expand(self._task.num_envs, 1).clone()}

    def step_terminal(self, env_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"actor_obs": self._task.frame.expand(len(env_ids), 1).clone()}


class _PolicyTask(PolicyTask, _Task):
    """``_Task`` with the policy task's terminal-observation capture; every episode is a timeout."""

    def __init__(self) -> None:
        _Task.__init__(self)
        self.extras: dict[str, Any] = {}
        self.log_dict: dict[str, Any] = {}
        self.rew_buf = torch.zeros(self.num_envs)
        self.frame = torch.zeros(1)
        self.observation_manager = _Observations(self)  # type: ignore[assignment]
        self._timeouts_to_observe = torch.empty(0, dtype=torch.long)
        self.obs_buf_dict = self.observation_manager.step()
        cfg = TerminationManagerCfg(terms={"ended": TerminationTermCfg(func=f"{__name__}:ended", is_timeout=True)})
        self.termination_manager = TerminationManager(cfg, self, self.device)

    def _init_buffers(self) -> None:
        BaseTask._init_buffers(self)

    def _frame_end_steps(self) -> dict[FrameEnd, Callable[[], None]]:
        return {key: step for key, step in super()._frame_end_steps().items() if key in _TIMEOUT_CAPTURE_STEPS}

    def _episode_end_steps(self) -> dict[EpisodeEnd, Callable[[torch.Tensor], None]]:
        return {}


def test_held_timeouts_keep_the_terminal_observation_of_the_frame_they_ended() -> None:
    task = _PolicyTask()
    task.extras["final_observations"] = {"actor_obs": torch.full((4, 1), -1.0)}  # a previous episode's
    for frame in range(1, 6):
        task.frame.fill_(frame)
        task.hooks.emit(Phase.FRAME_END)
        if frame == 4:
            # Held envs 0 and 2 report their own episode's terminal frame, not a previous episode's.
            assert task.extras["final_observations"]["actor_obs"][[0, 2]].flatten().tolist() == [2.0, 3.0]

    assert task.extras["final_observations"]["actor_obs"].flatten().tolist() == [2.0, 5.0, 3.0, 5.0]
