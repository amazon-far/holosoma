"""``PolicyTask`` passes ended episodes to the command manager while their termination flags are still set (no sim)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch

from holosoma.config_types.robot import RobotConfig
from holosoma.config_types.termination import TerminationManagerCfg, TerminationTermCfg
from holosoma.envs.base_task.base_task import BaseTask, _in_run_order
from holosoma.envs.base_task.task_hooks import EpisodeEnd, EpisodeStart
from holosoma.envs.policy_task import PolicyTask
from holosoma.managers.termination.manager import TerminationManager

pytestmark = pytest.mark.no_sim

NUM_ENVS = 4
FAILED_ENV, TIMED_OUT_ENV = 1, 3


def fell(env: Any, **_: Any) -> torch.Tensor:
    return torch.arange(env.num_envs) == FAILED_ENV


def timed_out(env: Any, **_: Any) -> torch.Tensor:
    # The failed env times out on the same frame: it counts as both.
    return (torch.arange(env.num_envs) == TIMED_OUT_ENV) | (torch.arange(env.num_envs) == FAILED_ENV)


class _CommandManager:
    """Records the termination flags a command term would read in its ``on_episode_end``."""

    def __init__(self, env: PolicyTask) -> None:
        self._env = env

    def on_episode_start(self, env_ids: torch.Tensor) -> None:
        pass

    def on_episode_end(self, env_ids: torch.Tensor) -> None:
        self.terminated_at_end = self._env.termination_manager.terminated[env_ids].clone()
        self.time_outs_at_end = self._env.termination_manager.time_outs[env_ids].clone()


class _Env(PolicyTask):
    """Just enough of a policy task to run its episode steps."""

    command_manager: _CommandManager  # type: ignore[assignment]

    def __init__(self) -> None:
        # Deliberately skips BaseTask.__init__, which needs a simulator.
        self.num_envs = NUM_ENVS
        self.device = "cpu"
        self.extras: dict[str, Any] = {}
        self.robot_config = cast("RobotConfig", SimpleNamespace(default_dof_positions=dict))
        self.dof_names = []
        BaseTask._init_buffers(self)
        self.episode_count = torch.zeros(NUM_ENVS, dtype=torch.long)
        self._reset_targets = (None, None)
        no_state = SimpleNamespace(on_episode_start=lambda _env_ids: {})
        self.reward_manager = SimpleNamespace(on_episode_start=lambda _env_ids: {}, episode_extras=lambda _env_ids: {})  # type: ignore[assignment]
        self.randomization_manager = no_state  # type: ignore[assignment]
        self.action_manager = no_state  # type: ignore[assignment]
        self.observation_manager = no_state  # type: ignore[assignment]
        self.simulator = SimpleNamespace(  # type: ignore[assignment]
            sensor_manager=SimpleNamespace(reset_contacts=lambda _env_ids: None),
            simulator_config=SimpleNamespace(sim=SimpleNamespace(num_rerenders_on_reset=0)),
            render_sensors=lambda _env_ids, _count: None,
        )
        self.command_manager = _CommandManager(self)
        self.termination_manager = TerminationManager(
            TerminationManagerCfg(
                terms={
                    "fell": TerminationTermCfg(func=f"{__name__}:fell"),
                    "timed_out": TerminationTermCfg(func=f"{__name__}:timed_out", is_timeout=True),
                }
            ),
            self,
            self.device,
        )

    def _reset_envs_idx_impl(self, *_args: Any) -> None:
        pass

    def _refresh_envs_after_reset(self, env_ids: torch.Tensor) -> None:
        pass


def test_command_terms_read_the_ended_episodes_termination_flags() -> None:
    env = _Env()
    env.request_episode_end(torch.tensor([0]), reasons=("clip_end",))
    env._check_termination()
    env_ids = env._get_reset_env_ids()

    steps = [
        *_in_run_order(env._episode_end_steps(), EpisodeEnd),
        *_in_run_order(env._episode_start_steps(), EpisodeStart),
    ]
    for _key, step in steps:
        step(env_ids)

    assert env.command_manager.terminated_at_end.tolist() == [True, True, False]
    assert env.command_manager.time_outs_at_end.tolist() == [False, True, True]
    # Cleared afterwards, so a later reset of the same envs in this frame does not read them again.
    assert not env.termination_manager.terminated.any()
    assert not env.termination_manager.time_outs.any()
