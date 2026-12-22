"""``PolicyTask`` resets the command manager while the termination flags of the ended episode are still set (no sim)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch

from holosoma.config_types.robot import RobotConfig
from holosoma.config_types.termination import TerminationManagerCfg, TerminationTermCfg
from holosoma.envs.base_task.base_task import BaseTask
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
    """Records the termination flags a command term would read in its ``reset``."""

    def __init__(self, env: PolicyTask) -> None:
        self._env = env

    def on_episode_start(self, env_ids: torch.Tensor) -> None:
        self.terminated_at_reset = self._env.termination_manager.terminated[env_ids].clone()
        self.time_outs_at_reset = self._env.termination_manager.time_outs[env_ids].clone()


class _Env(PolicyTask):
    """Just enough of a policy task to reset its managers."""

    command_manager: _CommandManager  # type: ignore[assignment]

    def __init__(self) -> None:
        # Deliberately skips BaseTask.__init__, which needs a simulator.
        self.num_envs = NUM_ENVS
        self.device = "cpu"
        self.extras: dict[str, Any] = {}
        self.robot_config = cast("RobotConfig", SimpleNamespace(default_dof_positions=dict))
        self.dof_names = []
        BaseTask._init_buffers(self)
        no_state = SimpleNamespace(on_episode_start=lambda _env_ids: {})
        self.reward_manager = no_state  # type: ignore[assignment]
        self.randomization_manager = no_state  # type: ignore[assignment]
        self.action_manager = no_state  # type: ignore[assignment]
        self.curriculum_manager = no_state  # type: ignore[assignment]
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


def test_command_reset_reads_the_ended_episodes_termination_flags() -> None:
    env = _Env()
    env.request_episode_end(torch.tensor([0]), reasons=("clip_end",))
    env._check_termination()
    env_ids = env._get_reset_env_ids()

    env._reset_task_managers(env_ids)

    assert env.command_manager.terminated_at_reset.tolist() == [True, True, False]
    assert env.command_manager.time_outs_at_reset.tolist() == [False, True, True]
    # Cleared afterwards, so a later reset of the same envs in this frame does not read them again.
    assert not env.termination_manager.terminated.any()
    assert not env.termination_manager.time_outs.any()
