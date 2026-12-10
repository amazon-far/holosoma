"""``PolicyTask`` resets the command manager while the termination flags of the ended episode are still set (no sim)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch

from holosoma.config_types.termination import TerminationManagerCfg, TerminationTermCfg
from holosoma.envs.policy_task import PolicyTask
from holosoma.managers.termination.manager import TerminationManager

pytestmark = pytest.mark.no_sim

NUM_ENVS = 4
FAILED_ENV, TIMED_OUT_ENV = 1, 3


def fell(env: Any, **_: Any) -> torch.Tensor:
    return torch.arange(env.num_envs) == FAILED_ENV


def timed_out(env: Any, **_: Any) -> torch.Tensor:
    return torch.arange(env.num_envs) == TIMED_OUT_ENV


class _CommandManager:
    """Records the termination flags a command term would read in its ``reset``."""

    def __init__(self, env: PolicyTask) -> None:
        self._env = env

    def reset(self, env_ids: torch.Tensor) -> None:
        self.terminated_at_reset = self._env.termination_manager.terminated[env_ids].clone()
        self.time_outs_at_reset = self._env.termination_manager.time_outs[env_ids].clone()


class _Env(PolicyTask):
    """Just enough of a policy task to reset its managers."""

    def __init__(self) -> None:
        # Deliberately skips BaseTask.__init__, which needs a simulator.
        self.num_envs = NUM_ENVS
        self.device = "cpu"
        self.extras: dict[str, Any] = {}
        self.time_out_buf = torch.zeros(NUM_ENVS, dtype=torch.bool)
        self.episode_count = torch.zeros(NUM_ENVS, dtype=torch.long)
        self._episode_open = torch.zeros(NUM_ENVS, dtype=torch.bool)
        self.reset_manager = cast("Any", SimpleNamespace(reset_scene=lambda _env_ids: None))
        no_state = SimpleNamespace(reset=lambda _env_ids: {})
        self.reward_manager = cast("Any", no_state)
        self.randomization_manager = cast("Any", no_state)
        self.action_manager = cast("Any", no_state)
        self.curriculum_manager = cast("Any", no_state)
        self.command_reset = _CommandManager(self)
        self.command_manager = cast("Any", self.command_reset)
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

    def _prepare_reset(self, env_ids: torch.Tensor) -> None:
        pass

    def _reset_envs_idx_impl(self, env_ids: torch.Tensor, *_: Any) -> None:
        pass

    def _refresh_envs_after_reset(self, env_ids: torch.Tensor) -> None:
        pass

    def _after_reset_synchronization(self, env_ids: torch.Tensor) -> None:
        pass

    def _start_episodes(self, env_ids: torch.Tensor) -> None:
        pass


def test_command_reset_reads_the_ended_episodes_termination_flags() -> None:
    env = _Env()
    reset_flags, timeout_flags = env.termination_manager.check()
    env_ids = (reset_flags | timeout_flags).nonzero(as_tuple=False).flatten()

    env.reset_envs_idx(env_ids)

    assert env_ids.tolist() == [FAILED_ENV, TIMED_OUT_ENV]
    assert env.command_reset.terminated_at_reset.tolist() == [True, False]
    assert env.command_reset.time_outs_at_reset.tolist() == [False, True]
    # Cleared afterwards, so a later reset of the same envs in this frame does not read them again.
    assert not env.termination_manager.terminated.any()
    assert not env.termination_manager.time_outs.any()
