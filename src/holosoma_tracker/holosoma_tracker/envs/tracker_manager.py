"""Whole-body tracking environment of the Holosoma trackers.

A ``PolicyTask`` whose motion command writes the reset robot state and whose relative body targets are refreshed once
the reset scene is in place. It runs the control frame, the resets and the random draws in the order of the Holosoma
tracker recipe:

- a frame without resets resets only the reward manager (``reset_managers_every_frame``);
- observation noise comes from the global random stream;
- ``compute_reset_observations`` steps the managers before observing, so ``reset_all`` resets every environment,
  steps the managers and observes, without stepping the simulator;
- one frame after a push the pushed environments' root and joint state is written back to the simulation
  (``rewrite_robot_state``), which resets the solver state the next physics step depends on;
- no terminal observations: ``TrackerPPO`` bootstraps a timed-out transition from the state it timed out in;
  ``enable_terminal_observations`` (``TrackerFastSAC``) adds them for timed-out environments;
- ``end_learning_iteration`` averages the episode length across ranks, then refreshes the motion command's sampling
  distributions and rolls its pool; checkpoints carry its sampler counters.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.distributed as dist
from loguru import logger

from holosoma.envs.policy_task import PolicyTask
from holosoma.managers.curriculum.terms.locomotion import AverageEpisodeLengthTracker
from holosoma_tracker import distributed
from holosoma_tracker.command.motion_command import TrackerMotionCommand

MOTION_SAMPLER_STATE_KEY = "motion_sampler"


class TrackerManager(PolicyTask):
    """``PolicyTask`` for the tracker training loop (module docstring)."""

    reset_managers_every_frame = False
    terminal_observations: bool = False

    def _initialize_task_managers(self) -> None:
        super()._initialize_task_managers()
        self.observation_manager.set_noise_generator(None)
        self._pushed_env_ids: list[torch.Tensor] = []

    def _reset_robot_states_callback(
        self, env_ids: torch.Tensor, target_states: dict[str, torch.Tensor] | None = None
    ) -> None:
        # The motion command's reset writes the robot state of the clip frame it draws.
        return

    def _after_reset_synchronization(self, env_ids: torch.Tensor) -> None:
        # A reset does not step: refresh the targets the observations and terminations read, from the reset scene.
        self.motion_command().update_relative_body_targets()
        super()._after_reset_synchronization(env_ids)

    def motion_command(self) -> TrackerMotionCommand:
        command = self.command_manager.get_state("motion_command")
        if not isinstance(command, TrackerMotionCommand):
            raise TypeError(f"TrackerManager needs a TrackerMotionCommand, got {type(command).__name__}")
        return command

    def enable_terminal_observations(self) -> None:
        """Store the terminal observations of timed-out environments in ``extras["final_observations"]``."""
        self.terminal_observations = True

    def _capture_timeout_observations(self) -> None:
        if self.terminal_observations:
            super()._capture_timeout_observations()

    def note_pushed_envs(self, env_ids: torch.Tensor) -> None:
        """Rewrite ``env_ids``' robot state at the next frame (module docstring)."""
        self._pushed_env_ids.append(env_ids.clone())

    def _step_managers(self) -> None:
        self._rewrite_pushed_envs()
        super()._step_managers()

    def _rewrite_pushed_envs(self) -> None:
        if not self._pushed_env_ids:
            return
        env_ids = torch.unique(torch.cat(self._pushed_env_ids))
        self._pushed_env_ids.clear()
        rewrite_robot_state = getattr(self.simulator, "rewrite_robot_state", None)
        if rewrite_robot_state is not None:
            rewrite_robot_state(env_ids)

    def reset_all(self) -> dict[str, Any]:
        self.reset_envs_idx(torch.arange(self.num_envs, device=self.device))
        return self.compute_reset_observations()

    def compute_reset_observations(self, env_ids: torch.Tensor | None = None) -> dict[str, Any]:
        if env_ids is not None:
            raise NotImplementedError("the tracker observes a reset of every environment only")
        # The command steps after resets and before the next termination check; stepping it here gives the reset
        # environments the reference frames the first termination check compares against.
        self._step_managers()
        return super().compute_reset_observations()

    def end_learning_iteration(self, iteration: int) -> None:
        self._average_episode_length_across_ranks()
        self.motion_command().end_learning_iteration(iteration)

    def _average_episode_length_across_ranks(self) -> None:
        if not distributed.is_distributed():
            return
        tracker = self.curriculum_manager.get_term("average_episode_tracker")
        if not isinstance(tracker, AverageEpisodeLengthTracker):
            raise RuntimeError("AverageEpisodeLengthTracker is not registered with the curriculum manager.")
        average = tracker.get_average().detach().to(device=self.device, dtype=torch.float32).clone()
        dist.all_reduce(average, op=dist.ReduceOp.SUM)
        tracker.set_average(average / distributed.world_size(), suppress_update=False)

    def resume_after_iteration(self, completed_iteration: int) -> None:
        self.motion_command().resume_after_iteration(completed_iteration)

    def get_checkpoint_state(self) -> dict[str, Any]:
        state: dict[str, Any] = dict(super().get_checkpoint_state())
        state[MOTION_SAMPLER_STATE_KEY] = self.motion_command().checkpoint_state()
        return state

    def load_checkpoint_state(self, state: dict[str, Any] | None) -> None:
        super().load_checkpoint_state(state)
        sampler_state = (state or {}).get(MOTION_SAMPLER_STATE_KEY)
        if sampler_state is None:
            logger.warning("The checkpoint carries no motion sampler counters; sampling starts from uniform counts")
            return
        self.motion_command().load_checkpoint_state(sampler_state)
        self.reset_all()


__all__ = ["MOTION_SAMPLER_STATE_KEY", "TrackerManager"]
