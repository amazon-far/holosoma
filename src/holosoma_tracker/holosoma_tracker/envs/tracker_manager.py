"""Whole-body tracking environment of the Holosoma trackers.

A ``PolicyTask`` whose motion command writes the reset robot state and whose relative body targets are refreshed once
the reset scene is in place. Relative to the core ``PolicyTask``:

- ``reset_all`` resets every environment and computes observations without stepping the simulator, keeping the motion
  sampler's state;
- no terminal observations: ``TrackerPPO`` bootstraps a timed-out transition from the state it timed out in;
  ``enable_terminal_observations`` (``TrackerFastSAC``) adds them for timed-out environments;
- ``end_learning_iteration`` refreshes the motion command's sampling distributions and rolls its pool; checkpoints
  carry its sampler counters.

``set_frame_order("tracker")`` (``TrackerPPOConfig.frame_order``, the Holosoma-Local default) runs the control frame,
the resets and the random draws in the order of the Holosoma tracker recipe: the managers reset in the recipe's order,
observation noise comes from the global random stream, ``compute_reset_observations`` steps the managers before
observing, the average episode length is averaged across ranks before the motion command's end-of-iteration work, and
one frame after a push the pushed environments' root and joint state is written back to the simulation
(``rewrite_robot_state``), which resets the solver state the next physics step depends on.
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
FRAME_ORDERS = ("core", "tracker")


class TrackerManager(PolicyTask):
    """``PolicyTask`` for the tracker training loop (module docstring)."""

    frame_order: str = "core"
    terminal_observations: bool = False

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

    def set_frame_order(self, frame_order: str) -> None:
        """Select the frame order, ``"core"`` or ``"tracker"`` (module docstring), before the first reset."""
        if frame_order not in FRAME_ORDERS:
            raise ValueError(f"frame_order must be one of {FRAME_ORDERS}, got {frame_order!r}")
        if frame_order == self.frame_order:
            return
        if frame_order != "tracker":
            raise ValueError("the tracker frame order cannot be switched off once it is on")
        if not hasattr(self.observation_manager, "_noise_generator"):
            raise RuntimeError("the observation manager has no noise generator to replace with the global stream")
        self.frame_order = frame_order
        self._pushed_env_ids: list[torch.Tensor] = []
        self.observation_manager._noise_generator = None

    def enable_terminal_observations(self) -> None:
        """Store the terminal observations of timed-out environments in ``extras["final_observations"]``."""
        self.terminal_observations = True

    def note_pushed_envs(self, env_ids: torch.Tensor) -> None:
        """Tracker frame order: rewrite ``env_ids``' robot state at the next frame (module docstring)."""
        if self.frame_order == "tracker":
            self._pushed_env_ids.append(env_ids.clone())

    def _step_managers(self) -> None:
        if self.frame_order == "tracker":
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
        if self.frame_order != "tracker":
            # The command steps after resets and before the next termination check; stepping it here gives the reset
            # environments the reference frames the first termination check compares against.
            self._step_managers()
        return self.compute_reset_observations()

    def compute_reset_observations(self, env_ids: torch.Tensor | None = None) -> dict[str, Any]:
        if self.frame_order == "tracker":
            if env_ids is not None:
                raise NotImplementedError("the tracker frame order observes a reset of every environment only")
            self._step_managers()
        return super().compute_reset_observations(env_ids)

    def _evaluate_frame(self, env_ids: torch.Tensor) -> None:
        self.motion_command().record_terminations(self.termination_manager.terminated)
        self.observation_manager.new_frame()
        self._pre_compute_observations_callback()
        self._compute_reward()
        self._update_log_dict()
        if self.terminal_observations:
            timeout_ids = self.time_out_buf.nonzero(as_tuple=False).flatten()
            if timeout_ids.numel() > 0:
                self._store_final_observations(timeout_ids, self.observation_manager.step_terminal(timeout_ids))

    def reset_envs_idx(
        self,
        env_ids: torch.Tensor | None = None,
        target_states: dict[str, Any] | None = None,
        target_buf: dict[str, Any] | None = None,
    ) -> None:
        if self.frame_order != "tracker":
            super().reset_envs_idx(env_ids, target_states, target_buf)
            return
        if env_ids is None:
            self.episode_length_buf.zero_()
            env_ids = torch.arange(self.num_envs, device=self.device)
        else:
            env_ids = self._ensure_long_tensor(env_ids)
        if env_ids.numel() == 0:
            # Episode statistics for the logger (no environment, no state); no manager resets.
            self._reset_reward_manager(env_ids)
            return
        self._end_episodes(env_ids[self._episode_open[env_ids]])
        self._prepare_reset(env_ids)
        self._reset_envs_idx_impl(env_ids, target_states, target_buf)
        self._reset_reward_manager(env_ids)
        self.episode_count[env_ids.to("cpu")] += 1
        self.randomization_manager.reset(env_ids)
        self.action_manager.reset(env_ids)
        self.command_manager.reset(env_ids)
        self.curriculum_manager.reset(env_ids)
        self.termination_manager.reset(env_ids)
        self.reset_manager.reset_scene(env_ids)
        self._refresh_envs_after_reset(env_ids)
        self._after_reset_synchronization(env_ids)
        self._start_episodes(env_ids)

    def _reset_reward_manager(self, env_ids: torch.Tensor) -> None:
        reward_extras = self.reward_manager.reset(env_ids)
        for key in ("episode", "episode_all", "raw_episode", "raw_episode_all"):
            self.extras[key] = reward_extras.get(key, {})
        self.extras["time_outs"] = self.time_out_buf

    def end_learning_iteration(self, iteration: int) -> None:
        if self.frame_order == "tracker":
            self._average_episode_length_across_ranks()
        self.motion_command().end_learning_iteration(iteration)

    def _average_episode_length_across_ranks(self) -> None:
        if not distributed.is_distributed():
            return
        tracker = self.curriculum_manager.get_term("average_episode_tracker")
        if not isinstance(tracker, AverageEpisodeLengthTracker):
            raise RuntimeError("AverageEpisodeLengthTracker is not registered with the curriculum manager.")
        average = tracker.get_average().detach().to(device=self.device, dtype=torch.float32)
        weight = average.new_ones(())
        zero = average.new_zeros(())
        # Five slots, packed and reduced together: a fixed summation order.
        packed = torch.stack([average * weight, zero * zero, weight, zero, zero])
        dist.all_reduce(packed, op=dist.ReduceOp.SUM)
        synchronized = packed[0] / packed[2].clamp_min(torch.finfo(packed.dtype).tiny)
        tracker.average_episode_length = synchronized.detach().to(tracker.average_episode_length.dtype).clone()
        tracker._suppress_next_update = False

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


__all__ = ["FRAME_ORDERS", "MOTION_SAMPLER_STATE_KEY", "TrackerManager"]
