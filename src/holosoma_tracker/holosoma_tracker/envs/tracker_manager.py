"""Whole-body tracking environments of the Holosoma trackers.

``TrackerTask`` (Holosoma-Global) is a ``PolicyTask`` whose checkpoints also carry the ``state_dict()`` of its
class-based command and randomization terms, under ``env_state[<manager>][<term>]``.

``TrackerManager`` (Holosoma-Local) is a ``TrackerTask`` whose motion command writes the reset robot state and whose
relative body targets are refreshed once the reset scene is in place (``EpisodeStart.FORWARD_KINEMATICS``). It runs
the control frame, the resets and the random draws in the order of the Holosoma tracker recipe:

- observation noise comes from the global random stream;
- ``compute_reset_observations`` runs the command and randomization frame steps before observing, so ``reset_all``
  resets every environment, steps them and observes, without stepping the simulator;
- one frame after a push the pushed environments' root and joint state is written back to the simulation
  (``rewrite_robot_state``) before the command steps, which resets the solver state the next physics step depends
  on;
- no terminal observations: ``TrackerPPO`` bootstraps a timed-out transition from the state it timed out in;
  ``enable_terminal_observations`` (``TrackerFastSAC``) adds them for timed-out environments;
- ``end_learning_iteration`` averages the episode length across ranks, then refreshes the motion command's sampling
  distributions and rolls its pool; checkpoints carry its sampler counters.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from loguru import logger

from holosoma.envs.policy_task import PolicyTask
from holosoma.managers.curriculum.terms.locomotion import AverageEpisodeLengthTracker
from holosoma.task_hooks import EpisodeStart, FrameEnd
from holosoma_tracker import distributed
from holosoma_tracker.command.config import MOTION_COMMAND_TERM
from holosoma_tracker.command.motion_command import TrackerMotionCommand

TERM_STATE_MANAGERS = ("command", "randomization")


def _term_states(manager: Any) -> dict[str, Any]:
    """The non-empty ``state_dict()`` of ``manager``'s class-based terms, by term name."""
    states: dict[str, Any] = {}
    for name, term in manager.iter_terms():
        state_dict = getattr(term, "state_dict", None)
        if callable(state_dict) and (term_state := state_dict()):
            states[name] = term_state
    return states


class TrackerTask(PolicyTask):
    """``PolicyTask`` that checkpoints its command and randomization term state (module docstring)."""

    def get_checkpoint_state(self) -> dict[str, Any]:
        state = super().get_checkpoint_state()
        for key in TERM_STATE_MANAGERS:
            if term_states := _term_states(getattr(self, f"{key}_manager")):
                state[key] = term_states
        return state

    def load_checkpoint_state(self, state: dict[str, Any] | None) -> None:
        state = dict(state or {})
        for key in TERM_STATE_MANAGERS:
            manager = getattr(self, f"{key}_manager")
            for name, term_state in (state.pop(key, None) or {}).items():
                term = manager.get_term(name)
                if term is None or not callable(getattr(term, "load_state_dict", None)):
                    logger.warning(f"Checkpoint has {key} state for unknown term '{name}'; ignoring it.")
                    continue
                term.load_state_dict(term_state)
        super().load_checkpoint_state(state)


class TrackerManager(TrackerTask):
    """``TrackerTask`` for the tracker training loop (module docstring)."""

    terminal_observations: bool = False

    def _initialize_task_managers(self) -> None:
        super()._initialize_task_managers()
        self.observation_manager._noise_generator = None
        self._pushed_env_ids: list[torch.Tensor] = []

    def _reset_robot_states_callback(
        self, env_ids: torch.Tensor, target_states: dict[str, torch.Tensor] | None = None
    ) -> None:
        # The motion command's reset writes the robot state of the clip frame it draws.
        return

    def _episode_start_steps(self) -> dict[EpisodeStart, Callable[[torch.Tensor], None]]:
        steps = super()._episode_start_steps()
        forward_kinematics = steps[EpisodeStart.FORWARD_KINEMATICS]

        def refresh_after_reset(env_ids: torch.Tensor) -> None:
            forward_kinematics(env_ids)
            # A reset does not step: refresh the targets the observations and terminations read, from the reset scene.
            self.motion_command().update_relative_body_targets()

        return {**steps, EpisodeStart.FORWARD_KINEMATICS: refresh_after_reset}

    def _frame_end_steps(self) -> dict[FrameEnd, Callable[[], None]]:
        steps = super()._frame_end_steps()
        step_commands = steps[FrameEnd.COMMANDS]

        def commands() -> None:
            self._rewrite_pushed_envs()
            step_commands()

        return {**steps, FrameEnd.COMMANDS: commands}

    def motion_command(self) -> TrackerMotionCommand:
        command = self.command_manager.get_term(MOTION_COMMAND_TERM)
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
        steps = self._frame_end_steps()
        steps[FrameEnd.COMMANDS]()
        steps[FrameEnd.RANDOMIZATION]()
        return super().compute_reset_observations()

    def end_learning_iteration(self, iteration: int) -> None:
        self._average_episode_length_across_ranks()
        self.motion_command().end_learning_iteration(iteration)

    def _average_episode_length_across_ranks(self) -> None:
        if not distributed.is_distributed():
            return
        tracker = None if self.curriculum is None else self.curriculum.get_term("average_episode_tracker")
        if not isinstance(tracker, AverageEpisodeLengthTracker):
            raise RuntimeError("AverageEpisodeLengthTracker is not registered with the curriculum manager.")
        average = tracker.average_episode_length.detach().to(device=self.device, dtype=torch.float32).clone()
        tracker.average_episode_length = distributed.mean_across_ranks(average)

    def resume_after_iteration(self, completed_iteration: int) -> None:
        self.motion_command().resume_after_iteration(completed_iteration)

    def load_checkpoint_state(self, state: dict[str, Any] | None) -> None:
        super().load_checkpoint_state(state)
        if MOTION_COMMAND_TERM not in ((state or {}).get("command") or {}):
            logger.warning("The checkpoint carries no motion sampler counters; sampling starts from uniform counts")
            return
        self.reset_all()


__all__ = ["TrackerManager", "TrackerTask"]
