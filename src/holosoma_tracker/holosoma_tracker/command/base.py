"""Motion command base of the Holosoma trackers.

``TrackerMotionCommandBase`` is the core ``MotionCommand`` with what both tracker motion commands build on:

- motions load through ``TrackerMotionLoader`` / ``TrackerMultiMotionLoader`` (``_load_motion``);
- with the ``motion_ends_per_clip`` termination configured, a clip holds its last frame instead of resampling;
- the motion side of the relative body targets is anchored at the reference body on every frame;
- a running reference root height (``running_ref_root_height``).
"""

from __future__ import annotations

import functools
from typing import Any

import torch

from holosoma.hooks import Phase
from holosoma.managers.command.terms.wbt import MotionCommand
from holosoma_tracker.command.config import TrackerMotionConfigBase
from holosoma_tracker.command.loader import TrackerMotionLoader, TrackerMultiMotionLoader

_PER_CLIP_ENDS_MODULE = "holosoma_tracker.terms.termination"


class TrackerMotionCommandBase(MotionCommand):
    """The core motion command with the tracker loaders, frame hold, anchor and reference height (module docstring)."""

    motion_cfg: TrackerMotionConfigBase
    motion: TrackerMotionLoader | TrackerMultiMotionLoader
    running_ref_root_height: torch.Tensor
    motion_root_anchor_on_episode_start = False

    def __init__(self, cfg: Any, env: Any) -> None:
        raw = cfg.params["motion_config"]
        if isinstance(raw, dict):
            raise TypeError(f"{type(self).__name__} needs a TrackerMotionConfigBase, got a dict")
        super().__init__(cfg, env)

    def setup(self) -> None:
        if self.motion_cfg.enable_default_pose_prepend or self.motion_cfg.enable_default_pose_append:
            raise ValueError("default-pose prepend/append clips have no corpus identity")
        super().setup()
        # The termination manager clears the flags of the environments it resets before this command resets them.
        self._ended_episode = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._terminated_at_episode_end = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        hooks = getattr(self._env, "hooks", None)
        if hooks is not None:
            hooks.add(Phase.EPISODE_END, self._record_episode_ends, name="tracker_motion_command.episode_end")

    def _record_episode_ends(self, env_ids: torch.Tensor) -> None:
        """Keep the termination flags of the environments whose episode ends, for the command reset that follows."""
        self._ended_episode[env_ids] = True
        self._terminated_at_episode_end[env_ids] = self._env.termination_manager.terminated[env_ids]

    def _terminated_at_reset(self, env_ids: torch.Tensor) -> torch.Tensor:
        """Whether each environment's last episode ended in a termination (``termination_manager.terminated`` as of
        the end of the episode, for the environments whose episode just ended)."""
        terminated = self._env.termination_manager.terminated[env_ids]
        ended = getattr(self, "_ended_episode", None)
        if ended is None:
            return terminated
        return torch.where(ended[env_ids], self._terminated_at_episode_end[env_ids], terminated)

    def _load_motion(
        self, robot_body_names: list[str], robot_joint_names: list[str]
    ) -> TrackerMotionLoader | TrackerMultiMotionLoader:
        """Load the configured motion file or directory. Subclasses that choose their own clips override this."""
        if not (self.motion_cfg.motion_file or self.motion_cfg.motion_dir):
            raise ValueError("Either motion_file or motion_dir must be set in MotionConfig")
        if self.motion_cfg.motion_dir:
            return TrackerMultiMotionLoader(
                self.motion_cfg.motion_dir,
                robot_body_names,
                robot_joint_names,
                device=self.device,
                recompute_velocities_from_positions=self.motion_cfg.recompute_velocities_from_positions,
                load_workers=self.motion_cfg.motion_load_workers,
            )
        return TrackerMotionLoader(
            self.motion_cfg.motion_file,
            robot_body_names,
            robot_joint_names,
            device=self.device,
            recompute_velocities_from_positions=self.motion_cfg.recompute_velocities_from_positions,
        )

    def reset(self, env_ids: torch.Tensor | None) -> None:
        env_ids = self._ensure_index_tensor(env_ids)
        super().reset(env_ids)
        ended = getattr(self, "_ended_episode", None)
        if ended is not None:
            ended[env_ids] = False

    def _initialize_reset_states(self, env_ids: torch.Tensor) -> None:
        super()._initialize_reset_states(env_ids)
        # The running reference root height restarts at the reset frame's root height.
        if hasattr(self, "running_ref_root_height"):
            root_height = self.motion._body_pos_w[self.time_steps[env_ids], self._motion_root_body_index, 2]
            self.running_ref_root_height[env_ids] = root_height

    @functools.cached_property
    def _motion_end_terminates(self) -> bool:
        """Whether the ``motion_ends_per_clip`` termination ends episodes on a clip's last frame (else clips
        resample)."""
        termination_manager = getattr(self._env, "termination_manager", None)
        terms = getattr(getattr(termination_manager, "cfg", None), "terms", {})
        for term_cfg in terms.values():
            func = getattr(term_cfg, "func", None)
            if func == f"{_PER_CLIP_ENDS_MODULE}:motion_ends_per_clip" or (
                getattr(func, "__module__", None) == _PER_CLIP_ENDS_MODULE
                and getattr(func, "__name__", None) == "motion_ends_per_clip"
            ):
                return True
        return False

    def _advance_time_steps(self, advance_mask: torch.Tensor) -> None:
        super()._advance_time_steps(self._hold_clip_ends(advance_mask))

    def _hold_clip_ends(self, advance_mask: torch.Tensor) -> torch.Tensor:
        """With the ``motion_ends_per_clip`` termination, a clip's last frame holds: the episode ends there."""
        if not self._motion_end_terminates:
            return advance_mask
        return advance_mask & ~self.motion.motion_ends[self.time_steps]

    def _post_step(self) -> None:
        ref_root_z_now = self.motion._body_pos_w[self.time_steps, self._motion_root_body_index, 2]
        self.running_ref_root_height.lerp_(ref_root_z_now, 0.1)

    def init_buffers(self) -> None:
        super().init_buffers()
        self.running_ref_root_height = torch.full((self.num_envs,), 0.78, dtype=torch.float, device=self.device)


__all__ = ["TrackerMotionCommandBase"]
