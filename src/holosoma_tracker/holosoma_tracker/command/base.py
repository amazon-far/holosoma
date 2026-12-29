"""Motion command base of the Holosoma trackers.

``TrackerMotionCommandBase`` is the core ``MotionCommand`` with what both tracker motion commands build on:

- motions load through ``TrackerMotionLoader`` / ``TrackerMultiMotionLoader`` (``_load_motion``), and a clip corpus
  is read at the environment's frame rate (``_scan_corpus``);
- with ``hold_clip_ends``, a clip holds its last frame instead of resampling;
- the motion side of the relative body targets is anchored at the reference body on every frame;
- a running reference root height (``running_ref_root_height``).
"""

from __future__ import annotations

import dataclasses
from typing import Any

import torch

from holosoma.managers.command.terms.wbt import MotionCommand
from holosoma_tracker.command.config import TrackerMotionConfigBase
from holosoma_tracker.command.corpus import MotionCorpus
from holosoma_tracker.command.loader import TrackerMotionLoader, TrackerMultiMotionLoader


class TrackerMotionCommandBase(MotionCommand):
    """The core motion command with the tracker loaders, frame hold, anchor and reference height (module docstring)."""

    motion_cfg: TrackerMotionConfigBase
    motion: TrackerMotionLoader | TrackerMultiMotionLoader
    running_ref_root_height: torch.Tensor
    motion_config_class: type[TrackerMotionConfigBase] = TrackerMotionConfigBase
    """The class of ``params["motion_config"]``: a dict is converted to it, any other value must be one."""

    def __init__(self, cfg: Any, env: Any) -> None:
        raw = cfg.params["motion_config"]
        motion_config = self.motion_config_class(**raw) if isinstance(raw, dict) else raw
        if not isinstance(motion_config, self.motion_config_class):
            name = self.motion_config_class.__name__
            raise TypeError(f"{type(self).__name__} needs a {name}, got {type(motion_config).__name__}")
        super().__init__(dataclasses.replace(cfg, params={**cfg.params, "motion_config": motion_config}), env)

    def setup(self) -> None:
        if self.motion_cfg.enable_default_pose_prepend or self.motion_cfg.enable_default_pose_append:
            raise ValueError("default-pose prepend/append clips have no corpus identity")
        super().setup()
        self._terminated_at_episode_end = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    def on_episode_end(self, env_ids: torch.Tensor) -> None:
        super().on_episode_end(env_ids)
        # The reset that follows writes the episode length to zero before this command resets.
        terminated = self._env.termination_manager.terminated[env_ids]
        self._terminated_at_episode_end[env_ids] = terminated & (self._env.episode_length_buf[env_ids] > 0)

    def _scan_corpus(self, catalog: str = "") -> MotionCorpus:
        """The corpus of ``motion_dir`` (the clips ``catalog`` names, if set), at the environment's frame rate."""
        env_fps = round(1.0 / float(self._env.dt))
        return MotionCorpus.scan(self.motion_cfg.motion_dir, catalog, expected_fps=env_fps, device=self.device)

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
                load_workers=self.motion_cfg.motion_load_workers,
            )
        return TrackerMotionLoader(
            self.motion_cfg.motion_file,
            robot_body_names,
            robot_joint_names,
            device=self.device,
        )

    def on_episode_start(self, env_ids: torch.Tensor | None) -> None:
        env_ids = self._ensure_index_tensor(env_ids)
        super().on_episode_start(env_ids)
        self._terminated_at_episode_end[env_ids] = False

    def _initialize_reset_states(self, env_ids: torch.Tensor) -> None:
        super()._initialize_reset_states(env_ids)
        root_height = self.motion._body_pos_w[self.time_steps[env_ids], self._motion_root_body_index, 2]
        self.running_ref_root_height[env_ids] = root_height

    def _advance_time_steps(self, advance_mask: torch.Tensor) -> None:
        super()._advance_time_steps(self._hold_clip_ends(advance_mask))

    def _hold_clip_ends(self, advance_mask: torch.Tensor) -> torch.Tensor:
        """With ``hold_clip_ends``, a clip's last frame holds: the ``motion_ends_per_clip`` termination ends the
        episode there."""
        if not self.motion_cfg.hold_clip_ends:
            return advance_mask
        return advance_mask & ~self.motion.motion_ends[self.time_steps]

    def _motion_anchor(self, use_root: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The reference body on every frame, the episode's first included."""
        return self.ref_pos_w, self.ref_quat_w

    def step(self) -> None:
        super().step()
        ref_root_z_now = self.motion._body_pos_w[self.time_steps, self._motion_root_body_index, 2]
        self.running_ref_root_height.lerp_(ref_root_z_now, 0.1)

    def init_buffers(self) -> None:
        super().init_buffers()
        self.running_ref_root_height = torch.full((self.num_envs,), 0.78, dtype=torch.float, device=self.device)


__all__ = ["TrackerMotionCommandBase"]
