"""Termination terms of the Holosoma trackers."""

from __future__ import annotations

from typing import Any, cast

import torch

from holosoma.config_types.termination import TerminationTermCfg
from holosoma.managers.command.terms.wbt import MotionCommand
from holosoma.managers.reward.terms.wbt import get_motion_command
from holosoma.managers.termination.terms.wbt import BadTracking
from holosoma.utils.rotations import quat_error_magnitude
from holosoma_tracker.command.base import TrackerMotionCommandBase


def _threshold_failure(error: torch.Tensor, threshold: float | torch.Tensor) -> torch.Tensor:
    """A tracking failure: the error exceeds the threshold, or the error or the threshold is not finite."""
    failure = ~torch.isfinite(error)
    if isinstance(threshold, torch.Tensor):
        failure |= ~torch.isfinite(threshold)
    return failure | (error > threshold)


class BadTrackingLowPose(BadTracking):
    """Tracking failure with height thresholds that relax while the reference anchor is low.

    - anchor: height error above ``bad_ref_pos_threshold`` (``bad_ref_pos_threshold_low`` while the running reference
      anchor height is below ``ref_root_height_threshold``), or squared orientation error above
      ``bad_ref_ori_threshold``;
    - end effectors (``bad_motion_body_pos_body_names``): height error above ``bad_motion_body_pos_threshold``
      (``..._low`` while low);
    - feet (``bad_motion_foot_pos_body_names``): position error above ``bad_motion_foot_pos_threshold``.
    """

    def __init__(self, cfg: TerminationTermCfg, env: Any) -> None:
        super().__init__(cfg, env)
        params = cfg.params
        self.bad_ref_pos_threshold_low = float(params.get("bad_ref_pos_threshold_low", 0.75))
        self.bad_motion_body_pos_threshold_low = float(params.get("bad_motion_body_pos_threshold_low", 0.75))
        self.ref_root_height_threshold = float(params.get("ref_root_height_threshold", 0.5))
        self.bad_motion_foot_pos_body_names = list(params.get("bad_motion_foot_pos_body_names", ()))
        self.bad_motion_foot_pos_threshold = float(params.get("bad_motion_foot_pos_threshold", 0.0))
        if self.bad_motion_foot_pos_body_names and self.bad_motion_foot_pos_threshold <= 0.0:
            raise ValueError("bad_motion_foot_pos_threshold must be positive when foot bodies are configured")
        self.bad_motion_foot_pos_body_indexes = (
            self._get_index_of_a_in_b(self.bad_motion_foot_pos_body_names, self.body_names_to_track, self.env.device)
            if self.bad_motion_foot_pos_body_names
            else None
        )

    def _threshold(self, error: torch.Tensor, default: float, low: float, command: MotionCommand) -> torch.Tensor:
        height = cast("TrackerMotionCommandBase", command).running_ref_root_height
        low_pose = height < self.ref_root_height_threshold
        finite = torch.isfinite(height)
        while low_pose.ndim < error.ndim:
            low_pose = low_pose.unsqueeze(-1)
            finite = finite.unsqueeze(-1)
        threshold = torch.where(low_pose, torch.full_like(error, low), torch.full_like(error, default))
        return torch.where(finite, threshold, torch.full_like(error, float("nan")))

    def bad_ref_pos(self, motion_command: MotionCommand) -> torch.Tensor:
        error = torch.abs(motion_command.ref_pos_w[:, -1] - motion_command.robot_ref_pos_w[:, -1])
        return _threshold_failure(
            error,
            self._threshold(error, self.bad_ref_pos_threshold, self.bad_ref_pos_threshold_low, motion_command),
        )

    def bad_ref_ori(self, motion_command: MotionCommand) -> torch.Tensor:
        error = quat_error_magnitude(motion_command.ref_quat_w, motion_command.robot_ref_quat_w)
        return _threshold_failure(error.square(), self.bad_ref_ori_threshold)

    def bad_motion_body_pos(self, motion_command: MotionCommand) -> torch.Tensor:
        bodies = self.bad_motion_body_pos_body_indexes
        error = torch.abs(
            motion_command.body_pos_relative_w[:, bodies, -1] - motion_command.robot_body_pos_w[:, bodies, -1]
        )
        threshold = self._threshold(
            error, self.bad_motion_body_pos_threshold, self.bad_motion_body_pos_threshold_low, motion_command
        )
        failures = torch.any(_threshold_failure(error, threshold), dim=-1)
        feet = self.bad_motion_foot_pos_body_indexes
        if feet is None:
            return failures
        foot_error = torch.linalg.vector_norm(
            motion_command.body_pos_relative_w[:, feet] - motion_command.robot_body_pos_w[:, feet], dim=-1
        )
        return failures | torch.any(_threshold_failure(foot_error, self.bad_motion_foot_pos_threshold), dim=-1)


def motion_ends_per_clip(env: Any, **_: Any) -> torch.Tensor:
    """Time out at the last frame of each environment's clip, and at the frames the motion marks as the ends of its
    source clips (``motion.motion_ends``). It needs ``hold_clip_ends``, with which the command holds a clip's last frame
    instead of resampling."""
    motion_command = cast("TrackerMotionCommandBase", get_motion_command(env))
    if not motion_command.motion_cfg.hold_clip_ends:
        raise ValueError("motion_ends_per_clip needs the motion config's hold_clip_ends=True")
    return motion_clip_ends(env) | motion_command.motion.motion_ends[motion_command.time_steps]


def motion_clip_ends(env: Any, **_: Any) -> torch.Tensor:
    """Time out at the last frame of each environment's current clip (multi-clip motion sets)."""
    motion_command = get_motion_command(env)
    end_idx = motion_command.motion.motion_end_idx[motion_command.motion_ids]
    return motion_command.time_steps >= end_idx - 1


def bad_global_body_position(env: Any, threshold: float, **_: Any) -> torch.Tensor:
    """Terminate when any tracked body is farther than ``threshold`` (m) from its reference in the world frame, or
    when the tracking error is not finite."""
    motion_command = get_motion_command(env)
    error = torch.linalg.vector_norm(motion_command.body_pos_w - motion_command.robot_body_pos_w, dim=-1)
    return torch.any(_threshold_failure(error, threshold), dim=-1)


__all__ = ["BadTrackingLowPose", "bad_global_body_position", "motion_clip_ends", "motion_ends_per_clip"]
