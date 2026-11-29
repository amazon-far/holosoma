"""Reward terms of Holosoma-Global: world-frame and re-anchored body tracking, end-effector points and the root
position.

Body terms average a squared error over the tracked bodies (``body_names_to_track``), or over the subset given by
``body_names``, and return ``exp(-error / sigma**2)``.
"""

from __future__ import annotations

import functools
from typing import Any

import torch

from holosoma.managers.command.terms.wbt import MotionCommand
from holosoma.utils.rotations import quat_apply, quat_error_magnitude, quat_inverse, quat_mul, yaw_quat
from holosoma_tracker.terms.common import motion_command as _motion_command
from holosoma_tracker.terms.reward import motion_local_body_position_error_exp


@functools.lru_cache(maxsize=64)
def _body_index_tensor(body_names: tuple[str, ...], tracked: tuple[str, ...], device: str) -> torch.Tensor:
    missing = [name for name in body_names if name not in tracked]
    if missing:
        raise ValueError(f"body_names {missing} are not tracked; tracked bodies: {list(tracked)}")
    return torch.tensor([tracked.index(name) for name in body_names], dtype=torch.long, device=device)


def tracked_body_indices(motion_command: MotionCommand, body_names: list[str] | None) -> torch.Tensor | slice:
    """Indices of ``body_names`` within the tracked bodies (all tracked bodies if ``None``)."""
    if body_names is None:
        return slice(None)
    tracked = tuple(motion_command.motion_cfg.body_names_to_track)
    return _body_index_tensor(tuple(body_names), tracked, str(motion_command.device))


# The core body-velocity and relative-orientation tracking terms, averaged over ``body_names`` (default: every tracked
# body) instead of every tracked body.


def motion_relative_body_orientation_error_exp(
    env: Any, sigma: float, body_names: list[str] | None = None
) -> torch.Tensor:
    motion_command = _motion_command(env)
    error = quat_error_magnitude(motion_command.body_quat_relative_w, motion_command.robot_body_quat_w) ** 2
    return torch.exp(-error[:, tracked_body_indices(motion_command, body_names)].mean(-1) / sigma**2)


def motion_global_body_lin_vel(env: Any, sigma: float, body_names: list[str] | None = None) -> torch.Tensor:
    motion_command = _motion_command(env)
    error = torch.sum(torch.square(motion_command.body_lin_vel_w - motion_command.robot_body_lin_vel_w), dim=-1)
    return torch.exp(-error[:, tracked_body_indices(motion_command, body_names)].mean(-1) / sigma**2)


def motion_global_body_ang_vel(env: Any, sigma: float, body_names: list[str] | None = None) -> torch.Tensor:
    motion_command = _motion_command(env)
    error = torch.sum(torch.square(motion_command.body_ang_vel_w - motion_command.robot_body_ang_vel_w), dim=-1)
    return torch.exp(-error[:, tracked_body_indices(motion_command, body_names)].mean(-1) / sigma**2)


def motion_global_body_position_error_exp(env: Any, sigma: float, body_names: list[str] | None = None) -> torch.Tensor:
    """World-frame body position tracking (no re-anchoring: accumulated root drift is penalized)."""
    motion_command = _motion_command(env)
    error = torch.sum(torch.square(motion_command.body_pos_w - motion_command.robot_body_pos_w), dim=-1)
    return torch.exp(-error[:, tracked_body_indices(motion_command, body_names)].mean(-1) / sigma**2)


def motion_global_body_orientation_error_exp(
    env: Any, sigma: float, body_names: list[str] | None = None
) -> torch.Tensor:
    """World-frame body orientation tracking."""
    motion_command = _motion_command(env)
    error = quat_error_magnitude(motion_command.body_quat_w, motion_command.robot_body_quat_w) ** 2
    return torch.exp(-error[:, tracked_body_indices(motion_command, body_names)].mean(-1) / sigma**2)


def _anchored_reference_bodies(motion_command: MotionCommand) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference body poses re-anchored onto the robot's current root.

    The reference is rotated by the yaw difference between the robot and reference anchors and
    translated so that its anchor sits at the robot anchor's horizontal position (keeping the
    reference height). Unlike ``body_pos_relative_w``, which is refreshed in the command step, this
    is evaluated at reward time against the current robot root.
    """
    ref_root_pos = motion_command.ref_pos_w
    num_bodies = motion_command.body_pos_w.shape[1]
    robot_root_quat = motion_command.robot_ref_quat_w[:, None, :].expand(-1, num_bodies, -1)
    ref_root_quat = motion_command.ref_quat_w[:, None, :].expand(-1, num_bodies, -1)
    delta_quat = yaw_quat(quat_mul(robot_root_quat, quat_inverse(ref_root_quat, w_last=True), w_last=True), w_last=True)
    anchor = torch.cat((motion_command.robot_ref_pos_w[:, :2], ref_root_pos[:, 2:3]), dim=-1)
    body_pos = anchor[:, None, :] + quat_apply(
        delta_quat, motion_command.body_pos_w - ref_root_pos[:, None, :], w_last=True
    )
    body_quat = quat_mul(delta_quat, motion_command.body_quat_w.contiguous(), w_last=True)
    return body_pos, body_quat


def motion_anchored_body_position_error_exp(
    env: Any, sigma: float, body_names: list[str] | None = None
) -> torch.Tensor:
    """Body position tracking against the reference re-anchored onto the current robot root."""
    motion_command = _motion_command(env)
    body_pos, _ = _anchored_reference_bodies(motion_command)
    error = torch.sum(torch.square(body_pos - motion_command.robot_body_pos_w), dim=-1)
    return torch.exp(-error[:, tracked_body_indices(motion_command, body_names)].mean(-1) / sigma**2)


def motion_anchored_body_orientation_error_exp(
    env: Any, sigma: float, body_names: list[str] | None = None
) -> torch.Tensor:
    """Body orientation tracking against the reference re-anchored onto the current robot root."""
    motion_command = _motion_command(env)
    _, body_quat = _anchored_reference_bodies(motion_command)
    error = quat_error_magnitude(body_quat, motion_command.robot_body_quat_w) ** 2
    return torch.exp(-error[:, tracked_body_indices(motion_command, body_names)].mean(-1) / sigma**2)


def motion_local_body_point_error_exp(
    env: Any,
    sigma: float,
    body_names: list[str],
    body_offsets: list[list[float]] | None = None,
) -> torch.Tensor:
    """Track points rigidly attached to bodies, each expressed in its own (full) anchor frame.

    Holosoma-Local's ``motion_local_body_position_error_exp``, for tracked bodies only: ``body_offsets`` gives one
    body-frame XYZ offset per body (e.g. a head point above the torso), and the term measures pose shape independently
    of global drift.
    """
    tracked_body_indices(_motion_command(env), body_names)  # every body must be tracked
    return motion_local_body_position_error_exp(env, sigma, body_names, body_offsets)


def motion_global_ref_position_error_l1_exp(env: Any, sigma: float) -> torch.Tensor:
    """World-frame anchor position tracking with a linear kernel ``exp(-||error|| / sigma)``.

    Unlike the squared kernel this keeps a useful gradient far from the reference
    (sigma 0.5: 0.61 at 0.25 m, 0.37 at 0.5 m, 0.14 at 1 m).
    """
    motion_command = _motion_command(env)
    error = torch.norm(motion_command.ref_pos_w - motion_command.robot_ref_pos_w, dim=-1)
    return torch.exp(-error / sigma)


__all__ = [
    "motion_anchored_body_orientation_error_exp",
    "motion_anchored_body_position_error_exp",
    "motion_global_body_ang_vel",
    "motion_global_body_lin_vel",
    "motion_global_body_orientation_error_exp",
    "motion_global_body_position_error_exp",
    "motion_global_ref_position_error_l1_exp",
    "motion_local_body_point_error_exp",
    "motion_relative_body_orientation_error_exp",
    "tracked_body_indices",
]
