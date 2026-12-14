"""Observation terms of the Holosoma trackers.

The reference terms read the motion 0, 0.04, 0.08, 0.12 and 0.16 s ahead: frames 0, 2, 4, 6, 8 of a 50 Hz clip,
clamped to the clip. The actor's reference terms see the reference through the reference pitch bias when that
randomization is active; the critic's never do.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

import torch

from holosoma.managers.command.terms.wbt import MotionCommand, get_motion_command
from holosoma.utils.rotations import quat_inverse, quat_mul, quaternion_to_matrix
from holosoma_tracker.command.loader import TrackerMultiMotionLoader
from holosoma_tracker.terms.randomization import (
    REFERENCE_PITCH_BIAS_TERM,
    ReferencePitchBias,
    bias_joint_pos,
    bias_ref_quat,
)

FUTURE_FRAMES = (0, 2, 4, 6, 8)


def _pitch_bias(env: Any) -> ReferencePitchBias | None:
    manager = getattr(env, "randomization_manager", None)
    term = None if manager is None else manager.get_state(REFERENCE_PITCH_BIAS_TERM)
    return term if isinstance(term, ReferencePitchBias) and term.enabled else None


def future_frame_indices(command: MotionCommand, offsets: Sequence[int] = FUTURE_FRAMES) -> torch.Tensor:
    """``(num_envs, len(offsets))`` motion frames ``offsets`` ahead of each environment's frame, kept in its clip."""
    motion = command.motion
    motion_ids = command.motion_ids.long()
    start = motion.motion_start_idx[motion_ids].long()
    last = torch.maximum(start, motion.motion_end_idx[motion_ids].long() - 1)
    base = torch.minimum(torch.maximum(command.time_steps.long(), start), last)
    requested = base.unsqueeze(1) + torch.tensor(list(offsets), dtype=torch.long, device=base.device).unsqueeze(0)
    return torch.minimum(torch.maximum(requested, start.unsqueeze(1)), last.unsqueeze(1))


def rot6d(quat: torch.Tensor) -> torch.Tensor:
    """First two columns of the rotation matrix of ``xyzw`` quaternions, flattened row-major."""
    return quaternion_to_matrix(quat, w_last=True)[..., :2].reshape(*quat.shape[:-1], 6)


def _future_joint_states(env: Any, offsets: Sequence[int] = FUTURE_FRAMES) -> tuple[torch.Tensor, torch.Tensor]:
    command = get_motion_command(env)
    frames = future_frame_indices(command, offsets)
    num_envs, num_frames = frames.shape
    flat = frames.reshape(-1)
    motion = cast("TrackerMultiMotionLoader", command.motion)
    joint_pos = motion._joint_pos[flat][:, motion._joint_indexes].reshape(num_envs, num_frames, -1)
    joint_vel = motion._joint_vel[flat][:, motion._joint_indexes].reshape(num_envs, num_frames, -1)
    return joint_pos, joint_vel


def motion_joint_pos_future(env: Any) -> torch.Tensor:
    """Reference joint positions at the future frames, frame-major (5 x 29)."""
    joint_pos, _ = _future_joint_states(env)
    bias = _pitch_bias(env)
    if bias is not None:
        joint_pos = bias_joint_pos(joint_pos, bias.bias, bias.ankle_pitch_indices())
    return joint_pos.flatten(start_dim=1)


def motion_joint_vel_future(env: Any) -> torch.Tensor:
    """Reference joint velocities at the future frames, frame-major (5 x 29)."""
    _, joint_vel = _future_joint_states(env)
    return joint_vel.flatten(start_dim=1)


def motion_command_future(env: Any, frame_offsets: Sequence[int] = FUTURE_FRAMES) -> torch.Tensor:
    """Reference joint positions then joint velocities at the future frames ``frame_offsets``, each frame-major (never
    biased)."""
    joint_pos, joint_vel = _future_joint_states(env, frame_offsets)
    return torch.cat((joint_pos.flatten(start_dim=1), joint_vel.flatten(start_dim=1)), dim=-1)


def future_ref_orientation(
    env: Any, offsets: Sequence[int] = FUTURE_FRAMES, bias: ReferencePitchBias | None = None
) -> torch.Tensor:
    """``rot6d`` of the reference anchor at the future frames ``offsets`` relative to the robot anchor now (frames x 6),
    the reference pitched by ``bias`` if given."""
    command = get_motion_command(env)
    frames = future_frame_indices(command, offsets)
    ref_quat = command.motion._body_quat_w[frames, command._motion_ref_body_index]
    if bias is not None:
        ref_quat = bias_ref_quat(ref_quat, bias.bias)
    robot_inverse = quat_inverse(command.robot_ref_quat_w, w_last=True).unsqueeze(1).expand_as(ref_quat)
    return rot6d(quat_mul(robot_inverse, ref_quat, w_last=True)).reshape(env.num_envs, -1)


def motion_future_ref_ori_b(env: Any) -> torch.Tensor:
    """Orientation of the reference anchor at each future frame relative to the robot anchor now, as the first two
    columns of its rotation matrix, with the reference pitch bias (5 x 6)."""
    return future_ref_orientation(env, FUTURE_FRAMES, _pitch_bias(env))


def reserved_zeros(env: Any, dim: int) -> torch.Tensor:
    """A reserved input the full-body tracker does not read: ``dim`` zeros."""
    return torch.zeros(env.num_envs, int(dim), device=env.device)


def constant(env: Any, value: Sequence[float]) -> torch.Tensor:
    """The same ``value`` for every environment."""
    return torch.tensor(list(value), dtype=torch.float32, device=env.device).expand(env.num_envs, -1)


__all__ = [
    "FUTURE_FRAMES",
    "constant",
    "future_frame_indices",
    "future_ref_orientation",
    "motion_command_future",
    "motion_future_ref_ori_b",
    "motion_joint_pos_future",
    "motion_joint_vel_future",
    "reserved_zeros",
    "rot6d",
]
