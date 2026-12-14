"""Load-time motion augmentations and the tracker's velocity convention.

Augmentations edit positions and orientations of a freshly loaded batch of clips; velocities are then derived from
the edited poses, per clip:

- joint velocities: forward differences, the last frame repeating the second-to-last difference;
- body linear velocities: central differences (one-sided at the ends), then a Gaussian filter in time;
- body angular velocities: the rotation between consecutive frames as stored (zero on the last frame), then the same
  Gaussian filter.

The filter has sigma 2 frames and radius 8 with edge values repeated (``scipy.ndimage.gaussian_filter1d`` defaults).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any, Protocol, TypeVar

import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger

from holosoma.config_values.robot import g1_29dof
from holosoma.utils.name_tags import expand_name_spec
from holosoma.utils.rotations import quat_apply, quat_conjugate, quat_mul

LOWER_BODY_JOINT_NAMES = frozenset(
    expand_name_spec(["#lower_body"], g1_29dof.joint_tags, g1_29dof.dof_names, kind="joint")
)

FREEZE_FIELDS = ("_joint_pos", "_body_pos_w", "_body_quat_w")
"""The pose arrays a freeze-frame holds; velocities are then recomputed from them."""

_LOWER_BODY_PREFIXES = (
    "left_hip_",
    "left_knee_",
    "left_ankle_",
    "left_foot_",
    "right_hip_",
    "right_knee_",
    "right_ankle_",
    "right_foot_",
)


class ClipFrames(Protocol):
    """The frame arrays of a loaded batch of clips (``MultiMotionLoader`` storage, in its raw motion order)."""

    _joint_pos: torch.Tensor
    _joint_vel: torch.Tensor
    _body_pos_w: torch.Tensor
    _body_quat_w: torch.Tensor
    _body_lin_vel_w: torch.Tensor
    _body_ang_vel_w: torch.Tensor
    _joint_indexes: torch.Tensor
    _body_indexes: torch.Tensor
    motion_ends: torch.Tensor
    fps: float

    @property
    def motion_start_idx(self) -> torch.Tensor: ...

    @property
    def motion_end_idx(self) -> torch.Tensor: ...


def is_lower_body(body_name: str) -> bool:
    return "pelvis" in body_name or body_name.startswith(_LOWER_BODY_PREFIXES)


def gaussian_filter_time(values: torch.Tensor) -> torch.Tensor:
    """Gaussian filter along axis 0 (sigma 2, radius 8, nearest-edge padding)."""
    if values.shape[0] == 0:
        return values.clone()
    sigma = 2.0
    radius = 8
    offsets = torch.arange(-radius, radius + 1, dtype=values.dtype, device=values.device)
    kernel = torch.exp(-0.5 * (offsets / sigma).square())
    kernel /= kernel.sum()
    flattened = values.reshape(values.shape[0], -1).transpose(0, 1).unsqueeze(0)
    channels = flattened.shape[1]
    weights = kernel.reshape(1, 1, -1).expand(channels, 1, -1)
    filtered = F.conv1d(F.pad(flattened, (radius, radius), mode="replicate"), weights, groups=channels)
    return filtered.squeeze(0).transpose(0, 1).reshape_as(values)


def joint_velocity(joint_pos: torch.Tensor, fps: float) -> torch.Tensor:
    if joint_pos.shape[0] < 2:
        return torch.zeros_like(joint_pos)
    differences = (joint_pos[1:] - joint_pos[:-1]) * fps
    terminal = differences[-2:-1] if differences.shape[0] > 1 else differences[-1:]
    return torch.cat((differences, terminal), dim=0)


def central_difference(values: torch.Tensor, fps: float) -> torch.Tensor:
    """Central differences along axis 0, one-sided at the ends (zero for a single frame)."""
    velocity = torch.zeros_like(values)
    if values.shape[0] < 2:
        return velocity
    velocity[0] = (values[1] - values[0]) * fps
    velocity[-1] = (values[-1] - values[-2]) * fps
    if values.shape[0] > 2:
        velocity[1:-1] = (values[2:] - values[:-2]) * (fps / 2.0)
    return velocity


def linear_velocity(positions: torch.Tensor, fps: float) -> torch.Tensor:
    return gaussian_filter_time(central_difference(positions, fps))


def angular_velocity(quaternions: torch.Tensor, fps: float) -> torch.Tensor:
    """From xyzw quaternions as stored, without making consecutive frames sign-continuous."""
    velocity = torch.zeros((*quaternions.shape[:-1], 3), dtype=quaternions.dtype, device=quaternions.device)
    if quaternions.shape[0] >= 2:
        relative = quat_mul(quaternions[1:], quat_conjugate(quaternions[:-1], w_last=True), w_last=True)
        relative = relative / relative.norm(dim=-1, keepdim=True).clamp_min(torch.finfo(relative.dtype).eps)
        angle = (2.0 * relative[..., 3].square() - 1.0).clamp(-1.0, 1.0).acos()
        axis = relative[..., :3] / relative[..., :3].norm(dim=-1, keepdim=True).clamp_min(1.0e-9)
        velocity[:-1] = axis * angle.unsqueeze(-1) * fps
    return gaussian_filter_time(velocity)


def recompute_velocities(motion: ClipFrames, slots: Iterable[int] | None = None) -> None:
    """Replace joint and body velocities with the tracker's convention, from the current poses.

    Without ``slots``, every source clip: clips end at the ``motion_ends`` markers, so a file holding several clips is
    differentiated per clip. With ``slots``, the frames of those loaded clips, each differentiated as one clip, in
    place.
    """
    fps = float(motion.fps)
    if slots is not None:
        for slot in slots:
            start, end = int(motion.motion_start_idx[slot]), int(motion.motion_end_idx[slot])
            motion._joint_vel[start:end] = joint_velocity(motion._joint_pos[start:end], fps)
            motion._body_lin_vel_w[start:end] = linear_velocity(motion._body_pos_w[start:end], fps)
            motion._body_ang_vel_w[start:end] = angular_velocity(motion._body_quat_w[start:end], fps)
        return
    clip_ends = (motion.motion_ends.nonzero(as_tuple=False).flatten() + 1).tolist()
    if not clip_ends or clip_ends[-1] != int(motion._joint_pos.shape[0]):
        raise ValueError("velocity recomputation needs an end marker on the last frame of every clip")
    joint_vel = torch.zeros_like(motion._joint_vel)
    body_lin_vel = torch.zeros_like(motion._body_lin_vel_w)
    body_ang_vel = torch.zeros_like(motion._body_ang_vel_w)
    for start, end in zip([0, *clip_ends[:-1]], clip_ends, strict=False):
        joint_vel[start:end] = joint_velocity(motion._joint_pos[start:end], fps)
        body_lin_vel[start:end] = linear_velocity(motion._body_pos_w[start:end], fps)
        body_ang_vel[start:end] = angular_velocity(motion._body_quat_w[start:end], fps)
    motion._joint_vel = joint_vel
    motion._body_lin_vel_w = body_lin_vel
    motion._body_ang_vel_w = body_ang_vel


def freeze_frames(motion: ClipFrames, probability: float, *, loader_workers: int = 1) -> list[int | None]:
    """Freeze each clip with ``probability`` from a uniformly drawn frame to its end; returns the frozen frames.

    The draws come from NumPy's global stream. With ``loader_workers`` > 1 they are those of that many forked loader
    workers (``freeze_frame_draws``).
    """
    starts = motion.motion_start_idx.tolist()
    ends = motion.motion_end_idx.tolist()
    lengths = [end - start for start, end in zip(starts, ends, strict=False)]
    frozen = freeze_frame_draws(lengths, probability, loader_workers=loader_workers)
    for start, end, local in zip(starts, ends, frozen, strict=False):
        if local is not None:
            freeze_range(motion, start + local, end)
    return frozen


def freeze_range(motion: Any, start: int, end: int) -> None:
    """Hold the poses (``FREEZE_FIELDS``) of frames ``start + 1 .. end - 1`` at frame ``start``."""
    for name in FREEZE_FIELDS:
        values = getattr(motion, name)
        values[start:end] = values[start].unsqueeze(0)


def freeze_frame_draws(lengths: list[int], probability: float, *, loader_workers: int = 1) -> list[int | None]:
    """Per clip: the frame its freeze starts at, or None (a Bernoulli draw, then a uniform frame when it hits).

    With ``loader_workers`` workers (and more than 8 of them and more than 128 clips) the clips are split into that many
    consecutive chunks; the first continues the global stream and every other chunk starts again from the stream's
    state at the call, as forked workers do, which inherit the parent's NumPy state.
    """
    if probability <= 0.0 or not lengths:
        return [None] * len(lengths)
    jobs = min(int(loader_workers), len(lengths))
    if jobs <= 8 or len(lengths) <= 128:
        jobs = 1
    chunk_size = -(-len(lengths) // jobs)
    inherited_state = np.random.get_state()
    frozen: list[int | None] = [None] * len(lengths)
    for chunk_start in range(0, len(lengths), chunk_size):
        if chunk_start == 0:
            stream: Any = np.random
        else:
            stream = np.random.RandomState()
            stream.set_state(inherited_state)
        for index in range(chunk_start, min(chunk_start + chunk_size, len(lengths))):
            if stream.random() < probability:
                frozen[index] = int(stream.randint(0, lengths[index]))
    return frozen


_Candidate = TypeVar("_Candidate")


def plan_upper_body_replacements(
    eligible: Sequence[bool],
    probability: float,
    candidates: Sequence[_Candidate],
    candidate_is_recipient: Sequence[bool],
    *,
    recipient_offset: int = 0,
) -> tuple[list[int], list[_Candidate], list[int]]:
    """``(recipients, donors, offset seeds)`` of an upper-body replacement plan, from NumPy's global stream.

    Each ``eligible`` clip is a recipient with ``probability``. Donors are drawn, one per recipient, from the
    ``candidates`` that are not recipient clips; if there are none, from every candidate except the recipients
    (recipient ``i`` is candidate ``recipient_offset + i``). Each recipient then draws an offset seed.
    """
    recipients = [index for index, ok in enumerate(eligible) if ok and np.random.random() < probability]
    if not recipients:
        return [], [], []
    pool = [candidate for candidate, recipient in zip(candidates, candidate_is_recipient, strict=True) if not recipient]
    if not pool:
        chosen = {recipient_offset + index for index in recipients}
        pool = [candidate for index, candidate in enumerate(candidates) if index not in chosen]
        logger.warning(f"The motion pool has no non-recipient donors; using {len(pool)} unselected clips")
    if not pool:
        raise RuntimeError("upper-body replacement selected every clip of the pool")
    donors: list[_Candidate] = []
    seeds: list[int] = []
    for _ in recipients:
        donors.append(pool[int(np.random.randint(0, len(pool)))])
        seeds.append(int(np.random.randint(0, np.iinfo(np.int64).max)))
    return recipients, donors, seeds


def matching_frame_indices(donor_frames: int, recipient_frames: int, *, offset_seed: int) -> torch.Tensor:
    """Donor frames for each recipient frame: a window at a seeded offset, or a ping-pong over a shorter donor."""
    if donor_frames <= 0 or recipient_frames <= 0:
        raise ValueError("motion clips must contain at least one frame")
    if donor_frames >= recipient_frames:
        start = offset_seed % (donor_frames - recipient_frames + 1)
        return torch.arange(start, start + recipient_frames, dtype=torch.long)
    if donor_frames == 1:
        return torch.zeros(recipient_frames, dtype=torch.long)
    period = 2 * (donor_frames - 1)
    phase = torch.arange(recipient_frames, dtype=torch.long).remainder(period)
    return torch.minimum(phase, period - phase)


class UpperBodyReplacer:
    """Attach a donor clip's upper body (joints and bodies above the pelvis) to a recipient clip's pelvis trajectory."""

    def __init__(self, motion: ClipFrames, robot_joint_names: list[str], robot_body_names: list[str]) -> None:
        if len(robot_joint_names) != 29 or sum(name in LOWER_BODY_JOINT_NAMES for name in robot_joint_names) != 12:
            raise ValueError("upper-body replacement needs the 29-DoF G1 joint set")
        joint_device = motion._joint_pos.device
        body_device = motion._body_pos_w.device
        upper_joints = torch.tensor(
            [index for index, name in enumerate(robot_joint_names) if name not in LOWER_BODY_JOINT_NAMES],
            dtype=torch.long,
            device=joint_device,
        )
        upper_bodies = torch.tensor(
            [index for index, name in enumerate(robot_body_names) if not is_lower_body(name)],
            dtype=torch.long,
            device=body_device,
        )
        self.upper_joint_indices = motion._joint_indexes.to(joint_device).index_select(0, upper_joints)
        self.upper_body_indices = motion._body_indexes.to(body_device).index_select(0, upper_bodies)
        self.pelvis_index = int(motion._body_indexes[robot_body_names.index("pelvis")])

    def replace(
        self, recipient: ClipFrames, recipient_id: int, donor: ClipFrames, donor_id: int, offset_seed: int
    ) -> None:
        r_start, r_end = int(recipient.motion_start_idx[recipient_id]), int(recipient.motion_end_idx[recipient_id])
        d_start, d_end = int(donor.motion_start_idx[donor_id]), int(donor.motion_end_idx[donor_id])
        frames = matching_frame_indices(d_end - d_start, r_end - r_start, offset_seed=offset_seed)
        frames = frames.to(donor._joint_pos.device) + d_start

        joints = self.upper_joint_indices
        recipient._joint_pos[r_start:r_end, joints] = donor._joint_pos.index_select(0, frames)[:, joints]

        bodies = self.upper_body_indices
        donor_pos = donor._body_pos_w.index_select(0, frames)
        donor_quat = donor._body_quat_w.index_select(0, frames)
        donor_pelvis_pos = donor_pos[:, self.pelvis_index]
        donor_pelvis_quat = donor_quat[:, self.pelvis_index]
        recipient_pelvis_pos = recipient._body_pos_w[r_start:r_end, self.pelvis_index]
        recipient_pelvis_quat = recipient._body_quat_w[r_start:r_end, self.pelvis_index]

        count = int(bodies.numel())
        donor_pelvis_quat = donor_pelvis_quat[:, None, :].expand(-1, count, -1)
        recipient_pelvis_quat = recipient_pelvis_quat[:, None, :].expand(-1, count, -1)
        donor_inverse = quat_conjugate(donor_pelvis_quat, w_last=True)
        local_pos = quat_apply(
            donor_inverse, donor_pos.index_select(1, bodies) - donor_pelvis_pos[:, None, :], w_last=True
        )
        local_quat = quat_mul(donor_inverse, donor_quat.index_select(1, bodies), w_last=True)
        recipient._body_pos_w[r_start:r_end, bodies] = recipient_pelvis_pos[:, None, :] + quat_apply(
            recipient_pelvis_quat, local_pos, w_last=True
        )
        recipient._body_quat_w[r_start:r_end, bodies] = quat_mul(recipient_pelvis_quat, local_quat, w_last=True)


__all__ = [
    "FREEZE_FIELDS",
    "LOWER_BODY_JOINT_NAMES",
    "ClipFrames",
    "UpperBodyReplacer",
    "angular_velocity",
    "central_difference",
    "freeze_frames",
    "freeze_range",
    "gaussian_filter_time",
    "is_lower_body",
    "joint_velocity",
    "linear_velocity",
    "matching_frame_indices",
    "plan_upper_body_replacements",
    "recompute_velocities",
]
