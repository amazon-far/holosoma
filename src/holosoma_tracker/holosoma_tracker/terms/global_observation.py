"""Observation terms of Holosoma-Global.

The actor receives the reference motion over a short future window (frame offsets relative to the
current reference frame, clamped to the current clip):

- ``future_joint_targets``: reference joint positions and velocities;
- ``future_root_position_delta``: reference root position minus the robot root position, in
  the robot root frame. This is the "global" signal: it tells the policy where its root should be;
- ``future_root_orientation``: reference root orientation relative to the robot root (6D);
- ``SparseKeypointTargets``: per-episode sparse key-point targets, for tracking from a few key points
  (e.g. VR head and hands) instead of the full reference, and ``sparse_keypoint_masks``: their visibility;
- ``tracking_mode_select``: which target encoders are active this episode.
"""

from __future__ import annotations

import re
from typing import Any, cast

import torch

from holosoma.config_types.observation import ObsTermCfg
from holosoma.managers.command.terms.wbt import MotionCommand
from holosoma.managers.observation.base import ObservationTermBase
from holosoma.utils.rotations import quat_apply, quat_inverse, quat_mul, quaternion_to_matrix
from holosoma_tracker.command.loader import TrackerMultiMotionLoader
from holosoma_tracker.terms.common import motion_command as _motion_command
from holosoma_tracker.terms.observation import FUTURE_FRAMES, future_frame_indices

DEFAULT_FRAME_OFFSETS = FUTURE_FRAMES
"""0.2 s at 50 Hz, sampled at 25 Hz."""

DEFAULT_KEYPOINT_BODIES = {
    "pelvis": "pelvis",
    "torso": "torso_link",
    "right_ankle_roll_link": "right_ankle_roll_link",
    "left_ankle_roll_link": "left_ankle_roll_link",
    "left_hand": "left_wrist_yaw_link",
    "right_hand": "right_wrist_yaw_link",
}
"""Key-point name -> tracked body. Order defines the key-point layout of ``SparseKeypointTargets``."""

DEFAULT_TRACKING_MODES = {
    "dense": ("pelvis",),
    "five_point": ("torso", "left_hand", "right_hand", "left_ankle_roll_link", "right_ankle_roll_link"),
    "three_point": ("torso", "left_hand", "right_hand"),
    "two_point": ("left_hand", "right_hand"),
}
"""Tracking mode -> visible key points. The first mode is the dense mode."""


def _rot6d(quat: torch.Tensor) -> torch.Tensor:
    """First two columns of the rotation matrix of ``xyzw`` quaternions, flattened row-major."""
    return quaternion_to_matrix(quat, w_last=True)[..., :2].reshape(*quat.shape[:-1], 6)


def _reference_root_body(motion_command: MotionCommand) -> torch.Tensor:
    return motion_command.motion._body_indexes[motion_command.ref_body_index]


def future_joint_targets(env: Any, frame_offsets: tuple[int, ...] = DEFAULT_FRAME_OFFSETS) -> torch.Tensor:
    """``[joint_pos (frames x dofs) | joint_vel (frames x dofs)]``, frame-major."""
    motion_command = _motion_command(env)
    motion = cast("TrackerMultiMotionLoader", motion_command.motion)
    frames = future_frame_indices(motion_command, tuple(frame_offsets)).reshape(-1)
    joint_pos = motion.get_joint_pos(frames).reshape(env.num_envs, -1)
    joint_vel = motion.get_joint_vel(frames).reshape(env.num_envs, -1)
    return torch.cat((joint_pos, joint_vel), dim=-1)


def future_root_position_delta(env: Any, frame_offsets: tuple[int, ...] = DEFAULT_FRAME_OFFSETS) -> torch.Tensor:
    """Reference root position minus robot root position, in the robot root frame (frames x 3)."""
    motion_command = _motion_command(env)
    frames = future_frame_indices(motion_command, tuple(frame_offsets))
    env_origins = env.simulator.scene.env_origins
    ref_pos = motion_command.motion._body_pos_w[frames, _reference_root_body(motion_command)] + env_origins[:, None]
    delta = ref_pos - motion_command.robot_ref_pos_w.unsqueeze(1)
    robot_quat_inv = (
        quat_inverse(motion_command.robot_ref_quat_w, w_last=True).unsqueeze(1).expand(-1, frames.shape[1], -1)
    )
    return quat_apply(robot_quat_inv, delta, w_last=True).reshape(env.num_envs, -1)


def future_root_orientation(env: Any, frame_offsets: tuple[int, ...] = DEFAULT_FRAME_OFFSETS) -> torch.Tensor:
    """Reference root orientation relative to the robot root, 6D rotation (frames x 6)."""
    motion_command = _motion_command(env)
    frames = future_frame_indices(motion_command, tuple(frame_offsets))
    ref_quat = motion_command.motion._body_quat_w[frames, _reference_root_body(motion_command)]
    robot_quat_inv = quat_inverse(motion_command.robot_ref_quat_w, w_last=True).unsqueeze(1).expand_as(ref_quat)
    return _rot6d(quat_mul(robot_quat_inv, ref_quat, w_last=True)).reshape(env.num_envs, -1)


class SparseKeypointTargets(ObservationTermBase):
    """Sparse key-point targets for one randomly drawn tracking mode per episode.

    Each episode draws a tracking mode (uniformly, or by ``mode_weights``); the mode decides which
    key points are visible. For every key point and future frame the term emits the pose of the
    key point's *target* relative to the robot's current key point - position (3) and 6D rotation
    (6) - zeroed for invisible key points (frames x key points x 9); ``sparse_keypoint_masks`` emits
    the visibility.

    The target pose of a key point is the reference body pose composed with the current offset
    between the key point and its tracked body on the robot (identity for the default key points).
    """

    def __init__(self, cfg: ObsTermCfg, env: Any) -> None:
        super().__init__(cfg, env)
        params = cfg.params
        self.frame_offsets = tuple(params.get("frame_offsets", DEFAULT_FRAME_OFFSETS))
        keypoints = DEFAULT_KEYPOINT_BODIES
        modes: dict[str, tuple[str, ...]] = {
            name: tuple(points) for name, points in params.get("tracking_modes", DEFAULT_TRACKING_MODES).items()
        }
        weights = params.get("mode_weights") or {}
        unknown = set(weights) - set(modes)
        if unknown:
            raise ValueError(f"mode_weights for unknown tracking modes: {sorted(unknown)}")

        self.keypoint_names = list(keypoints)
        self.mode_names = list(modes)
        device = env.device
        templates = torch.zeros(len(modes), len(keypoints), dtype=torch.bool)
        for mode_index, patterns in enumerate(modes.values()):
            for keypoint_index, name in enumerate(self.keypoint_names):
                templates[mode_index, keypoint_index] = any(re.fullmatch(pattern, name) for pattern in patterns)
            if not templates[mode_index].any():
                raise ValueError(f"tracking mode {self.mode_names[mode_index]!r} selects no key points")
        self._mode_templates = templates.to(device)
        self._mode_weights = torch.tensor([float(weights.get(name, 1.0)) for name in modes], device=device)
        if bool(torch.any(self._mode_weights < 0.0)) or float(self._mode_weights.sum()) <= 0.0:
            raise ValueError("mode_weights must be non-negative with a positive sum")
        self._keypoint_bodies = list(keypoints.values())
        self.mode_indices = torch.zeros(env.num_envs, dtype=torch.long, device=device)
        self._needs_mode = torch.ones(env.num_envs, dtype=torch.bool, device=device)
        self._body_ids: torch.Tensor | None = None

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            self._needs_mode[:] = True
        else:
            self._needs_mode[env_ids] = True

    def _draw_modes(self) -> None:
        env_ids = torch.nonzero(self._needs_mode).flatten()
        if env_ids.numel() > 0:
            self.mode_indices[env_ids] = torch.multinomial(self._mode_weights, env_ids.numel(), replacement=True)
            self._needs_mode[env_ids] = False

    def visibility(self) -> torch.Tensor:
        """``(num_envs, key points)`` visibility of the current tracking modes."""
        self._draw_modes()
        return self._mode_templates[self.mode_indices]

    def read(self, env: Any, env_ids: torch.Tensor | None = None, **kwargs: Any) -> torch.Tensor:
        motion_command = _motion_command(env)
        if self._body_ids is None:
            tracked = list(motion_command.motion_cfg.body_names_to_track)
            self._body_ids = torch.tensor([tracked.index(name) for name in self._keypoint_bodies], device=env.device)
        rows = slice(None) if env_ids is None else env_ids
        visible = self.visibility()[rows]
        num_frames = len(self.frame_offsets)

        frames = future_frame_indices(motion_command, self.frame_offsets)[rows]
        motion = motion_command.motion
        motion_bodies = motion._body_indexes[motion_command.tracked_body_indexes[self._body_ids]]
        env_origins = env.simulator.scene.env_origins[rows][:, None, None, :]
        ref_pos = motion._body_pos_w[frames[:, :, None], motion_bodies] + env_origins
        ref_quat = motion._body_quat_w[frames[:, :, None], motion_bodies]
        robot_pos = motion_command.robot_body_pos_w[rows][:, self._body_ids].unsqueeze(1).expand_as(ref_pos)
        robot_quat = motion_command.robot_body_quat_w[rows][:, self._body_ids].unsqueeze(1).expand_as(ref_quat)
        robot_quat_inv = quat_inverse(robot_quat, w_last=True)
        delta_pos = quat_apply(robot_quat_inv, ref_pos - robot_pos, w_last=True)
        delta_rot = _rot6d(quat_mul(robot_quat_inv, ref_quat, w_last=True))

        mask = visible.to(delta_pos.dtype).unsqueeze(1).expand(-1, num_frames, -1)
        poses = torch.cat((delta_pos, delta_rot), dim=-1) * mask.unsqueeze(-1)
        return poses.flatten(1)


def _sparse_term(env: Any, group: str, term: str) -> SparseKeypointTargets:
    return cast("SparseKeypointTargets", env.observation_manager.get_term(group, term))


def sparse_keypoint_masks(env: Any, group: str, term: str) -> torch.Tensor:
    """``frames x key points`` visibility of the key-point targets of the ``SparseKeypointTargets`` term ``term`` of
    ``group``."""
    sparse_term = _sparse_term(env, group, term)
    visible = sparse_term.visibility().to(torch.float32)
    return visible.unsqueeze(1).expand(-1, len(sparse_term.frame_offsets), -1).reshape(env.num_envs, -1)


def tracking_mode_select(env: Any, group: str, term: str) -> torch.Tensor:
    """``[dense, sparse]`` encoder bits: dense is always on, sparse is on outside the dense mode.

    Reads the tracking mode drawn by the ``SparseKeypointTargets`` term ``term`` of ``group``.
    """
    sparse_term = _sparse_term(env, group, term)
    sparse_term.visibility()
    sparse = (sparse_term.mode_indices != 0).to(torch.float32).unsqueeze(-1)
    return torch.cat((torch.ones_like(sparse), sparse), dim=-1)


__all__ = [
    "DEFAULT_FRAME_OFFSETS",
    "DEFAULT_KEYPOINT_BODIES",
    "DEFAULT_TRACKING_MODES",
    "SparseKeypointTargets",
    "future_joint_targets",
    "future_root_orientation",
    "future_root_position_delta",
    "sparse_keypoint_masks",
    "tracking_mode_select",
]
