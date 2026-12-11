"""Observation terms of Holosoma-Global with Super Odometry: the world-pose inputs as a simulated root-pose
estimator corrupts them.

These are the world-pose inputs of the global tracker (``holosoma_tracker.terms.global_observation``) as a deployment
with onboard odometry produces them. The corruption state comes from the ``OdometryCorruption`` randomization term
(``holosoma_tracker.terms.odometry``): ``e`` is the error process's world-frame position error and ``v_hat`` its
velocity estimate.

===================================  ===========================================================
term                                 error-process channel
===================================  ===========================================================
``OdometryRootPositionDelta``        ``R_root^T (ref - p_hat) = clean - R_root^T e``, per frame
``OdometryBaseLinVel``               ``R_root^T v_hat``
``OdometryRootOrientation``          unchanged (a deployment takes the orientation from the IMU)
``OdometrySparseKeypointTargets``    visible key-point positions shifted by ``-R_body^T e``
===================================  ===========================================================

During the optional cross-fade each channel is
``clean + (1 - c) * (bias channel + white noise - clean) + c * (error-process channel - clean)``, with
the per-episode bias channels of ``OdometryBias`` and the fade weight ``c`` of the randomization
term. Inside a pose-dropout window the root position and velocity inputs are zeroed, or (belief
windows) offset by a drifting belief error; ``pose_validity`` reports 0 inside a window or while
the estimate is stale.
"""

from __future__ import annotations

from typing import Any

import torch

from holosoma.managers.observation.base import ObservationTermBase
from holosoma.managers.observation.terms.wbt import base_lin_vel
from holosoma.utils.rotations import quat_rotate_inverse
from holosoma_tracker.terms.common import motion_command
from holosoma_tracker.terms.global_observation import (
    DEFAULT_FRAME_OFFSETS,
    SparseKeypointTargets,
    future_root_orientation,
    future_root_position_delta,
)
from holosoma_tracker.terms.odometry import ODOMETRY_CORRUPTION_TERM, OdometryCorruption, get_odometry_corruption


def _blend(clean: torch.Tensor, bias: torch.Tensor, process: torch.Tensor, c: float) -> torch.Tensor:
    return clean + (1.0 - c) * (bias - clean) + c * (process - clean)


def _uniform(like: torch.Tensor, magnitude: float, generator: torch.Generator | None) -> torch.Tensor:
    rand = torch.rand(like.shape, generator=generator, device=like.device, dtype=like.dtype)
    return (rand * 2.0 - 1.0) * magnitude


class _OdometryTerm(ObservationTermBase):
    """Shared plumbing: the corruption term and the cross-fade white noise of a channel."""

    def _corruption(self, env: Any) -> OdometryCorruption:
        return get_odometry_corruption(env, self.cfg.params.get("corruption_term", ODOMETRY_CORRUPTION_TERM))

    def _bias_noise(self, corruption: OdometryCorruption) -> float:
        return 0.0

    def generate_noise(self, obs: torch.Tensor, generator: torch.Generator | None) -> torch.Tensor:
        """The bias model's white noise, faded out with the cross-fade (``cfg.noise`` must be 0)."""
        corruption = self._corruption(self.env)
        weight = (1.0 - corruption.fade_weight()) * self._bias_noise(corruption)
        if weight <= 0.0:
            return obs
        return obs + _uniform(obs, 1.0, generator) * weight


class OdometryRootPositionDelta(_OdometryTerm):
    """``future_root_position_delta`` from the estimated root position (zeroed in dropout windows)."""

    def read(self, env: Any, env_ids: torch.Tensor | None = None, **kwargs: Any) -> torch.Tensor:
        corruption = self._corruption(env)
        assert corruption.process is not None and corruption.windows is not None and corruption.bias is not None
        frame_offsets = tuple(kwargs.get("frame_offsets", DEFAULT_FRAME_OFFSETS))
        clean = future_root_position_delta(env, frame_offsets)
        num_envs = clean.shape[0]
        frames = clean.reshape(num_envs, -1, 3)
        root_quat = motion_command(env).robot_ref_quat_w
        error_b = quat_rotate_inverse(root_quat, corruption.process.e_pos_w, w_last=True)
        process = frames - error_b[:, None, :]
        bias = corruption.bias
        ramp = bias.ramp(env.episode_length_buf)
        biased = (
            bias.rotate(frames, env.simulator.base_quat, ramp)
            + bias.offset_b(env.simulator.base_quat, ramp)[:, None, :]
        )
        out = _blend(frames, biased, process, corruption.fade_weight())
        windows = corruption.windows
        out = out + quat_rotate_inverse(env.simulator.base_quat, windows.drift, w_last=True)[:, None, :]
        out = torch.where(windows.zeroed[:, None, None], torch.zeros_like(out), out).reshape(num_envs, -1)
        return out if env_ids is None else out[env_ids]

    def _bias_noise(self, corruption: OdometryCorruption) -> float:
        return corruption.crossfade.root_pos_noise

    def generate_noise(self, obs: torch.Tensor, generator: torch.Generator | None) -> torch.Tensor:
        noisy = super().generate_noise(obs, generator)
        windows = self._corruption(self.env).windows
        assert windows is not None
        zeroed = windows.zeroed if obs.shape[0] == windows.zeroed.shape[0] else None
        if zeroed is None:  # a row subset (terminal observations): noise only, windows already applied
            return noisy
        return torch.where(zeroed[:, None], torch.zeros_like(noisy), noisy)


class OdometryBaseLinVel(_OdometryTerm):
    """Base linear velocity from the estimated root velocity (zeroed in dropout windows)."""

    def read(self, env: Any, env_ids: torch.Tensor | None = None, **kwargs: Any) -> torch.Tensor:
        corruption = self._corruption(env)
        assert corruption.process is not None and corruption.windows is not None and corruption.bias is not None
        clean = base_lin_vel(env)
        process = quat_rotate_inverse(motion_command(env).robot_ref_quat_w, corruption.process.v_hat_w, w_last=True)
        bias = corruption.bias
        ramp = bias.ramp(env.episode_length_buf)
        biased = bias.rotate(clean[:, None, :], env.simulator.base_quat, ramp)[:, 0] + bias.vel_bias * ramp[:, None]
        out = _blend(clean, biased, process, corruption.fade_weight())
        windows = corruption.windows
        white = torch.where(windows.belief_active[:, None], windows.vel_white, torch.zeros_like(windows.vel_white))
        out = out + windows.vel_bias + white
        out = torch.where(windows.zeroed[:, None], torch.zeros_like(out), out)
        return out if env_ids is None else out[env_ids]

    def _bias_noise(self, corruption: OdometryCorruption) -> float:
        return corruption.crossfade.base_lin_vel_noise


class OdometryRootOrientation(_OdometryTerm):
    """``future_root_orientation``; only the cross-fade's bias channel corrupts it."""

    def read(self, env: Any, env_ids: torch.Tensor | None = None, **kwargs: Any) -> torch.Tensor:
        corruption = self._corruption(env)
        assert corruption.bias is not None
        frame_offsets = tuple(kwargs.get("frame_offsets", DEFAULT_FRAME_OFFSETS))
        clean = future_root_orientation(env, frame_offsets)
        num_envs = clean.shape[0]
        c = corruption.fade_weight()
        if c < 1.0:
            bias = corruption.bias
            rot6d = clean.reshape(num_envs, -1, 6)
            biased = bias.rotate_rot6d(rot6d, env.simulator.base_quat, bias.ramp(env.episode_length_buf)).reshape(
                num_envs, -1
            )
            clean = _blend(clean, biased, clean, c)
        return clean if env_ids is None else clean[env_ids]

    def _bias_noise(self, corruption: OdometryCorruption) -> float:
        return corruption.crossfade.root_ori_noise


def pose_validity(env: Any, corruption_term: str = ODOMETRY_CORRUPTION_TERM) -> torch.Tensor:
    """``(num_envs, 1)``: 1.0 when the pose estimate is trusted this step, else 0.0."""
    corruption = get_odometry_corruption(env, corruption_term)
    assert corruption.windows is not None
    trusted = ~corruption.windows.active & ~corruption.stale
    return trusted.to(torch.float32).unsqueeze(-1)


class OdometrySparseKeypointTargets(SparseKeypointTargets):
    """``SparseKeypointTargets`` relative to the estimated robot key-point positions.

    Additional param: ``corruption_term`` (default ``ODOMETRY_CORRUPTION_TERM``).
    """

    def read(self, env: Any, env_ids: torch.Tensor | None = None, **kwargs: Any) -> torch.Tensor:
        corruption_term = kwargs.pop("corruption_term", ODOMETRY_CORRUPTION_TERM)
        out = super().read(env, env_ids, **kwargs)
        corruption = get_odometry_corruption(env, corruption_term)
        assert corruption.process is not None and corruption.bias is not None and self._body_ids is not None
        rows = slice(None) if env_ids is None else env_ids
        num_rows = out.shape[0]
        num_frames, num_points = len(self.frame_offsets), len(self.keypoint_names)
        poses = out.reshape(num_rows, num_frames * num_points, 9)
        visible = self.visibility()[rows].to(out.dtype).unsqueeze(1).expand(-1, num_frames, -1)
        visible = visible.reshape(num_rows, num_frames * num_points, 1)
        body_quat = motion_command(env).robot_body_quat_w[rows][:, self._body_ids].repeat(1, num_frames, 1)
        error = corruption.process.e_pos_w[rows][:, None, :].expand(-1, num_frames * num_points, -1)
        error_b = quat_rotate_inverse(body_quat.reshape(-1, 4), error.reshape(-1, 3), w_last=True)
        process = torch.cat((poses[..., :3] - error_b.reshape(poses[..., :3].shape) * visible, poses[..., 3:]), dim=-1)
        c = corruption.fade_weight()
        if c < 1.0:
            bias = corruption.bias
            base_quat = env.simulator.base_quat[rows]
            ramp = bias.ramp(env.episode_length_buf[rows])
            biased = torch.cat(
                (
                    bias.rotate(poses[..., :3], base_quat, ramp, env_ids),
                    bias.rotate_rot6d(poses[..., 3:], base_quat, ramp, env_ids),
                ),
                dim=-1,
            )
            process = _blend(poses, biased, process, c)
        return process.flatten(1)

    def generate_noise(self, obs: torch.Tensor, generator: torch.Generator | None) -> torch.Tensor:
        """The bias model's white noise on the key-point poses, faded out."""
        corruption = get_odometry_corruption(self.env, self.cfg.params.get("corruption_term", ODOMETRY_CORRUPTION_TERM))
        weight = (1.0 - corruption.fade_weight()) * corruption.crossfade.keypoint_noise
        if weight <= 0.0:
            return obs
        return obs + _uniform(obs, weight, generator)


__all__ = [
    "OdometryBaseLinVel",
    "OdometryRootOrientation",
    "OdometryRootPositionDelta",
    "OdometrySparseKeypointTargets",
    "pose_validity",
]
