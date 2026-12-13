"""Odometry-error domain randomization of Holosoma-Global with Super Odometry.

``OdometryCorruption`` simulates, per environment, the errors an onboard root-pose estimator (e.g. lidar-inertial
odometry) adds to the world-pose inputs; the odometry observation terms (``holosoma_tracker.terms.global_odometry``)
apply them. Three processes:

- ``OdometryErrorProcess``: per episode from its first step, yaw / xy / z random walks, a yaw bias of random sign, an
  xy drift proportional to the distance travelled, a z bias and a lagged, biased, noisy velocity, the biases ramped in
  over ``onset_ramp_s`` (``holosoma_tracker.terms.odometry_config.OdometryErrorModel``). Positions are reported
  relative to the first step; optional stale events freeze the estimate, mark it invalid and re-localize it with a
  jump that fades out.
- ``PoseDropoutWindows``: windows in which the world-pose inputs are zeroed or replaced by a slowly drifting belief.
- ``OdometryBias``: a per-episode constant yaw / position / velocity bias ramped in over the first steps; training can
  cross-fade from it to the error process (``OdometryCrossfade``).

The processes take their random numbers as arguments; ``OdometryCorruption`` draws them from the manager's keyed
sampler.
"""

from __future__ import annotations

import math
from typing import Any, TypeVar

import torch

from holosoma.config_types.randomization import RandomizationTermCfg
from holosoma.managers.randomization.base import RandomizationTermBase
from holosoma.utils.rotations import quat_rotate, quat_rotate_inverse
from holosoma.utils.sampler import TermSampler
from holosoma_tracker.terms.odometry_config import (
    OdometryBiasModel,
    OdometryCrossfade,
    OdometryErrorModel,
    PoseDropoutModel,
)

TELEPORT_M = 0.5
"""A true root jump larger than this within one step starts a new episode of the error process."""
ODOMETRY_CORRUPTION_TERM = "odometry_corruption"
"""Default name of the ``OdometryCorruption`` randomization term that the odometry observation terms read."""

_PROCESS_STEP_DRAWS = 12
_PROCESS_EPISODE_DRAWS = 5
_PROCESS_STALE_DRAWS = 8


_Model = TypeVar("_Model", OdometryErrorModel, PoseDropoutModel, OdometryCrossfade)


def _rz(v: torch.Tensor, c: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """Rotate the 3-vectors ``v`` (last axis) about z by the angle of cosine ``c`` and sine ``s`` (broadcast)."""
    return torch.stack([c * v[..., 0] - s * v[..., 1], s * v[..., 0] + c * v[..., 1], v[..., 2]], dim=-1)


def _gaussian(u: torch.Tensor) -> torch.Tensor:
    """Standard normals from uniforms in (0, 1)."""
    eps = torch.finfo(u.dtype).eps
    return torch.special.ndtri(u.clamp(eps, 1.0 - eps))


class OdometryErrorProcess:
    """Per-environment odometry error state (see the module docstring)."""

    def __init__(self, num_envs: int, device: str | torch.device, dt: float, model: OdometryErrorModel) -> None:
        if dt <= 0.0 or model.scale < 0.0 or model.heavy_tail_scale < 0.0:
            raise ValueError("odometry error process needs dt > 0 and non-negative scales")
        if not 0.0 <= model.vel_lag_alpha < 1.0:
            raise ValueError(f"vel_lag_alpha must be in [0, 1), got {model.vel_lag_alpha}")
        if not (0.0 <= model.heavy_tail_prob <= 1.0 and 0.0 <= model.stale_prob <= 1.0):
            raise ValueError("heavy_tail_prob and stale_prob must be in [0, 1]")
        if model.stale_dur_s[0] <= 0.0 or model.reloc_fade_s[0] <= 0.0:
            raise ValueError("stale_dur_s and reloc_fade_s must be positive")
        self.dt = float(dt)
        self.model = model
        n = num_envs

        def zeros(*shape: int) -> torch.Tensor:
            return torch.zeros(n, *shape, device=device)

        self.p0, self.prev_pos, self.prev_xy = zeros(3), zeros(3), zeros(2)
        self.dist, self.yaw_bias, self.z_bias, self.s_ep = zeros(), zeros(), zeros(), zeros()
        self.drift_dir, self.vel_bias = zeros(2), zeros(3)
        self.yaw_rw, self.xy_rw, self.z_rw = zeros(), zeros(2), zeros()
        self.vel_lag, self.e0 = zeros(3), zeros(3)
        self.has_lag = torch.zeros(n, dtype=torch.bool, device=device)
        self.k = torch.zeros(n, dtype=torch.long, device=device)
        self.e_pos_w, self.e_vel_w, self.v_hat_w = zeros(3), zeros(3), zeros(3)
        self.last_len = torch.full((n,), -1, dtype=torch.long, device=device)
        inf = torch.full((n,), float("inf"), device=device)
        self.stale_t0, self.stale_t1, self.reloc_fade = inf.clone(), inf.clone(), torch.ones(n, device=device)
        self.reloc_xy, self.reloc_yaw = zeros(2), zeros()
        self.p_frozen, self.v_frozen, self.ret_pos = zeros(3), zeros(3), zeros(3)
        self.in_stale = torch.zeros(n, dtype=torch.bool, device=device)
        self.stale = torch.zeros(n, dtype=torch.bool, device=device)
        self.pending = torch.ones(n, dtype=torch.bool, device=device)

    def resample(self, env_ids: torch.Tensor | None) -> None:
        """Start a new episode for ``env_ids`` at their next ``update``."""
        if env_ids is None:
            self.pending[:] = True
        else:
            self.pending[env_ids] = True

    def _start_episodes(self, refill: torch.Tensor, pos: torch.Tensor, u: torch.Tensor, w: torch.Tensor | None) -> None:
        m = self.model
        s = m.scale * torch.where(u[:, 4] < m.heavy_tail_prob, m.heavy_tail_scale, 1.0)
        sign = torch.where(u[:, 0] < 0.5, 1.0, -1.0)
        th_d = (u[:, 1] * 2.0 - 1.0) * math.pi
        th_v = (u[:, 2] * 2.0 - 1.0) * math.pi
        r = refill[:, None]
        self.s_ep = torch.where(refill, s, self.s_ep)
        self.yaw_bias = torch.where(refill, s * m.yaw_bias_rad * sign, self.yaw_bias)
        self.drift_dir = torch.where(r, torch.stack([torch.cos(th_d), torch.sin(th_d)], -1), self.drift_dir)
        self.z_bias = torch.where(refill, s * m.z_bias_m, self.z_bias)
        vel_dir = torch.stack([torch.cos(th_v), torch.sin(th_v), torch.zeros_like(th_v)], -1)
        self.vel_bias = torch.where(r, vel_dir * (s * m.vel_bias_mps)[:, None], self.vel_bias)
        self.p0 = torch.where(r, pos, self.p0)
        self.prev_xy = torch.where(r, pos[:, :2], self.prev_xy)
        self.dist = torch.where(refill, torch.zeros_like(self.dist), self.dist)
        self.k = torch.where(refill, torch.zeros_like(self.k), self.k)
        self.yaw_rw = torch.where(refill, torch.zeros_like(self.yaw_rw), self.yaw_rw)
        self.xy_rw = torch.where(r, torch.zeros_like(self.xy_rw), self.xy_rw)
        self.z_rw = torch.where(refill, torch.zeros_like(self.z_rw), self.z_rw)
        self.has_lag = torch.where(refill, torch.zeros_like(self.has_lag), self.has_lag)
        if w is not None:

            def lerp(bounds: tuple[float, float], col: int) -> torch.Tensor:
                return bounds[0] + (bounds[1] - bounds[0]) * w[:, col]

            has = w[:, 0] < m.stale_prob
            t0 = torch.where(has, lerp(m.stale_start_s, 1), torch.full_like(w[:, 0], float("inf")))
            self.stale_t0 = torch.where(refill, t0, self.stale_t0)
            self.stale_t1 = torch.where(refill, t0 + lerp(m.stale_dur_s, 2), self.stale_t1)
            angle = (w[:, 4] * 2.0 - 1.0) * math.pi
            jump = torch.stack([torch.cos(angle), torch.sin(angle)], -1) * lerp(m.reloc_xy_m, 3)[:, None]
            self.reloc_xy = torch.where(r, jump, self.reloc_xy)
            yaw = lerp(m.reloc_yaw_rad, 5) * torch.where(w[:, 6] < 0.5, 1.0, -1.0)
            self.reloc_yaw = torch.where(refill, yaw, self.reloc_yaw)
            self.reloc_fade = torch.where(refill, lerp(m.reloc_fade_s, 7), self.reloc_fade)
            self.in_stale = torch.where(refill, torch.zeros_like(self.in_stale), self.in_stale)

    def update(
        self,
        pos: torch.Tensor,
        vel: torch.Tensor,
        episode_length: torch.Tensor,
        *,
        episode_uniforms: torch.Tensor,
        stale_uniforms: torch.Tensor | None,
        step_gaussians: torch.Tensor,
    ) -> None:
        """Advance the envs whose ``episode_length`` changed; pending or teleported envs start at ``k = 0``.

        ``episode_uniforms`` (N, 5) and ``stale_uniforms`` (N, 8, only when ``stale_prob > 0``) are
        uniform draws for episodes starting now; ``step_gaussians`` (N, 12) are this step's normals.
        """
        m = self.model
        advanced = episode_length != self.last_len
        jumped = (pos - self.prev_pos).norm(dim=-1) > TELEPORT_M
        refill = self.pending | (jumped & advanced)
        step = advanced & ~refill
        act = refill | step
        if bool(refill.any()):
            self._start_episodes(refill, pos, episode_uniforms, stale_uniforms if m.stale_prob > 0.0 else None)
        self.k = torch.where(step, self.k + 1, self.k)
        g, sq, s = step_gaussians, math.sqrt(self.dt), self.s_ep
        stepf = step.to(pos.dtype)
        self.yaw_rw = self.yaw_rw + stepf * g[:, 0] * (s * m.yaw_rw_rad_per_sqrt_s * sq)
        self.xy_rw = self.xy_rw + stepf[:, None] * g[:, 1:3] * (s * m.xy_rw_m_per_sqrt_s * sq)[:, None]
        self.z_rw = self.z_rw + stepf * g[:, 3] * (s * m.z_rw_m_per_sqrt_s * sq)
        self.dist = self.dist + act.to(pos.dtype) * (pos[:, :2] - self.prev_xy).norm(dim=-1)
        self.prev_xy = torch.where(act[:, None], pos[:, :2], self.prev_xy)
        onset = m.onset_ramp_s
        r = torch.ones_like(s) if onset <= 0.0 else torch.clamp(self.k.to(pos.dtype) * self.dt / onset, max=1.0)
        psi = r * self.yaw_bias + self.yaw_rw + g[:, 4] * (s * m.yaw_white_rad)
        c, sn = torch.cos(psi), torch.sin(psi)
        rel = pos - self.p0
        e_pos = _rz(rel, c, sn) - rel
        exy = (s * m.xy_drift_per_m * self.dist)[:, None] * self.drift_dir + self.xy_rw
        exy = exy + g[:, 5:7] * (s * m.xy_white_m)[:, None]
        ez = r * self.z_bias + self.z_rw + g[:, 7] * (s * m.z_white_m)
        e_pos = e_pos + torch.cat([exy, ez[:, None]], dim=-1)
        v_rot = _rz(vel, c, sn)
        if m.vel_lag_alpha > 0.0:
            alpha = m.vel_lag_alpha
            lagged = torch.where(self.has_lag[:, None], alpha * self.vel_lag + (1.0 - alpha) * v_rot, v_rot)
            self.vel_lag = torch.where(act[:, None], lagged, self.vel_lag)
            self.has_lag = self.has_lag | act
            v_est = lagged
        else:
            v_est = v_rot
        e_vel = (v_est - vel) + r[:, None] * self.vel_bias + g[:, 8:11] * (s * m.vel_white_mps)[:, None]
        # Report the position error relative to the first step of the episode.
        self.e0 = torch.where(refill[:, None], e_pos, self.e0)
        e_aligned = e_pos - self.e0
        v_hat_new = vel + e_vel
        stale_now = torch.zeros_like(act)
        if m.stale_prob > 0.0:
            t = self.k.to(pos.dtype) * self.dt
            stale_now = act & (t >= self.stale_t0) & (t < self.stale_t1)
            entering = stale_now & ~self.in_stale
            self.p_frozen = torch.where(entering[:, None], self.prev_pos + self.e_pos_w, self.p_frozen)
            self.v_frozen = torch.where(entering[:, None], self.v_hat_w, self.v_frozen)
            leaving = act & self.in_stale & ~stale_now
            self.ret_pos = torch.where(leaving[:, None], pos, self.ret_pos)
            e_aligned = torch.where(stale_now[:, None], self.p_frozen - pos, e_aligned)
            v_hat_new = torch.where(stale_now[:, None], self.v_frozen, v_hat_new)
            fade = torch.clamp(1.0 - (t - self.stale_t1) / self.reloc_fade, 0.0, 1.0) * (t >= self.stale_t1).to(
                pos.dtype
            )
            fade = fade * act.to(pos.dtype)
            cy, sy = torch.cos(fade * self.reloc_yaw), torch.sin(fade * self.reloc_yaw)
            d = pos - self.ret_pos
            reloc = torch.cat([fade[:, None] * self.reloc_xy, torch.zeros_like(fade[:, None])], -1) + (
                _rz(d, cy, sy) - d
            )
            post = (fade > 0.0)[:, None]
            e_aligned = torch.where(post, e_aligned + reloc, e_aligned)
            v_hat_new = torch.where(post, _rz(v_hat_new, cy, sy), v_hat_new)
            e_vel = v_hat_new - vel
            self.in_stale = torch.where(act, stale_now, self.in_stale)
        keep = (~act)[:, None]
        self.e_pos_w = torch.where(keep, self.e_pos_w, e_aligned)
        self.e_vel_w = torch.where(keep, self.e_vel_w, e_vel)
        self.v_hat_w = torch.where(keep, self.v_hat_w, vel + self.e_vel_w)
        self.stale = torch.where(act, stale_now, self.stale)
        self.prev_pos = torch.where(act[:, None], pos, self.prev_pos)
        self.pending = self.pending & ~refill
        self.last_len = episode_length.clone()


class PoseDropoutWindows:
    """Per-environment pose-dropout windows (zeroed or belief), see ``PoseDropoutModel``."""

    def __init__(self, num_envs: int, device: str | torch.device, model: PoseDropoutModel) -> None:
        low, high = model.length_steps
        if not 0 < low <= high:
            raise ValueError(f"length_steps must satisfy 0 < min <= max, got {model.length_steps}")
        self.model = model
        n = num_envs
        self.active = torch.zeros(n, dtype=torch.bool, device=device)
        self.remaining = torch.zeros(n, dtype=torch.long, device=device)
        self.belief = torch.zeros(n, dtype=torch.bool, device=device)
        self.drift = torch.zeros(n, 3, device=device)
        self.vel_bias = torch.zeros(n, 3, device=device)
        self.reanchor = torch.zeros(n, dtype=torch.long, device=device)
        self.vel_white = torch.zeros(n, 3, device=device)

    def _lengths(self, u: torch.Tensor) -> torch.Tensor:
        low, high = self.model.length_steps
        return low + (u * (high - low + 1)).floor().clamp(max=high - low).long()

    def resample(self, env_ids: torch.Tensor, draws: torch.Tensor) -> None:
        """New episodes for ``env_ids``; ``draws`` (E, 6) = [start, length, mode] uniforms + 3 normals."""
        m = self.model
        start = draws[:, 0] < m.reset_prob
        self.active[env_ids] = start
        self.remaining[env_ids] = torch.where(start, self._lengths(draws[:, 1]), torch.zeros_like(env_ids))
        belief = start & (draws[:, 2] < m.belief_fraction)
        self.belief[env_ids] = belief
        self.drift[env_ids] = 0.0
        self.reanchor[env_ids] = 0
        self.vel_bias[env_ids] = torch.where(belief[:, None], draws[:, 3:6] * m.belief_vel_bias_sigma, 0.0)

    def step(self, draws: torch.Tensor) -> None:
        """Advance one control step; ``draws`` (N, 12) = [start, length, mode] uniforms + 9 normals."""
        m = self.model
        prev_active = self.active
        self.remaining = torch.where(self.active, self.remaining - 1, self.remaining)
        self.active = self.active & (self.remaining > 0)
        start = ~self.active & (draws[:, 0] < m.start_prob)
        self.active = self.active | start
        self.remaining = torch.where(start, self._lengths(draws[:, 1]), self.remaining)
        ended = prev_active & ~self.active & ~start & self.belief
        modes = draws[:, 2] < m.belief_fraction
        started_zero = start & ~modes
        self.belief = torch.where(start, modes, self.belief)
        started = start & modes
        # A belief error that ends decays linearly over reanchor_steps; a new window cancels the decay.
        self.reanchor = torch.where(ended, torch.full_like(self.reanchor, m.belief_reanchor_steps), self.reanchor)
        self.reanchor = torch.where(started, torch.zeros_like(self.reanchor), self.reanchor)
        self.vel_bias = torch.where(started[:, None], draws[:, 3:6] * m.belief_vel_bias_sigma, self.vel_bias)
        accumulating = self.active & self.belief
        sigma_step = m.belief_drift_rms_m / math.sqrt(m.belief_drift_horizon_steps)
        self.drift = torch.where(accumulating[:, None], self.drift + draws[:, 6:9] * sigma_step, self.drift)
        ramping = ~self.active & (self.reanchor > 0)
        denom = self.reanchor.clamp(min=1).to(self.drift.dtype)[:, None]
        factor = torch.where(ramping[:, None], (denom - 1.0) / denom, torch.ones_like(denom))
        self.drift = self.drift * factor
        self.vel_bias = self.vel_bias * factor
        self.reanchor = torch.where(ramping, self.reanchor - 1, self.reanchor)
        # A zeroed window clears any belief error.
        self.drift = torch.where(started_zero[:, None], torch.zeros_like(self.drift), self.drift)
        self.vel_bias = torch.where(started_zero[:, None], torch.zeros_like(self.vel_bias), self.vel_bias)
        self.reanchor = torch.where(started_zero, torch.zeros_like(self.reanchor), self.reanchor)
        self.vel_white = draws[:, 9:12] * m.belief_vel_sigma

    @property
    def zeroed(self) -> torch.Tensor:
        """Environments inside a zeroed window."""
        return self.active & ~self.belief

    @property
    def belief_active(self) -> torch.Tensor:
        """Environments inside a belief window."""
        return self.active & self.belief


class OdometryBias:
    """Per-environment ramped odometry bias (see ``OdometryBiasModel``)."""

    def __init__(self, num_envs: int, device: str | torch.device, model: OdometryBiasModel) -> None:
        if model.ramp_steps <= 0:
            raise ValueError(f"ramp_steps must be positive, got {model.ramp_steps}")
        self.model = model
        self.yaw = torch.zeros(num_envs, device=device)
        self.xy = torch.zeros(num_envs, 2, device=device)
        self.z = torch.zeros(num_envs, device=device)
        self.vel_bias = torch.zeros(num_envs, 3, device=device)
        m = model
        self._vel_ranges = torch.tensor([m.vel_range_xy_mps, m.vel_range_xy_mps, m.vel_range_z_mps], device=device)

    def resample(self, env_ids: torch.Tensor, u: torch.Tensor) -> None:
        """New biases for ``env_ids`` from uniforms ``u`` (E, 7): yaw, xy (2), z, velocity (3)."""
        m, k = self.model, self.model.strength
        signed = u * 2.0 - 1.0
        self.yaw[env_ids] = signed[:, 0] * (m.yaw_range_rad * k)
        self.xy[env_ids] = signed[:, 1:3] * (m.xy_range_m * k)
        self.z[env_ids] = signed[:, 3] * (m.z_range_m * k)
        self.vel_bias[env_ids] = signed[:, 4:7] * (self._vel_ranges * k)

    def ramp(self, episode_length: torch.Tensor) -> torch.Tensor:
        """Ramp-in factor of the bias, in [0, 1], at ``episode_length`` steps into the episode."""
        return (episode_length.to(self.yaw.dtype) / float(self.model.ramp_steps)).clamp(max=1.0)

    def rotate(
        self, vectors_b: torch.Tensor, base_quat: torch.Tensor, ramp: torch.Tensor, env_ids: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Rotate (N, K, 3) base-frame vectors of ``env_ids`` (all environments if None) by the ramped yaw error about
        the world z axis."""
        n, k, _ = vectors_b.shape
        yaw = (self.yaw if env_ids is None else self.yaw[env_ids]) * ramp
        c, s = torch.cos(yaw)[:, None], torch.sin(yaw)[:, None]
        quat = base_quat[:, None, :].expand(n, k, 4).reshape(n * k, 4)
        v_w = quat_rotate(quat, vectors_b.reshape(n * k, 3), w_last=True).reshape(n, k, 3)
        v_w = _rz(v_w, c, s)
        return quat_rotate_inverse(quat, v_w.reshape(n * k, 3), w_last=True).reshape(n, k, 3)

    def rotate_rot6d(
        self, rot6d: torch.Tensor, base_quat: torch.Tensor, ramp: torch.Tensor, env_ids: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Rotate (N, K, 6) row-major rot6d blocks (two matrix columns) like ``rotate``."""
        n, k, _ = rot6d.shape
        columns = rot6d.reshape(n, k, 3, 2).permute(0, 1, 3, 2).reshape(n, 2 * k, 3)
        columns = self.rotate(columns, base_quat, ramp, env_ids)
        return columns.reshape(n, k, 2, 3).permute(0, 1, 3, 2).reshape(n, k, 6)

    def offset_b(self, base_quat: torch.Tensor, ramp: torch.Tensor) -> torch.Tensor:
        """(N, 3) ramped world-frame position offset, in the base frame."""
        offset_w = torch.cat([self.xy, self.z[:, None]], dim=-1) * ramp[:, None]
        return quat_rotate_inverse(base_quat, offset_w, w_last=True)


class OdometryCorruption(RandomizationTermBase):
    """Randomization term owning the odometry error process and the pose-dropout windows.

    Params: ``error_model`` (``OdometryErrorModel``), ``dropout`` (``PoseDropoutModel``) and
    ``crossfade`` (``OdometryCrossfade``, default: error process only).
    The processes advance once per control step, after resets and before the observations; the
    odometry observation terms read them through ``env.randomization_manager.get_state(<term name>)``.
    """

    def __init__(self, cfg: RandomizationTermCfg, env: Any) -> None:
        super().__init__(cfg, env)
        params = dict(cfg.params)
        self.error_model = _model(params.get("error_model"), OdometryErrorModel)
        self.dropout_model = _model(params.get("dropout"), PoseDropoutModel)
        self.crossfade = _model(params.get("crossfade"), OdometryCrossfade)
        self.process: OdometryErrorProcess | None = None
        self.windows: PoseDropoutWindows | None = None
        self.bias: OdometryBias | None = None
        self._steps = 0
        self._train_steps = 0

    def setup(self, sampler: TermSampler) -> None:
        env = self.env
        self.process = OdometryErrorProcess(env.num_envs, env.device, float(env.dt), self.error_model)
        self.windows = PoseDropoutWindows(env.num_envs, env.device, self.dropout_model)
        self.bias = OdometryBias(env.num_envs, env.device, self.crossfade.bias)
        all_envs = torch.arange(env.num_envs, device=env.device)
        self.windows.resample(all_envs, self._window_draws(sampler, all_envs, 6, stream=0))
        self.bias.resample(all_envs, self._uniforms(sampler, all_envs, 7, stream=3))

    def reset(self, env_ids: torch.Tensor | None, sampler: TermSampler) -> None:
        if self.process is None or self.windows is None or self.bias is None:
            return
        env_ids = torch.arange(self.env.num_envs, device=self.env.device) if env_ids is None else env_ids
        self.process.resample(env_ids)
        self.windows.resample(env_ids, self._window_draws(sampler, env_ids, 6, stream=0))
        self.bias.resample(env_ids, self._uniforms(sampler, env_ids, 7, stream=3))

    def step(self, sampler: TermSampler) -> None:
        if self.process is None or self.windows is None:
            return
        env = self.env
        all_envs = torch.arange(env.num_envs, device=env.device)
        self._steps += 1
        if not getattr(env, "is_evaluating", False):
            self._train_steps += 1
        root = env.simulator.robot_root_states
        process_u = self._uniforms(
            sampler, all_envs, _PROCESS_EPISODE_DRAWS + _PROCESS_STALE_DRAWS + _PROCESS_STEP_DRAWS, stream=1
        )
        self.process.update(
            root[:, 0:3].float(),
            root[:, 7:10].float(),
            env.episode_length_buf,
            episode_uniforms=process_u[:, :_PROCESS_EPISODE_DRAWS],
            stale_uniforms=process_u[:, _PROCESS_EPISODE_DRAWS : _PROCESS_EPISODE_DRAWS + _PROCESS_STALE_DRAWS],
            step_gaussians=_gaussian(process_u[:, -_PROCESS_STEP_DRAWS:]),
        )
        self.windows.step(self._window_draws(sampler, all_envs, 12, stream=2))

    def _uniforms(self, sampler: TermSampler, env_ids: torch.Tensor, count: int, stream: int) -> torch.Tensor:
        columns = torch.arange(count)[None, :]
        step = torch.full((1, 1), self._steps, dtype=torch.long)
        return sampler.draw([0.0, 1.0], env_ids=env_ids, coords=(stream, step, columns), device=self.env.device)

    def _window_draws(self, sampler: TermSampler, env_ids: torch.Tensor, count: int, stream: int) -> torch.Tensor:
        u = self._uniforms(sampler, env_ids, count, stream)
        return torch.cat((u[:, :3], _gaussian(u[:, 3:])), dim=-1)

    def fade_weight(self) -> float:
        """Weight ``c`` of the error process in the cross-fade (1 once the fade is complete)."""
        return crossfade_weight(self.crossfade, self._train_steps)

    def state_dict(self) -> dict[str, Any]:
        return {"train_steps": self._train_steps}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self._train_steps = int(state.get("train_steps", 0))

    @property
    def stale(self) -> torch.Tensor:
        assert self.process is not None
        return self.process.stale


def _model(value: Any, model: type[_Model]) -> _Model:
    """A params entry as ``model``: the default when unset, and built from the dict a reloaded saved config holds."""
    if not value:
        return model()
    return model(**value) if isinstance(value, dict) else value


def crossfade_weight(crossfade: OdometryCrossfade, train_steps: int) -> float:
    """``min(1, iteration / crossfade.iterations)`` with whole iterations of ``steps_per_iteration`` steps."""
    if crossfade.iterations <= 0:
        return 1.0
    return min(1.0, (train_steps // crossfade.steps_per_iteration) / float(crossfade.iterations))


def get_odometry_corruption(env: Any, term_name: str = ODOMETRY_CORRUPTION_TERM) -> OdometryCorruption:
    """The env's ``OdometryCorruption`` randomization term."""
    term = env.randomization_manager.get_state(term_name)
    if not isinstance(term, OdometryCorruption) or term.process is None:
        raise RuntimeError(f"odometry observation terms need the {term_name!r} randomization term (OdometryCorruption)")
    return term


__all__ = [
    "ODOMETRY_CORRUPTION_TERM",
    "TELEPORT_M",
    "OdometryBias",
    "OdometryCorruption",
    "OdometryErrorProcess",
    "PoseDropoutWindows",
    "crossfade_weight",
    "get_odometry_corruption",
]
