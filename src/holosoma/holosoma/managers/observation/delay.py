"""Per-term observation latency."""

from __future__ import annotations

from typing import Any

import torch

from holosoma.config_types.observation import ObsDelayCfg
from holosoma.utils.sampler import STAGE_RESET, STAGE_SETUP, STAGE_STEP, TermSampler


class FrameDelay:
    """Per-env history of one term's observations, served with a fixed or ranged latency.

    When an env's episode starts, its next observation replaces its whole history, so it is never
    served an observation from before the reset. Ranged latencies are keyed by the run's
    randomization seed through :class:`TermSampler`, like the action delay.

    Parameters
    ----------
    cfg : ObsDelayCfg
        Latency range, buffer length and when to redraw.
    env : Any
        Environment instance; a ranged latency reads its ``dr_base_seed`` and ``episode_count``.
    name : str
        Name that keys the latency draws, unique per delayed term.
    device : str
        Device of the observations.
    """

    def __init__(self, cfg: ObsDelayCfg, env: Any, name: str, device: str) -> None:
        self.cfg = cfg
        self.env = env
        self.device = device
        self._sampler_name = f"obs_delay:{name}"
        self._ranged = cfg.latency_step_range[0] < cfg.latency_step_range[1]

        # [num_envs, buffer_len, *obs_shape], oldest first; allocated on the first push.
        self._buffer: torch.Tensor | None = None
        # Envs whose history must be replaced by their next observation; all of them before the first push.
        self._pending_refill = torch.ones(env.num_envs, dtype=torch.bool, device=device)
        # Full pushes so far, which keys the per-step draws. Never reset: a teleport also calls
        # on_episode_start but stays in the same episode, and would otherwise repeat its draws.
        self._pushes = 0
        self._latency = self._draw(STAGE_SETUP, torch.arange(env.num_envs, device=device))

    def _draw(self, stage: int, env_ids: torch.Tensor, coords: tuple[int, ...] = ()) -> torch.Tensor:
        low, high = self.cfg.latency_step_range
        if not self._ranged:
            return torch.full((len(env_ids),), low, dtype=torch.long, device=self.device)
        sampler = TermSampler.bind(self.env.dr_base_seed, self._sampler_name, stage, self.env.episode_count)
        return sampler.draw_int(low, high, env_ids=env_ids, coords=coords).to(self.device)

    def on_episode_start(self, env_ids: torch.Tensor | None) -> None:
        """Refill the history of ``env_ids`` (``None`` for all) on their next push.

        With ``latency_resample="episode"``, also draw their latency for the episode.
        """
        rows = torch.arange(self.env.num_envs, device=self.device) if env_ids is None else env_ids
        self._pending_refill[rows] = True
        if self._ranged and self.cfg.latency_resample == "episode" and len(rows) > 0:
            self._latency[rows] = self._draw(STAGE_RESET, rows)

    def push(self, obs: torch.Tensor, env_ids: torch.Tensor | None) -> torch.Tensor:
        """Append ``obs`` to the history of its envs and return their delayed observations.

        Parameters
        ----------
        obs : torch.Tensor
            Current observations of ``env_ids``, ``[num_rows, *obs_shape]``.
        env_ids : torch.Tensor or None
            Envs the rows belong to. ``None`` is the once-per-frame push of every env, which redraws a
            per-step latency; a row subset advances only its rows and keeps their latency.

        Returns
        -------
        torch.Tensor
            Delayed observations, a new tensor with the shape and dtype of ``obs``.
        """
        if self._buffer is None:
            self._buffer = obs.new_zeros(self.env.num_envs, self.cfg.buffer_len, *obs.shape[1:])
        if env_ids is None:
            if self._ranged and self.cfg.latency_resample == "step":
                every_env = torch.arange(self.env.num_envs, device=self.device)
                self._latency = self._draw(STAGE_STEP, every_env, (self._pushes,))
            self._pushes += 1
            history = self._buffer = self._appended(self._buffer, obs, self._pending_refill)
            self._pending_refill[:] = False
            latency = self._latency
        else:
            history = self._appended(self._buffer[env_ids], obs, self._pending_refill[env_ids])
            self._buffer[env_ids] = history
            self._pending_refill[env_ids] = False
            latency = self._latency[env_ids]
        rows = torch.arange(len(obs), device=self.device)
        return history[rows, self.cfg.buffer_len - 1 - latency]

    def _appended(self, history: torch.Tensor, obs: torch.Tensor, refill: torch.Tensor) -> torch.Tensor:
        """``history`` without its oldest frame and with ``obs`` appended; the ``refill`` rows hold only ``obs``."""
        appended = torch.cat([history[:, 1:], obs.unsqueeze(1)], dim=1)
        if bool(refill.any()):
            appended[refill] = obs[refill].unsqueeze(1).expand_as(appended[refill])
        return appended
