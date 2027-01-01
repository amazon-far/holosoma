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
        Delay range and when to redraw.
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
        self._ranged = cfg.delay_step_range[0] < cfg.delay_step_range[1]
        self._all_envs = torch.arange(env.num_envs, device=device)

        # Ring buffer [num_envs, max delay + 1, *obs_shape], allocated on the first push.
        self._buffer: torch.Tensor | None = None
        self._buffer_len = cfg.delay_step_range[1] + 1
        # Slot of each env's latest observation in the ring buffer.
        self._head = torch.zeros(env.num_envs, dtype=torch.long, device=device)
        # Envs whose history must be replaced by their next observation; all of them before the first push.
        self._pending_refill = torch.ones(env.num_envs, dtype=torch.bool, device=device)
        # Full pushes so far, which keys the per-step draws. Never reset: a teleport also calls
        # on_episode_start but stays in the same episode, and would otherwise repeat its draws.
        self._pushes = 0
        self._latency = self._draw(STAGE_SETUP, self._all_envs)

    def _draw(self, stage: int, env_ids: torch.Tensor, coords: tuple[int, ...] = ()) -> torch.Tensor:
        low, high = self.cfg.delay_step_range
        if not self._ranged:
            return torch.full((len(env_ids),), low, dtype=torch.long, device=self.device)
        sampler = TermSampler.bind(self.env.dr_base_seed, self._sampler_name, stage, self.env.episode_count)
        return sampler.draw_int(low, high, env_ids=env_ids, coords=coords).to(self.device)

    def on_episode_start(self, env_ids: torch.Tensor | None) -> None:
        """Refill the history of ``env_ids`` (``None`` for all) on their next push.

        With ``resample="episode"``, also draw their latency for the episode.
        """
        rows = self._all_envs if env_ids is None else env_ids
        self._pending_refill[rows] = True
        if self._ranged and self.cfg.resample == "episode" and len(rows) > 0:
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
            # A normal tensor even when first pushed in inference mode, so later pushes may write it outside.
            with torch.inference_mode(False):
                self._buffer = obs.new_zeros(self.env.num_envs, self._buffer_len, *obs.shape[1:])
        if env_ids is None:
            if self._ranged and self.cfg.resample == "step":
                self._latency = self._draw(STAGE_STEP, self._all_envs, (self._pushes,))
            self._pushes += 1
        rows = self._all_envs if env_ids is None else env_ids

        head = (self._head[rows] + 1) % self._buffer_len
        self._head[rows] = head
        self._buffer[rows, head] = obs
        refill = self._pending_refill[rows]
        if bool(refill.any()):
            self._buffer[rows[refill]] = obs[refill].unsqueeze(1)
            self._pending_refill[rows] = False
        return self._buffer[rows, (head - self._latency[rows]) % self._buffer_len]
