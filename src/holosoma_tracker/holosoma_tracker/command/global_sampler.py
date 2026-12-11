"""Two-layer failure-adaptive motion sampler of Holosoma-Global.

Every motion is split into fixed-size frame bins. The sampler keeps, per bin, a frame-normalized
exposure count and a failure count (both start at a pseudo-count) and draws reset states with a
probability that mixes

- the bin's failure rate, capped at ``failure_rate_max_over_mean`` times the mean rate, and
- a uniform share of weight ``uniform_ratio``,

weighted by ``frame_count(bin) / num_bins(motion)`` so that long clips are not favoured just
because they have more bins. Reset frames are drawn uniformly inside the selected bin and then
moved back by up to ``pre_failure_window_frames`` so that the policy practises the lead-up to a
failure.

Sampling is two-stage, which bounds the per-step cost on large corpora: an *active pool* of
``active_pool_size`` motions is drawn (with replacement) from the per-motion marginal of the full
distribution, optionally scaled by a per-motion prior, and resets are drawn from the bins of the
pool. The pool is redrawn every ``pool_resample_interval_steps`` environment steps. The
probability snapshot is refreshed every ``probability_refresh_interval_steps`` steps, and under
``torch.distributed`` the counters are averaged across ranks every ``counter_sync_interval_steps``.
"""

from __future__ import annotations

from typing import Any

import torch

from holosoma_tracker import distributed
from holosoma_tracker.command.config import FailureAdaptiveSamplerConfig


class FailureAdaptiveSampler:
    """Per-motion, per-bin failure-adaptive sampler over the clips of a corpus (``motion_lengths[i]`` is clip ``i``)."""

    def __init__(
        self,
        motion_lengths: torch.Tensor,
        cfg: FailureAdaptiveSamplerConfig,
        device: str | torch.device,
        motion_prior: torch.Tensor | None = None,
    ) -> None:
        lengths = torch.as_tensor(motion_lengths, dtype=torch.long, device=device)
        if lengths.ndim != 1 or lengths.numel() == 0 or bool(torch.any(lengths <= 0)):
            raise ValueError("motion lengths must be a non-empty vector of positive frame counts")
        self.cfg = cfg
        self.device = device
        self.motion_lengths = lengths
        self.num_motions = int(lengths.numel())
        bin_size = cfg.bin_size_frames

        # Flat bin layout over all motions.
        self.bins_per_motion = torch.div(lengths + bin_size - 1, bin_size, rounding_mode="floor")
        self.bin_offsets = torch.cat((lengths.new_zeros(1), self.bins_per_motion.cumsum(dim=0)))
        self.num_bins = int(self.bin_offsets[-1].item())
        motion_index = torch.arange(self.num_motions, dtype=torch.long, device=device)
        self.bin_motion_ids = torch.repeat_interleave(motion_index, self.bins_per_motion)
        self.bin_local_ids = torch.arange(self.num_bins, device=device) - self.bin_offsets[self.bin_motion_ids]
        bin_starts = self.bin_local_ids * bin_size
        self.bin_frame_counts = torch.minimum(
            lengths[self.bin_motion_ids] - bin_starts, torch.full_like(bin_starts, bin_size)
        ).float()
        self.bin_sequence_weights = self.bin_frame_counts / self.bins_per_motion[self.bin_motion_ids].float()

        if motion_prior is not None:
            motion_prior = torch.as_tensor(motion_prior, dtype=torch.float32, device=device)
            if motion_prior.shape != (self.num_motions,) or bool(torch.any(motion_prior < 0.0)):
                raise ValueError("motion_prior must be a non-negative vector with one entry per motion")
        self.motion_prior = motion_prior

        self.bin_failures = torch.full((self.num_bins,), cfg.initial_count, dtype=torch.float32, device=device)
        self.bin_exposures = torch.full_like(self.bin_failures, cfg.initial_count)
        self.steps = 0

        self.refresh_probabilities(refresh_pool=False)
        self.resample_pool()

    # ------------------------------------------------------------------------------------------
    # Distribution
    # ------------------------------------------------------------------------------------------
    def _failure_rates(self) -> torch.Tensor:
        rates = self.bin_failures.double() / self.bin_exposures.double()
        if not bool(torch.all(torch.isfinite(rates))) or bool(torch.any(rates < 0.0)):
            raise FloatingPointError("adaptive sampler counters produced invalid failure rates")
        return rates

    def _bin_probabilities(
        self, bin_ids: torch.Tensor, rates: torch.Tensor, motion_prior: torch.Tensor | None = None
    ) -> torch.Tensor:
        selected = rates[bin_ids]
        clipped = torch.minimum(selected, selected.mean() * self.cfg.failure_rate_max_over_mean)
        failure_mass = clipped.sum()
        if not bool(torch.isfinite(failure_mass)) or not bool(failure_mass > 0.0):
            raise FloatingPointError("adaptive sampler has no failure mass")
        uniform = torch.full_like(clipped, 1.0 / clipped.numel())
        ratio = self.cfg.uniform_ratio
        scores = (clipped / failure_mass * (1.0 - ratio) + uniform * ratio) * self.bin_sequence_weights[
            bin_ids
        ].double()
        if motion_prior is not None:
            scores = scores * motion_prior[self.bin_motion_ids[bin_ids]].double()
        return (scores / scores.sum()).float()

    def refresh_probabilities(self, *, refresh_pool: bool = True) -> None:
        """Snapshot the sampling distribution from the current counters."""
        rates = self._failure_rates()
        all_bins = torch.arange(self.num_bins, dtype=torch.long, device=self.device)
        self._rates = rates
        self.bin_probabilities = self._bin_probabilities(all_bins, rates, self.motion_prior)
        motion_probabilities = torch.zeros(self.num_motions, dtype=torch.float32, device=self.device)
        motion_probabilities.scatter_add_(0, self.bin_motion_ids, self.bin_probabilities)
        self.motion_probabilities = motion_probabilities / motion_probabilities.sum()
        if refresh_pool:
            # The prior shapes only the pool draw; inside the pool bins use the plain distribution.
            self.pool_bin_probabilities = self._bin_probabilities(self.pool_bin_ids, rates)

    def resample_pool(self) -> None:
        """Draw a new active pool from the per-motion marginal (all motions if the corpus is small)."""
        if self.num_motions <= self.cfg.active_pool_size:
            pool = torch.arange(self.num_motions, dtype=torch.long, device=self.device)
        else:
            pool = torch.multinomial(self.motion_probabilities, self.cfg.active_pool_size, replacement=True)
        self.set_pool(pool)

    def set_pool(self, pool: torch.Tensor) -> None:
        """Make ``pool`` (motion ids, repeats allowed) the active pool."""
        pool = torch.as_tensor(pool, dtype=torch.long, device=self.device)
        self.pool_motion_ids = pool
        counts = self.bins_per_motion[pool]
        starts = self.bin_offsets[pool]
        slot = torch.repeat_interleave(torch.arange(pool.numel(), device=self.device), counts)
        within = torch.arange(int(counts.sum().item()), device=self.device) - (counts.cumsum(0) - counts)[slot]
        self.pool_bin_ids = starts[slot] + within
        self.pool_bin_probabilities = self._bin_probabilities(self.pool_bin_ids, self._rates)

    # ------------------------------------------------------------------------------------------
    # Sampling and bookkeeping
    # ------------------------------------------------------------------------------------------
    def sample(self, count: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(motion_ids, local_frames)`` for ``count`` resets."""
        drawn = torch.multinomial(self.pool_bin_probabilities, count, replacement=True)
        bins = self.pool_bin_ids[drawn]
        motion_ids = self.bin_motion_ids[bins]
        starts = self.bin_local_ids[bins] * self.cfg.bin_size_frames
        frames = starts + (torch.rand(count, device=self.device) * self.bin_frame_counts[bins]).floor().long()
        backoff = torch.randint(self.cfg.pre_failure_window_frames, (count,), device=self.device)
        return motion_ids, (frames - backoff).clamp_min(0)

    def record(self, motion_ids: torch.Tensor, local_frames: torch.Tensor, failed: torch.Tensor) -> None:
        """Credit one control step of exposure (and failures) to the bins the environments are in."""
        if motion_ids.numel() == 0:
            return
        motion_ids = motion_ids.long()
        frames = torch.minimum(local_frames.long().clamp_min(0), self.motion_lengths[motion_ids] - 1)
        bins = self.bin_offsets[motion_ids] + torch.div(frames, self.cfg.bin_size_frames, rounding_mode="floor")
        self.bin_exposures.index_add_(0, bins, self.bin_frame_counts[bins].reciprocal())
        self.bin_failures.index_add_(0, bins, failed.to(self.bin_failures.dtype))

    def step(self) -> None:
        """Advance the refresh / synchronization / pool-resample schedule by one environment step."""
        self.steps += 1
        cfg = self.cfg
        if self.steps % cfg.counter_sync_interval_steps == 0:
            self.synchronize()
        if self.steps % cfg.probability_refresh_interval_steps == 0:
            self.refresh_probabilities()
        if self.steps % cfg.pool_resample_interval_steps == 0:
            self.resample_pool()

    def synchronize(self) -> None:
        """Average the bin counters across ranks (no-op on a single rank)."""
        if not distributed.is_distributed():
            return
        packed = torch.cat((self.bin_exposures, self.bin_failures))
        torch.distributed.all_reduce(packed, op=torch.distributed.ReduceOp.SUM)
        packed /= distributed.world_size()
        self.bin_exposures.copy_(packed[: self.num_bins])
        self.bin_failures.copy_(packed[self.num_bins :])

    # ------------------------------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------------------------------
    def state_dict(self) -> dict[str, Any]:
        return {
            "motion_lengths": self.motion_lengths.cpu(),
            "bin_exposures": self.bin_exposures.cpu(),
            "bin_failures": self.bin_failures.cpu(),
            "steps": self.steps,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if not torch.equal(torch.as_tensor(state["motion_lengths"]).to(self.motion_lengths), self.motion_lengths):
            raise ValueError("adaptive sampler state was saved for a different motion set")
        self.bin_exposures.copy_(torch.as_tensor(state["bin_exposures"]))
        self.bin_failures.copy_(torch.as_tensor(state["bin_failures"]))
        self.steps = int(state["steps"])
        self.refresh_probabilities(refresh_pool=False)
        self.resample_pool()


__all__ = ["FailureAdaptiveSampler"]
