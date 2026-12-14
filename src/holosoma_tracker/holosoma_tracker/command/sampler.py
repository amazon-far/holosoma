"""Failure-adaptive reset sampler over a motion corpus, used by both tracker motion commands.

Every clip is split into bins of ``bin_size_frames`` frames. Each bin counts exposure (one per environment step spent
in it, normalized by the bin's frame count) and failures (episodes that terminated); both start at ``initial_count``.
A bin's failure rate is capped at ``failure_rate_max_over_mean`` times the mean rate, normalized over the bins
considered and mixed with a uniform distribution (``uniform_ratio``); its score is that probability times its frame
count over its clip's bin count, so long clips are not favoured.

The corpus distribution (all bins) draws the clips of a pool; the pool distribution (the bins of the pool's sampled
entries) draws an environment's pool entry, bin and frame at reset, moved back by up to ``pre_failure_window_frames``
frames so that the policy practises the lead-up to a failure. Both are snapshots, refreshed by ``refresh``. An optional
per-clip prior (``motion_prior``, see ``holosoma_tracker.command.oversample``) multiplies the bin scores of the corpus
distribution, so it shapes which clips enter a pool; within a pool, bins keep the unweighted distribution.

The commands own the schedule: when to refresh, to average the counters across ranks and to turn the pool over
(``GlobalMotionCommand`` redraws the whole pool, ``TrackerMotionCommand`` rolls it with ``RollingMotionPool``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import torch

from holosoma_tracker import distributed
from holosoma_tracker.command.config import FailureAdaptiveSamplerConfig


class FailureAdaptiveSampler:
    """Per-clip, per-bin failure-adaptive sampler over the clips of a corpus (``motion_lengths[i]`` is clip ``i``)."""

    def __init__(
        self,
        motion_lengths: torch.Tensor,
        *,
        bin_size_frames: int,
        uniform_ratio: float,
        failure_rate_max_over_mean: float,
        initial_count: float,
        pre_failure_window_frames: int,
        device: str | torch.device,
        motion_prior: torch.Tensor | None = None,
    ) -> None:
        lengths = torch.as_tensor(motion_lengths, dtype=torch.long, device=device)
        if lengths.ndim != 1 or lengths.numel() == 0 or bool(torch.any(lengths <= 0)):
            raise ValueError("motion lengths must be a non-empty vector of positive frame counts")
        if motion_prior is not None:
            motion_prior = torch.as_tensor(motion_prior, dtype=torch.float32, device=device)
            if motion_prior.shape != lengths.shape:
                raise ValueError("motion_prior must hold one factor per clip")
            if not bool(torch.all(torch.isfinite(motion_prior))) or bool(torch.any(motion_prior < 0.0)):
                raise ValueError("motion_prior factors must be finite and non-negative")
        self.device = device
        self.motion_lengths = lengths
        self.num_motions = int(lengths.numel())
        self.bin_size_frames = int(bin_size_frames)
        self.uniform_ratio = float(uniform_ratio)
        self.failure_rate_max_over_mean = float(failure_rate_max_over_mean)
        self.initial_count = float(initial_count)
        self.pre_failure_window_frames = int(pre_failure_window_frames)
        self.motion_prior = motion_prior

        # Flat bin layout over all clips.
        bin_size = self.bin_size_frames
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

        self.bin_failures = torch.full((self.num_bins,), self.initial_count, dtype=torch.float32, device=device)
        self.bin_exposures = torch.full_like(self.bin_failures, self.initial_count)
        self.motion_failures = torch.full((self.num_motions,), self.initial_count, dtype=torch.float32, device=device)
        """Failures per clip; checkpointed, not sampled from."""
        self._frame_errors = torch.zeros((), dtype=torch.bool, device=device)

        self.pool_clip_ids: torch.Tensor | None = None
        self.refresh()

    # ------------------------------------------------------------------ distributions

    def failure_rates(self) -> torch.Tensor:
        rates = self.bin_failures.double() / self.bin_exposures.double()
        if not bool(torch.all(torch.isfinite(rates))) or bool(torch.any(rates < 0.0)):
            raise FloatingPointError("the adaptive sampler counters produced invalid failure rates")
        return rates

    def _bin_probabilities(
        self, bin_ids: torch.Tensor, rates: torch.Tensor, motion_prior: torch.Tensor | None = None
    ) -> torch.Tensor:
        selected = rates[bin_ids]
        clipped = torch.minimum(selected, selected.mean() * self.failure_rate_max_over_mean)
        failure_mass = clipped.sum()
        if not bool(torch.isfinite(failure_mass)) or not bool(failure_mass > 0.0):
            raise FloatingPointError("the adaptive sampler has no failure mass")
        uniform = torch.full_like(clipped, 1.0 / clipped.numel())
        ratio = self.uniform_ratio
        scores = (clipped / failure_mass * (1.0 - ratio) + uniform * ratio) * self.bin_sequence_weights[
            bin_ids
        ].double()
        if motion_prior is not None:
            scores = scores * motion_prior[self.bin_motion_ids[bin_ids]].double()
        return (scores / scores.sum()).float()

    def refresh(self) -> None:
        """Snapshot the corpus distribution (and the pool distribution, once a pool is set) from the counters."""
        self._rates = self.failure_rates()
        all_bins = torch.arange(self.num_bins, dtype=torch.long, device=self.device)
        self.bin_probabilities = self._bin_probabilities(all_bins, self._rates, self.motion_prior)
        motion_probabilities = torch.zeros(self.num_motions, dtype=torch.float32, device=self.device)
        motion_probabilities.scatter_add_(0, self.bin_motion_ids, self.bin_probabilities)
        self.motion_probabilities = motion_probabilities / motion_probabilities.sum()
        if self.pool_clip_ids is not None:
            self.pool_bin_probabilities = self._bin_probabilities(self.pool_bin_ids, self._rates)

    def initial_clip_probabilities(self) -> torch.Tensor:
        """Distribution of the first pool of a run that starts from fresh counters: with a prior, each clip's frame
        count over its bin count times its factor, normalized; without one, the corpus distribution."""
        if self.motion_prior is None:
            return self.motion_probabilities
        scores = self.motion_lengths.float() / self.bins_per_motion.float()
        probabilities = scores / scores.sum() * self.motion_prior
        return probabilities / probabilities.sum()

    @classmethod
    def from_config(
        cls,
        config: FailureAdaptiveSamplerConfig,
        motion_lengths: torch.Tensor,
        *,
        device: str | torch.device,
        motion_prior: torch.Tensor | None = None,
    ) -> FailureAdaptiveSampler:
        return cls(
            motion_lengths,
            bin_size_frames=config.bin_size_frames,
            uniform_ratio=config.uniform_ratio,
            failure_rate_max_over_mean=config.failure_rate_max_over_mean,
            initial_count=config.initial_count,
            pre_failure_window_frames=config.pre_failure_window_frames,
            device=device,
            motion_prior=motion_prior,
        )

    def draw_pool(self, size: int, probabilities: torch.Tensor | None = None) -> torch.Tensor:
        """A pool of ``size`` clips: every clip if the corpus has no more, else ``draw_clips(size, probabilities)``."""
        if self.num_motions <= size:
            return torch.arange(self.num_motions, dtype=torch.long, device=self.device)
        return self.draw_clips(size, probabilities)

    def draw_clips(self, count: int, probabilities: torch.Tensor | None = None) -> torch.Tensor:
        """``count`` clip ids drawn with replacement from ``probabilities`` (default: the corpus distribution)."""
        return torch.multinomial(
            self.motion_probabilities if probabilities is None else probabilities, count, replacement=True
        )

    # ------------------------------------------------------------------ pool

    def set_pool(self, clip_ids: torch.Tensor, sampling_mask: torch.Tensor | None = None) -> None:
        """Make ``clip_ids`` (repeats allowed) the pool; resets draw from the entries ``sampling_mask`` keeps."""
        clip_ids = torch.as_tensor(clip_ids, dtype=torch.long, device=self.device)
        if clip_ids.ndim != 1 or clip_ids.numel() == 0:
            raise ValueError("the pool must be a non-empty vector of clip ids")
        if bool(torch.any(clip_ids < 0)) or bool(torch.any(clip_ids >= self.num_motions)):
            raise ValueError("the pool contains an out-of-range clip id")
        entries = torch.arange(clip_ids.numel(), dtype=torch.long, device=self.device)
        if sampling_mask is not None:
            sampling_mask = sampling_mask.to(device=self.device, dtype=torch.bool)
            if sampling_mask.shape != clip_ids.shape or not bool(sampling_mask.any()):
                raise ValueError("the sampling mask must match the pool and keep at least one entry")
            entries = entries[sampling_mask]
        sampled = clip_ids[entries]
        counts = self.bins_per_motion[sampled]
        within = torch.arange(int(counts.sum().item()), device=self.device)
        within = within - torch.repeat_interleave(counts.cumsum(0) - counts, counts)
        self.pool_clip_ids = clip_ids
        self.pool_bin_ids = torch.repeat_interleave(self.bin_offsets[sampled], counts) + within
        self.pool_bin_entries = torch.repeat_interleave(entries, counts)
        self.pool_bin_probabilities = self._bin_probabilities(self.pool_bin_ids, self._rates)

    # ------------------------------------------------------------------ sampling and credit

    def sample(self, count: int) -> tuple[torch.Tensor, torch.Tensor]:
        """``(pool entries, local frames)`` of ``count`` resets: a bin from the pool distribution, a uniform frame in
        the bin, moved back by ``U{0, ..., pre_failure_window_frames - 1}`` frames (not before the clip's start)."""
        drawn = torch.multinomial(self.pool_bin_probabilities, count, replacement=True)
        bins = self.pool_bin_ids[drawn]
        starts = self.bin_local_ids[bins] * self.bin_size_frames
        frames = starts + (torch.rand(count, device=self.device) * self.bin_frame_counts[bins]).floor().long()
        backoff = torch.randint(self.pre_failure_window_frames, (count,), device=self.device)
        return self.pool_bin_entries[drawn], (frames - backoff).clamp_min(0)

    def record(self, clip_ids: torch.Tensor, local_frames: torch.Tensor, failed: torch.Tensor) -> None:
        """Credit one control step of exposure, and the ``failed`` environments' failures, to the bins the
        environments are in. A frame outside its clip is clamped into it and raised by ``raise_range_errors``."""
        if clip_ids.numel() == 0:
            return
        clip_ids = clip_ids.to(device=self.device, dtype=torch.long)
        frames = local_frames.to(device=self.device, dtype=torch.long)
        lengths = self.motion_lengths[clip_ids]
        # Accumulated on the device and raised at the next counter read, without a per-step host sync.
        self._frame_errors |= ((frames < 0) | (frames >= lengths)).any()
        frames = torch.minimum(frames.clamp_min(0), lengths - 1)
        bins = self.bin_offsets[clip_ids] + torch.div(frames, self.bin_size_frames, rounding_mode="floor")
        self.bin_exposures.index_add_(0, bins, self.bin_frame_counts[bins].reciprocal())
        failures = failed.to(device=self.device, dtype=self.bin_failures.dtype)
        self.bin_failures.index_add_(0, bins, failures)
        self.motion_failures.index_add_(0, clip_ids, failures)

    def raise_range_errors(self) -> None:
        if bool(self._frame_errors):
            raise ValueError("the sampler was credited a frame outside its clip")

    def synchronize(self) -> None:
        """Average the bin counters across ranks (no-op on a single rank)."""
        if not distributed.is_distributed():
            return
        packed = distributed.mean_across_ranks(torch.cat((self.bin_exposures, self.bin_failures)))
        self.bin_exposures.copy_(packed[: self.num_bins])
        self.bin_failures.copy_(packed[self.num_bins :])

    def state_dict(self) -> dict[str, torch.Tensor]:
        """The clip lengths and the counters, on the CPU."""
        return {
            name: getattr(self, name).detach().cpu().clone()
            for name in ("motion_lengths", "bin_exposures", "bin_failures", "motion_failures")
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore the counters of a ``state_dict`` of clips of the same lengths (validated), then refresh the
        distributions."""
        lengths = torch.as_tensor(state["motion_lengths"], dtype=torch.long, device=self.device)
        if not torch.equal(lengths, self.motion_lengths):
            raise RuntimeError("the checkpointed sampler counters belong to clips of different lengths")
        targets = {
            "exposure": (self.bin_exposures, state["bin_exposures"]),
            "failure": (self.bin_failures, state["bin_failures"]),
            "clip failure": (self.motion_failures, state["motion_failures"]),
        }
        loaded = {}
        for name, (target, raw) in targets.items():
            value = torch.as_tensor(raw, dtype=target.dtype, device=self.device)
            if value.shape != target.shape or not bool(torch.all(torch.isfinite(value))) or bool(torch.any(value < 0)):
                raise RuntimeError(f"the checkpointed sampler {name} counts are invalid")
            loaded[name] = value
        for name, (target, _value) in targets.items():
            target.copy_(loaded[name])
        self.refresh()

    def stats(self) -> dict[str, torch.Tensor]:
        """Normalized entropy, top probability and top clip (as a fraction of the corpus) of the corpus distribution."""
        probabilities = self.motion_probabilities
        entropy = -(probabilities * (probabilities + 1.0e-12).log()).sum()
        top_probability, top_id = probabilities.max(dim=0)
        return {
            "motion_sampling_entropy": entropy / math.log(max(self.num_motions, 2)),
            "motion_sampling_top1_prob": top_probability,
            "motion_sampling_top1_id": top_id.float() / max(self.num_motions, 1),
        }


__all__ = ["FailureAdaptiveSampler"]
