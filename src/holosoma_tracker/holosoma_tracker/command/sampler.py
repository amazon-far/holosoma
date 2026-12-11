"""Adaptive sampler over a whole motion corpus, drawing reset states from the clips loaded in the rank's pool.

Every clip is split into bins of ``bin_size_frames`` frames. Each bin counts visits (one per environment step spent
in it, normalized by the bin's frame count) and failures (episodes that terminated). Its failure rate is capped at
``failure_rate_max_over_mean`` times the mean rate, normalized over the bins considered and mixed with a uniform
distribution (``uniform_ratio``); a bin's score is that probability times its frame count over its clip's bin count,
so long clips are not favoured.

The corpus distribution (all bins) draws the clips of a pool; the pool distribution (bins of the loaded clips that
are still sampled) draws an environment's clip, bin and frame at reset. Both are snapshots, refreshed once per
training iteration. Counters live on every rank and are averaged across ranks every few hundred iterations.

An optional per-clip prior (``motion_prior``, see ``holosoma_tracker.command.oversample``) multiplies the bin scores of
the corpus distribution, so it shapes which clips enter a pool; within a pool, bins keep the unweighted distribution,
so the factor applies once.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.distributed as dist

from holosoma_tracker import distributed
from holosoma_tracker.command.two_layer import TwoLayerAdaptiveSampler

COUNTER_STATE_VERSION = 1


class CorpusPoolSampler(TwoLayerAdaptiveSampler):
    """Failure-adaptive bin sampler over the corpus, sampling resets from the loaded pool.

    Motion ids passed to and returned by the sampler are pool slots (positions in the loaded motion); the pool's
    ``loaded_global_motion_ids`` map them to corpus clip ids.
    """

    def __init__(
        self,
        corpus_lengths: torch.Tensor,
        *,
        catalog_fingerprint: int,
        device: str,
        env_fps: int,
        bin_size_frames: int,
        init_num_failures: float,
        pre_failure_window_frames: int,
        uniform_ratio: float,
        failure_rate_max_over_mean: float,
        motion_prior: torch.Tensor | None = None,
    ) -> None:
        lengths = torch.as_tensor(corpus_lengths, dtype=torch.long, device=device)
        if lengths.ndim != 1 or lengths.numel() == 0 or bool(torch.any(lengths <= 0)):
            raise ValueError("corpus_lengths must be a non-empty vector of positive frame counts")
        if motion_prior is not None:
            if tuple(motion_prior.shape) != tuple(lengths.shape):
                raise ValueError("motion_prior must hold one factor per corpus clip")
            if not bool(torch.all(torch.isfinite(motion_prior))) or bool(torch.any(motion_prior < 1.0)):
                raise ValueError("motion_prior factors must be finite and at least 1")
        self.corpus_motion_prior = None if motion_prior is None else motion_prior.to(device=device)
        """Per-clip factor of the corpus distribution, or None."""
        ends = lengths[:1].cumsum(0)
        super().__init__(
            motion_start_idx=torch.zeros(1, dtype=torch.long, device=device),
            motion_end_idx=ends,
            device=device,
            env_fps=env_fps,
            adaptive_uniform_ratio=uniform_ratio,
            failure_weighted=True,
            failure_rate_max_over_mean=failure_rate_max_over_mean,
            failure_counts_monotonic=True,
            motion_weighting="failure",
        )
        self.bin_size_frames = int(bin_size_frames)
        self.init_num_failures = float(init_num_failures)
        self.pre_failure_window_frames = int(pre_failure_window_frames)
        self.catalog_fingerprint = int(catalog_fingerprint)

        self.corpus_motion_lengths = lengths
        self.corpus_motion_count = int(lengths.numel())
        self.corpus_K_per_motion = torch.div(
            lengths + self.bin_size_frames - 1, self.bin_size_frames, rounding_mode="floor"
        )
        self.corpus_bin_offsets = torch.cat(
            (torch.zeros(1, dtype=torch.long, device=device), self.corpus_K_per_motion.cumsum(dim=0))
        )
        total_bins = int(self.corpus_bin_offsets[-1].item())
        self.corpus_bin_motion_ids = torch.repeat_interleave(
            torch.arange(self.corpus_motion_count, dtype=torch.long, device=device), self.corpus_K_per_motion
        )
        self.corpus_bin_ids = (
            torch.arange(total_bins, dtype=torch.long, device=device)
            - self.corpus_bin_offsets[self.corpus_bin_motion_ids]
        )
        bin_starts = self.corpus_bin_ids * self.bin_size_frames
        self.corpus_bin_frame_counts = torch.minimum(
            lengths[self.corpus_bin_motion_ids] - bin_starts, torch.full_like(bin_starts, self.bin_size_frames)
        ).float()
        self.corpus_bin_sequence_weights = (
            self.corpus_bin_frame_counts / self.corpus_K_per_motion[self.corpus_bin_motion_ids].float()
        )
        self.bin_failed_ema = torch.full((total_bins,), self.init_num_failures, dtype=torch.float32, device=device)
        self.bin_episode_ema = torch.full_like(self.bin_failed_ema, self.init_num_failures)
        self.motion_failed_ema = torch.full(
            (self.corpus_motion_count,), self.init_num_failures, dtype=torch.float32, device=device
        )
        self._range_violations = torch.zeros(2, dtype=torch.bool, device=device)
        self.refresh_probability_snapshot(refresh_active=False)

    # ------------------------------------------------------------------ pool

    def replace_loaded_pool(
        self,
        motion_start_idx: torch.Tensor,
        motion_end_idx: torch.Tensor,
        loaded_global_motion_ids: torch.Tensor,
        *,
        sampling_mask: torch.Tensor | None = None,
    ) -> None:
        """Install the loaded pool. ``sampling_mask`` keeps slots loaded but out of the reset distribution."""
        starts = torch.as_tensor(motion_start_idx, dtype=torch.long, device=self.device)
        ends = torch.as_tensor(motion_end_idx, dtype=torch.long, device=self.device)
        global_ids = torch.as_tensor(loaded_global_motion_ids, dtype=torch.long, device=self.device)
        if starts.ndim != 1 or starts.numel() == 0 or starts.shape != ends.shape or starts.shape != global_ids.shape:
            raise ValueError("pool boundaries and corpus ids must be matching non-empty vectors")
        if bool(torch.any(global_ids < 0)) or bool(torch.any(global_ids >= self.corpus_motion_count)):
            raise ValueError("the pool contains an out-of-range corpus clip id")
        loaded_lengths = ends - starts
        if not torch.equal(loaded_lengths, self.corpus_motion_lengths[global_ids]):
            raise ValueError("pool clip lengths do not match the corpus frame counts")
        mask = torch.ones_like(global_ids, dtype=torch.bool) if sampling_mask is None else sampling_mask.to(self.device)
        if mask.shape != global_ids.shape or not bool(mask.any()):
            raise ValueError("the sampling mask must match the pool and keep at least one slot")

        self.motion_start_idx = starts
        self.motion_end_idx = ends
        self.motion_lengths = loaded_lengths
        self.num_motions = int(global_ids.numel())
        self.loaded_global_motion_ids = global_ids
        self.K_per_motion = self.corpus_K_per_motion[global_ids]
        self.K_max = int(self.K_per_motion.max().item())
        self.bin_valid_mask = torch.arange(self.K_max, device=self.device).unsqueeze(0) < self.K_per_motion.unsqueeze(1)

        slots = torch.arange(global_ids.numel(), dtype=torch.long, device=self.device)[mask]
        sampled = global_ids[mask]
        counts = self.corpus_K_per_motion[sampled]
        firsts = torch.repeat_interleave(self.corpus_bin_offsets[sampled], counts)
        run_starts = torch.repeat_interleave(counts.cumsum(0) - counts, counts)
        self.active_corpus_bin_ids = firsts + torch.arange(int(counts.sum()), device=self.device) - run_starts
        self.active_loaded_motion_ids = torch.repeat_interleave(slots, counts)
        self._active_bin_probabilities = self._bin_probabilities(self.active_corpus_bin_ids, self._rate_snapshot)

    # ------------------------------------------------------------------ distributions

    def _validated_rates(self) -> torch.Tensor:
        rates = self.bin_failed_ema.double() / self.bin_episode_ema.double()
        if not bool(torch.all(torch.isfinite(rates))) or bool(torch.any(rates < 0.0)):
            raise FloatingPointError("the adaptive sampler counters produced invalid failure rates")
        return rates

    def _bin_probabilities(
        self, corpus_bin_ids: torch.Tensor, rates: torch.Tensor, motion_prior: torch.Tensor | None = None
    ) -> torch.Tensor:
        selected = rates[corpus_bin_ids]
        clipped = torch.minimum(selected, selected.mean() * self.failure_rate_max_over_mean)
        failure_mass = clipped.sum()
        if not bool(torch.isfinite(failure_mass)) or not bool(failure_mass > 0.0):
            raise FloatingPointError("the adaptive sampler has no failure mass")
        uniform = torch.full_like(clipped, 1.0 / clipped.numel())
        mixed = clipped / failure_mass * (1.0 - self.adaptive_uniform_ratio) + uniform * self.adaptive_uniform_ratio
        scores = mixed * self.corpus_bin_sequence_weights[corpus_bin_ids].double()
        if motion_prior is not None:
            scores = scores * motion_prior[self.corpus_bin_motion_ids[corpus_bin_ids]].double()
        return (scores / scores.sum()).float()

    def refresh_probability_snapshot(self, *, refresh_active: bool = True) -> None:
        """Recompute the corpus and pool distributions from the current counters."""
        self._rate_snapshot = self._validated_rates()
        all_bins = torch.arange(self.bin_failed_ema.numel(), dtype=torch.long, device=self.device)
        corpus_bins = self._bin_probabilities(all_bins, self._rate_snapshot, self.corpus_motion_prior)
        motion = torch.zeros(self.corpus_motion_count, dtype=torch.float32, device=self.device)
        motion.scatter_add_(0, self.corpus_bin_motion_ids, corpus_bins)
        self._corpus_motion_probabilities = motion / motion.sum()
        if refresh_active:
            self._active_bin_probabilities = self._bin_probabilities(self.active_corpus_bin_ids, self._rate_snapshot)

    def corpus_motion_probabilities(self) -> torch.Tensor:
        """Probability of each corpus clip under the current snapshot."""
        return self._corpus_motion_probabilities

    @property
    def motion_sampling_probabilities(self) -> torch.Tensor:
        return self._corpus_motion_probabilities[self.loaded_global_motion_ids]

    def draw_clips(self, count: int) -> torch.Tensor:
        """``count`` corpus clip ids drawn with replacement from the corpus distribution."""
        return torch.multinomial(self._corpus_motion_probabilities, count, replacement=True)

    def initial_clip_probabilities(self) -> torch.Tensor:
        """Distribution of the first pool of a run. With a prior: each clip's frame count over its bin count times its
        factor, normalized; without one, the corpus distribution."""
        if self.corpus_motion_prior is None:
            return self._corpus_motion_probabilities
        scores = self.corpus_motion_lengths.float() / self.corpus_K_per_motion.float()
        probabilities = scores / scores.sum() * self.corpus_motion_prior
        return probabilities / probabilities.sum()

    def draw_initial_clips(self, count: int) -> torch.Tensor:
        """``count`` corpus clip ids of a run's first pool, drawn with replacement (``initial_clip_probabilities``)."""
        return torch.multinomial(self.initial_clip_probabilities(), count, replacement=True)

    # ------------------------------------------------------------------ sampling and credit

    def sample(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Pool slots and phases of ``n`` resets: a bin from the pool distribution, a uniform frame in the bin, moved
        back by up to ``pre_failure_window_frames`` frames. The phase maps back to the exact frame."""
        drawn = torch.multinomial(self._active_bin_probabilities, int(n), replacement=True)
        corpus_bins = self.active_corpus_bin_ids[drawn]
        slots = self.active_loaded_motion_ids[drawn]
        bin_starts = self.corpus_bin_ids[corpus_bins] * self.bin_size_frames
        bin_lengths = self.corpus_bin_frame_counts[corpus_bins].long()
        local_steps = bin_starts + (torch.rand(int(n), device=self.device) * bin_lengths).floor().long()
        offsets = torch.randint(self.pre_failure_window_frames, (int(n),), device=self.device)
        local_steps = (local_steps - offsets).clamp_min(0)
        phase = (local_steps.float() + 0.5) / self.motion_lengths[slots].clamp_min(1).float()
        return slots, phase.clamp(0.0, 1.0 - 1.0e-6)

    def update_step_exposure_and_failures(
        self, motion_ids: torch.Tensor, local_steps: torch.Tensor, failed_mask: torch.Tensor
    ) -> None:
        """One environment step: a visit to each environment's current bin, and a failure where ``failed_mask``."""
        if motion_ids.numel() == 0:
            return
        slots = motion_ids.to(device=self.device, dtype=torch.long)
        steps = local_steps.to(device=self.device, dtype=torch.long)
        # Range errors accumulate on device and are raised at the next counter read, without a per-step host sync;
        # the clamps keep the gathers in range until then.
        slot_errors = (slots < 0) | (slots >= self.num_motions)
        global_ids = self.loaded_global_motion_ids[slots.clamp(0, self.num_motions - 1)]
        lengths = self.corpus_motion_lengths[global_ids]
        step_errors = (steps < 0) | (steps >= lengths)
        self._range_violations |= torch.stack((slot_errors.any(), step_errors.any()))
        steps = torch.minimum(steps.clamp_min(0), lengths - 1)
        bins = torch.minimum(steps // self.bin_size_frames, self.corpus_K_per_motion[global_ids] - 1)
        flat = self.corpus_bin_offsets[global_ids] + bins
        self.bin_episode_ema.index_add_(0, flat, self.corpus_bin_frame_counts[flat].reciprocal())
        failures = failed_mask.to(device=self.device, dtype=self.bin_failed_ema.dtype)
        self.bin_failed_ema.index_add_(0, flat, failures)
        self.motion_failed_ema.index_add_(0, global_ids, failures)

    def update_episodes_and_failures(
        self, reset_motion_ids: torch.Tensor, reset_local_t: torch.Tensor, failed_mask: torch.Tensor
    ) -> None:
        """Counters advance per environment step (``update_step_exposure_and_failures``), not per episode."""

    def raise_range_violations(self) -> None:
        slot_error, step_error = self._range_violations.tolist()
        if slot_error:
            raise ValueError("the sampler was credited an out-of-range pool slot")
        if step_error:
            raise ValueError("the sampler was credited a frame outside its clip")

    def synchronize_counters(self) -> None:
        """Average the visit and failure counters of every bin across ranks (gathered in rank order, so every rank
        computes the same mean bit for bit)."""
        error: Exception | None = None
        try:
            self.raise_range_violations()
        except ValueError as caught:
            error = caught
        distributed.raise_collective_error(error, self.device, "Adaptive sampler credit")
        if not distributed.is_distributed():
            return
        local = torch.cat((self.bin_episode_ema, self.bin_failed_ema))
        gathered = [torch.empty_like(local) for _ in range(distributed.world_size())]
        dist.all_gather(gathered, local)
        packed = torch.stack(gathered).mean(dim=0)
        count = self.bin_episode_ema.numel()
        self.bin_episode_ema.copy_(packed[:count])
        self.bin_failed_ema.copy_(packed[count:])

    def reset(self) -> None:
        """Restart every counter from its pseudo-count."""
        self.bin_failed_ema.fill_(self.init_num_failures)
        self.bin_episode_ema.fill_(self.init_num_failures)
        self.motion_failed_ema.fill_(self.init_num_failures)
        self.refresh_probability_snapshot()

    # ------------------------------------------------------------------ checkpoints and logs

    def counter_state(self) -> dict[str, Any]:
        self.raise_range_violations()
        return {
            "version": COUNTER_STATE_VERSION,
            "catalog_fingerprint": self.catalog_fingerprint,
            "corpus_motion_lengths": self.corpus_motion_lengths.detach().cpu().clone(),
            "bin_episode_counts": self.bin_episode_ema.detach().cpu().clone(),
            "bin_failure_counts": self.bin_failed_ema.detach().cpu().clone(),
            "motion_failure_counts": self.motion_failed_ema.detach().cpu().clone(),
        }

    def load_counter_state(self, state: dict[str, Any]) -> None:
        if int(state.get("version", 0)) != COUNTER_STATE_VERSION:
            raise RuntimeError("unsupported adaptive sampler checkpoint version")
        if int(state.get("catalog_fingerprint", -1)) != self.catalog_fingerprint:
            raise RuntimeError("the checkpointed sampler counters belong to a different motion catalog")
        lengths = torch.as_tensor(state["corpus_motion_lengths"], dtype=torch.long, device=self.device)
        if not torch.equal(lengths, self.corpus_motion_lengths):
            raise RuntimeError("the checkpointed sampler counters belong to clips of different lengths")
        targets = {
            "bin_episode_counts": self.bin_episode_ema,
            "bin_failure_counts": self.bin_failed_ema,
            "motion_failure_counts": self.motion_failed_ema,
        }
        loaded = {}
        for key, target in targets.items():
            value = torch.as_tensor(state[key], dtype=target.dtype, device=self.device)
            if value.shape != target.shape or not bool(torch.all(torch.isfinite(value))) or bool(torch.any(value < 0)):
                raise RuntimeError(f"the checkpointed sampler {key} are invalid")
            loaded[key] = value
        for key, target in targets.items():
            target.copy_(loaded[key])
        self.refresh_probability_snapshot()

    def get_stats(self) -> None:
        probabilities = self._corpus_motion_probabilities
        entropy = -(probabilities * (probabilities + 1.0e-12).log()).sum()
        top_probability, top_id = probabilities.max(dim=0)
        self.metrics.update(
            {
                "motion_sampling_entropy": entropy / math.log(max(self.corpus_motion_count, 2)),
                "motion_sampling_top1_prob": top_probability,
                "motion_sampling_top1_id": top_id.float() / max(self.corpus_motion_count, 1),
                "motion_phase_avg_entropy": torch.zeros((), device=self.device),
            }
        )


__all__ = ["COUNTER_STATE_VERSION", "CorpusPoolSampler"]
