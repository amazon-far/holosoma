"""Two-layer failure-adaptive reset sampler: a motion id, then a phase bin within that motion.

The base of ``holosoma_tracker.command.sampler.CorpusPoolSampler``; ``TrackerMotionCommandBase`` draws resets from it
when ``adaptive_phase_per_motion`` is set.
"""

from __future__ import annotations

import numpy as np
import torch


class TwoLayerAdaptiveSampler:
    """Sample a motion id, then an adaptive phase bin within that motion."""

    def __init__(
        self,
        motion_start_idx: torch.Tensor,
        motion_end_idx: torch.Tensor,
        device: str,
        env_fps: int,
        adaptive_lambda: float = 0.8,
        adaptive_uniform_ratio: float = 0.1,
        adaptive_alpha: float = 0.001,
        failure_weighted: bool = False,
        failure_rate_max_over_mean: float = 200.0,
        failure_counts_monotonic: bool = False,
        motion_weighting: str = "failure",
    ):
        if env_fps < 1:
            raise ValueError("env_fps must be at least 1")
        if adaptive_lambda < 0:
            raise ValueError("adaptive_lambda must be non-negative")
        if not 0.0 <= adaptive_uniform_ratio <= 1.0:
            raise ValueError("adaptive_uniform_ratio must be in [0, 1]")
        if not 0.0 <= adaptive_alpha <= 1.0:
            raise ValueError("adaptive_alpha must be in [0, 1]")
        if not np.isfinite(failure_rate_max_over_mean) or failure_rate_max_over_mean <= 0:
            raise ValueError("failure_rate_max_over_mean must be finite and positive")
        if motion_weighting not in {"uniform", "failure"}:
            raise ValueError(f"motion_weighting must be 'uniform' or 'failure', got {motion_weighting!r}")
        if failure_weighted and motion_weighting != "failure":
            raise ValueError("failure_weighted=True requires motion_weighting='failure'")

        self.device = device
        self.env_fps = env_fps
        self.adaptive_alpha = adaptive_alpha
        self.adaptive_uniform_ratio = adaptive_uniform_ratio
        self.adaptive_lambda = adaptive_lambda
        self.motion_weighting = motion_weighting
        self.failure_weighted = bool(failure_weighted)
        self.failure_rate_max_over_mean = float(failure_rate_max_over_mean)
        self.failure_counts_monotonic = bool(failure_counts_monotonic)
        if self.failure_counts_monotonic and not self.failure_weighted:
            raise ValueError(
                "failure_counts_monotonic=True requires failure_weighted=True. "
                "It only affects the per-bin failure-rate sampler."
            )

        self.motion_start_idx = motion_start_idx.to(device).long()
        self.motion_end_idx = motion_end_idx.to(device).long()
        if self.motion_start_idx.ndim != 1 or self.motion_end_idx.ndim != 1:
            raise ValueError("motion_start_idx and motion_end_idx must be one-dimensional")
        if self.motion_start_idx.numel() == 0 or self.motion_start_idx.shape != self.motion_end_idx.shape:
            raise ValueError("motion_start_idx and motion_end_idx must be non-empty and have matching shapes")
        if int(self.motion_start_idx[0]) != 0:
            raise ValueError("The first motion must start at frame 0")
        if bool(torch.any(self.motion_end_idx <= self.motion_start_idx)):
            raise ValueError("Each motion must contain at least one frame")
        if self.motion_start_idx.numel() > 1 and not torch.equal(
            self.motion_start_idx[1:],
            self.motion_end_idx[:-1],
        ):
            raise ValueError("Motion ranges must be contiguous and non-overlapping")

        self.num_motions = int(self.motion_start_idx.numel())
        self.motion_lengths = self.motion_end_idx - self.motion_start_idx
        requested_bins = (self.motion_lengths // self.env_fps + 1).long()
        self.K_per_motion = torch.minimum(requested_bins, self.motion_lengths)
        self.K_max = int(self.K_per_motion.max().item())

        self.motion_failed_ema = torch.ones(self.num_motions, dtype=torch.float, device=device)

        valid_mask = torch.arange(self.K_max, device=device).unsqueeze(0) < self.K_per_motion.unsqueeze(
            1
        )  # (num_motions, K_max), bool
        self.bin_valid_mask = valid_mask
        self.bin_failed_ema = valid_mask.float().clone()

        if self.failure_weighted:
            self.bin_episode_ema = valid_mask.float().clone()

        self.metrics: dict[str, torch.Tensor] = {}

    def reset(self) -> None:
        """Reset adaptive statistics to uniform pseudo-counts."""
        self.motion_failed_ema.fill_(1.0)
        self.bin_failed_ema.copy_(self.bin_valid_mask)
        if self.failure_weighted:
            self.bin_episode_ema.copy_(self.bin_valid_mask)

    def update_episodes_and_failures(
        self,
        reset_motion_ids: torch.Tensor,
        reset_local_t: torch.Tensor,
        failed_mask: torch.Tensor,
    ) -> None:
        """Inject reset-time episode + failure events into both layer EMAs.

        Credit both the episode counter and the failure counter at the
        end timestep bin. All
        reset envs (failed or timed-out) bump the episode counter; only the
        failed-mask subset bumps the failure counter. This keeps the per-bin
        rate ``failed/episode`` properly aligned: numerator and denominator
        index the same bin.

        Decay is not applied here; it runs every environment step inside
        ``MotionCommand.step()``, as for the whole-motion ``AdaptiveTimestepsSampler``.
        This method only adds the alpha-weighted instantaneous count.

        Args:
            reset_motion_ids: (n_reset,) clip index for every reset env.
            reset_local_t: (n_reset,) frame within that clip at reset time
                (i.e., time_step - motion_start_idx).
            failed_mask: (n_reset,) bool, True for reset envs that terminated
                due to failure (vs timeout / episode-length limit).
        """
        if reset_motion_ids.numel() == 0:
            return
        if reset_motion_ids.shape != reset_local_t.shape or reset_motion_ids.shape != failed_mask.shape:
            raise ValueError("reset_motion_ids, reset_local_t, and failed_mask must have matching shapes")
        if bool(torch.any(reset_motion_ids < 0)) or bool(torch.any(reset_motion_ids >= self.num_motions)):
            raise ValueError("reset_motion_ids contains an out-of-range motion id")

        # Per-(motion, bin_within_motion) bin index for each reset env.
        K_per_reset = self.K_per_motion[reset_motion_ids]
        len_per_reset = self.motion_lengths[reset_motion_ids]
        reset_bins = torch.minimum(
            (reset_local_t.long() * K_per_reset) // len_per_reset.clamp(min=1),
            K_per_reset - 1,
        )
        reset_flat_idx = reset_motion_ids * self.K_max + reset_bins
        reset_inc = (
            torch.bincount(reset_flat_idx, minlength=self.num_motions * self.K_max)
            .float()
            .view(self.num_motions, self.K_max)
            * self.bin_valid_mask.float()
        )

        if self.failure_weighted:
            if self.failure_counts_monotonic:
                self.bin_episode_ema += reset_inc
            else:
                self.bin_episode_ema += self.adaptive_alpha * reset_inc

        # Failure-only updates (subset of reset envs).
        failed_motion_ids = reset_motion_ids[failed_mask]
        if failed_motion_ids.numel() == 0:
            return

        layer1_inc = torch.bincount(failed_motion_ids, minlength=self.num_motions).float()
        if self.failure_weighted and self.failure_counts_monotonic:
            self.motion_failed_ema += layer1_inc
        else:
            self.motion_failed_ema += self.adaptive_alpha * layer1_inc

        # Layer 2: per-(motion, bin) failure count, restricted to failed envs.
        failed_flat_idx = reset_flat_idx[failed_mask]
        layer2_inc = (
            torch.bincount(failed_flat_idx, minlength=self.num_motions * self.K_max)
            .float()
            .view(self.num_motions, self.K_max)
            * self.bin_valid_mask.float()
        )
        if self.failure_weighted and self.failure_counts_monotonic:
            self.bin_failed_ema += layer2_inc
        else:
            self.bin_failed_ema += self.adaptive_alpha * layer2_inc

    @property
    def motion_sampling_probabilities(self) -> torch.Tensor:
        """Per-motion-id sampling distribution.

        Uniform mode ignores failure history. Failure mode uses either per-motion
        failure counts or the sum of capped per-bin failure rates.
        """
        n = self.num_motions
        uniform_p = torch.full((n,), 1.0 / n, device=self.device)
        r = float(self.adaptive_uniform_ratio)

        if self.motion_weighting == "uniform":
            return uniform_p
        if self.failure_weighted:
            valid = self.bin_valid_mask.float()
            per_bin_rate = self.bin_failed_ema / self.bin_episode_ema.clamp(min=1e-6)
            per_bin_rate *= valid

            max_over_mean = self.failure_rate_max_over_mean
            valid_total = valid.sum().clamp(min=1.0)
            mean_rate = per_bin_rate.sum() / valid_total
            rate_cap = mean_rate.clamp(min=1e-12) * max_over_mean
            per_bin_rate_clipped = per_bin_rate.clamp(max=rate_cap) * valid

            per_motion_rate = per_bin_rate_clipped.sum(dim=1)
            failure_mass = per_motion_rate.sum()
            failure_p = per_motion_rate / failure_mass.clamp(min=1e-12)
            failure_p = torch.where(failure_mass > 0, failure_p, uniform_p)
        else:
            ema = self.motion_failed_ema
            failure_mass = ema.sum()
            failure_p = ema / failure_mass.clamp(min=1e-12)
            failure_p = torch.where(failure_mass > 0, failure_p, uniform_p)

        return (1.0 - r) * failure_p + r * uniform_p

    def per_motion_phase_distribution(self, motion_ids: torch.Tensor) -> torch.Tensor:
        """Return (n, K_max) phase-bin distribution conditioned on each env's chosen motion_id.

        Mixture form: (1 - r) * (bin_ema-normalized over valid bins) + r * uniform_over_valid_bins.
        Masked (invalid) bins receive zero probability via valid_mask multiply at the end.
        """
        if self.failure_weighted:
            bin_scores = self.bin_failed_ema / self.bin_episode_ema.clamp(min=1e-6)
        else:
            bin_scores = self.bin_failed_ema
        bin_ema = bin_scores[motion_ids]  # (n, K_max)
        valid = self.bin_valid_mask[motion_ids].float()  # (n, K_max), 0/1
        per_env_valid_count = valid.sum(dim=1, keepdim=True).clamp(min=1.0)  # (n, 1)
        # Failure-driven part, normalized over valid bins.
        masked_ema = bin_ema * valid
        masked_sum = masked_ema.sum(dim=1, keepdim=True)
        failure_p = masked_ema / masked_sum.clamp(min=1e-12)  # (n, K_max), zeros on invalid bins
        # Uniform-over-valid-bins part.
        uniform_p = valid / per_env_valid_count
        failure_p = torch.where(masked_sum > 0, failure_p, uniform_p)
        r = float(self.adaptive_uniform_ratio)
        return (1.0 - r) * failure_p + r * uniform_p

    def sample(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (motion_ids, phase) jointly sampled from the two-layer distribution.

        phase is in [0, 1) and is relative to the selected motion.
        """
        # Layer 1: motion ids
        motion_probs = self.motion_sampling_probabilities
        motion_ids = torch.multinomial(motion_probs, n, replacement=True)

        # Layer 2: phase, conditioned on motion_ids
        phase_probs = self.per_motion_phase_distribution(motion_ids)  # (n, K_max)
        sampled_bins = torch.multinomial(phase_probs, 1, replacement=True).squeeze(1)  # (n,)
        # Each motion has its own K_i; clamp sampled_bins (already in [0, K_max-1] but
        # could exceed K_per_motion - 1 if floor produced an invalid hit).
        K_per_env = self.K_per_motion[motion_ids]
        sampled_bins = torch.minimum(sampled_bins, K_per_env - 1)
        phase = (sampled_bins.float() + torch.rand(n, device=self.device)) / K_per_env.float()
        phase = phase.clamp(0.0, 1.0 - 1e-6)
        return motion_ids, phase

    def get_stats(self) -> None:
        # Layer 1 entropy.
        p = self.motion_sampling_probabilities
        H = -(p * (p + 1e-12).log()).sum()
        H_norm_motion = H / np.log(max(self.num_motions, 2))
        # Layer 1 top-1.
        p_max, idx_max = p.max(dim=0)
        # Layer 2: average entropy across motions of their per-motion bin distribution.
        all_motion_ids = torch.arange(self.num_motions, device=self.device)
        bin_p = self.per_motion_phase_distribution(all_motion_ids)  # (num_motions, K_max)
        bin_H = -(bin_p * (bin_p + 1e-12).log()).sum(dim=1)
        bin_H_denominator = self.K_per_motion.clamp(min=2).float().log()
        bin_H_norm = (bin_H / bin_H_denominator).mean()
        self.metrics["motion_sampling_entropy"] = H_norm_motion
        self.metrics["motion_sampling_top1_prob"] = p_max
        self.metrics["motion_sampling_top1_id"] = idx_max.float() / max(self.num_motions, 1)
        self.metrics["motion_phase_avg_entropy"] = bin_H_norm


__all__ = ["TwoLayerAdaptiveSampler"]
