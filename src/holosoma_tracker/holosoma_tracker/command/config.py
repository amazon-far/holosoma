"""Motion configurations of the Holosoma tracker motion commands."""

from __future__ import annotations

import re
from typing import Literal

from pydantic.dataclasses import dataclass

from holosoma.config_types.command import MotionConfig

LOCOMOTION_RECIPIENT_REGEX = (
    r"(?i)(?:^|[^a-z0-9])(?:walk(?:ing)?|jog(?:ging)?|run(?:ning)?|idle|stand(?:ing)?|"
    r"step(?:ping)?|turn(?:ing)?|squat(?:ting)?|balance)(?:[^a-z0-9]|$)"
)
"""Clip names whose upper body may be replaced: locomotion, standing, squatting and balance clips."""


@dataclass(frozen=True)
class TrackerMotionConfigBase(MotionConfig):
    """Core motion options plus the loader and per-clip adaptive-sampler options of ``TrackerMotionCommandBase``."""

    recompute_velocities_from_positions: bool = False
    """Recompute joint and body velocities from positions within each source clip."""

    # adaptive sampling parameters
    adaptive_uniform_ratio: float = 0.1
    """Fraction of uniform exploration mixed into the per-clip adaptive distributions
    (``adaptive_phase_per_motion``)."""

    motion_load_workers: int | None = None
    """Threads used to load the files of a motion directory. ``None`` divides the node's CPUs among its local ranks
    (4 to 32 per rank); ``1`` loads serially."""

    failure_weighted_sampler: bool = False
    """Use per-bin failure rates instead of failure counts in the two-layer sampler."""

    failure_rate_max_over_mean: float = 200.0
    """Cap each failure rate at this multiple of the mean valid-bin rate."""

    failure_counts_monotonic: bool = False
    """Use monotonic episode/failure counters instead of decayed counts."""

    # multi-motion adaptive sampling
    adaptive_motion_weighting: Literal["uniform", "failure"] = "uniform"
    """How motion_id is sampled at reset when training on a multi-clip dataset:
      - 'uniform' (default, backward compatible): uniform random across clips, regardless of failure rate.
      - 'failure': multinomial weighted by per-clip failure statistics (needs adaptive_phase_per_motion).
    """

    adaptive_phase_per_motion: bool = False
    """When True, the adaptive timestep sampler is per-motion: bins are partitioned per clip,
    failure attribution is keyed by (motion_id, bin_within_motion), and phase sampling is conditional
    on the chosen motion_id. Only meaningful when use_adaptive_timesteps_sampler is True."""


@dataclass(frozen=True)
class TrackerMotionConfig(TrackerMotionConfigBase):
    """Core motion options plus the motion pool, the adaptive sampler and the load-time augmentations.

    Each rank trains on a pool of ``adaptive_active_motion_pool_size`` clips drawn, with replacement, from the whole
    corpus in ``motion_dir`` by the adaptive sampling distribution. Every iteration retires the oldest
    ``adaptive_active_motion_pool_size / adaptive_motion_pool_resample_iterations`` clips of the pool and draws their
    replacements; a retired clip leaves the distribution at once and stays loaded until no environment is on it.
    """

    motion_catalog: str = ""
    """File listing the corpus clips (one ``<clip>.npz`` per line under ``motion_dir``, ``#`` comments allowed). Empty:
    every ``*.npz`` in ``motion_dir``. Clip ids are positions in the sorted list."""

    adaptive_active_motion_pool_size: int = 1024
    """Clips each rank holds in its sampling pool."""

    adaptive_motion_pool_resample_iterations: int = 250
    """Iterations over which the whole pool turns over once."""

    adaptive_bin_size_frames: int = 50
    """Frames per failure-rate bin of a clip (1 s at 50 Hz)."""

    adaptive_init_num_failures: float = 1.0
    """Pseudo-count of failures and visits every bin starts with."""

    adaptive_pre_failure_window_frames: int = 200
    """A reset starts up to this many frames before the sampled frame, so episodes lead into hard segments."""

    adaptive_counter_sync_iterations: int = 200
    """Iterations between averages of the per-rank failure counters across ranks."""

    oversample_spec: str = ""
    """Oversampling spec of the corpus distribution (``holosoma_tracker.command.oversample``): a JSON file, or the name
    of a spec the package ships (e.g. ``low_posture_oversample.json``). The spec must belong to the corpus catalog.
    Empty: no prior."""

    freeze_frame_aug_prob: float = 0.0
    """Probability that a loaded clip is frozen from a uniformly drawn frame to its end."""

    freeze_frame_loader_workers: int = 1
    """Make the freeze-frame draws of this many forked loader workers (``augmentation.freeze_frame_draws``), each
    starting from the same NumPy state; the recipe uses 32. 1 draws every clip from the global stream."""

    upper_body_replacement_prob: float = 0.0
    """Probability that a loaded recipient clip gets the upper body of a non-recipient clip of the pool."""

    upper_body_replacement_recipient_filename_regex: str = LOCOMOTION_RECIPIENT_REGEX
    """Clips whose name (without the ``<source>--`` prefix) matches are upper-body recipients."""

    def __post_init__(self) -> None:
        if self.adaptive_active_motion_pool_size < 1 or self.adaptive_motion_pool_resample_iterations < 1:
            raise ValueError("The motion pool size and its turnover iterations must be positive")
        if self.adaptive_bin_size_frames < 1 or self.adaptive_pre_failure_window_frames < 1:
            raise ValueError("adaptive_bin_size_frames and adaptive_pre_failure_window_frames must be positive")
        if self.adaptive_init_num_failures <= 0.0 or self.adaptive_counter_sync_iterations < 1:
            raise ValueError("adaptive_init_num_failures and adaptive_counter_sync_iterations must be positive")
        if not 0.0 <= self.freeze_frame_aug_prob <= 1.0:
            raise ValueError("freeze_frame_aug_prob must be in [0, 1]")
        if self.freeze_frame_loader_workers < 1:
            raise ValueError("freeze_frame_loader_workers must be positive")
        if not 0.0 <= self.upper_body_replacement_prob < 1.0:
            raise ValueError("upper_body_replacement_prob must be in [0, 1)")
        re.compile(self.upper_body_replacement_recipient_filename_regex)


@dataclass(frozen=True)
class FailureAdaptiveSamplerConfig:
    """Holosoma-Global's two-layer (per clip, per bin) failure-adaptive reset sampler
    (``holosoma_tracker.command.global_sampler``).

    The same kind of sampler as ``TrackerMotionConfig``'s ``adaptive_*`` options of Holosoma-Local, with its own
    algorithm. Intervals are counted in environment (control) steps: with ``num_steps_per_env`` steps per PPO
    iteration, an interval of ``k * num_steps_per_env`` is ``k`` iterations.
    """

    bin_size_frames: int = 50
    """Frames per sampling bin."""

    uniform_ratio: float = 0.1
    """Weight of the uniform component mixed into the failure-rate distribution."""

    failure_rate_max_over_mean: float = 200.0
    """Per-bin failure rates are capped at this multiple of the mean rate."""

    initial_count: float = 1.0
    """Pseudo-count that initializes every bin's exposure and failure counters."""

    pre_failure_window_frames: int = 200
    """Sampled frames are moved back by ``U{0, ..., pre_failure_window_frames - 1}`` frames."""

    active_pool_size: int = 1024
    """Motions in the active pool that resets are drawn from (all motions if the corpus is smaller)."""

    pool_resample_interval_steps: int = 6000
    """Environment steps between active-pool redraws."""

    probability_refresh_interval_steps: int = 24
    """Environment steps between refreshes of the sampling distribution."""

    counter_sync_interval_steps: int = 4800
    """Environment steps between cross-rank averaging of the counters (multi-GPU only)."""


@dataclass(frozen=True)
class GlobalMotionConfig(TrackerMotionConfigBase):
    """Core motion options plus the failure-adaptive sampler and the augmentations of ``GlobalMotionCommand``."""

    failure_adaptive_sampler: FailureAdaptiveSamplerConfig | None = None
    """Failure-adaptive reset sampler over the clips in ``motion_dir`` (every ``*.npz``, sorted by name). Takes
    precedence over ``use_adaptive_timesteps_sampler``."""

    oversample_spec: str = ""
    """Oversampling spec of the sampler's active-pool draw (``holosoma_tracker.command.oversample``): a JSON file, or
    the name of a spec the package ships. The spec must belong to the corpus. Empty: no prior."""

    restart_near_failure_prob: float = 0.0
    """Probability that an environment which failed restarts on the same motion,
    ``restart_near_failure_backoff_frames`` before the frame it failed at."""

    restart_near_failure_backoff_frames: int = 25
    """Frames to back off from the failure frame when restarting near a failure."""

    time_warp_range: tuple[float, float] = (1.0, 1.0)
    """Per-episode playback-speed range ``(min, max)``; each training episode plays its clip at a
    speed drawn uniformly from this range. Evaluation always plays at 1.0x."""

    freeze_frame_prob: float = 0.0
    """Per-motion probability (training only) of freezing the reference from a uniformly drawn
    frame to the end of the clip. Re-drawn whenever the active pool is resampled."""

    recompute_velocities: bool = False
    """Recompute reference velocities from the (augmented) poses with ``holosoma_tracker.command.augmentation``'s
    convention, instead of using the file's. The core ``recompute_velocities_from_positions`` differentiates at load
    time with another convention."""


__all__ = [
    "LOCOMOTION_RECIPIENT_REGEX",
    "FailureAdaptiveSamplerConfig",
    "GlobalMotionConfig",
    "TrackerMotionConfig",
    "TrackerMotionConfigBase",
]
