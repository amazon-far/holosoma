"""Motion configurations of the Holosoma tracker motion commands."""

from __future__ import annotations

import re
from dataclasses import field

from pydantic.dataclasses import dataclass

from holosoma.config_types.command import MotionConfig

MOTION_COMMAND_TERM = "motion_command"
"""The command-manager name of the tracker motion command."""

LOCOMOTION_RECIPIENT_REGEX = (
    r"(?i)(?:^|[^a-z0-9])(?:walk(?:ing)?|jog(?:ging)?|run(?:ning)?|idle|stand(?:ing)?|"
    r"step(?:ping)?|turn(?:ing)?|squat(?:ting)?|balance)(?:[^a-z0-9]|$)"
)
"""Clip names whose upper body may be replaced: locomotion, standing, squatting and balance clips."""


@dataclass(frozen=True)
class TrackerMotionConfigBase(MotionConfig):
    """Core motion options plus the loader options of ``TrackerMotionCommandBase``."""

    motion_load_workers: int | None = None
    """Threads used to load the files of a motion directory. ``None`` divides the node's CPUs among its local ranks
    (4 to 32 per rank); ``1`` loads serially."""

    hold_clip_ends: bool = False
    """Hold a clip's last frame instead of resampling, so that the ``motion_ends_per_clip`` termination (which requires
    this) ends the episode there."""


@dataclass(frozen=True)
class FailureAdaptiveSamplerConfig:
    """The failure-adaptive reset sampler (``holosoma_tracker.command.sampler``) of both tracker commands and its pool
    size."""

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

    def __post_init__(self) -> None:
        if self.active_pool_size < 1 or self.bin_size_frames < 1 or self.pre_failure_window_frames < 1:
            raise ValueError("active_pool_size, bin_size_frames and pre_failure_window_frames must be positive")
        if self.initial_count <= 0.0:
            raise ValueError("initial_count must be positive")


@dataclass(frozen=True)
class TrackerMotionConfig(TrackerMotionConfigBase):
    """Core motion options plus the motion pool, the adaptive sampler and the load-time augmentations.

    Each rank trains on a pool of ``failure_adaptive_sampler.active_pool_size`` clips drawn, with replacement, from the
    whole corpus in ``motion_dir`` by the adaptive sampling distribution. Every iteration retires the oldest
    ``active_pool_size / adaptive_motion_pool_resample_iterations`` clips of the pool and draws their replacements; a
    retired clip leaves the distribution at once and stays loaded until no environment is on it.
    """

    motion_catalog: str = ""
    """File listing the corpus clips (one ``<clip>.npz`` per line under ``motion_dir``, ``#`` comments allowed). Empty:
    every ``*.npz`` in ``motion_dir``. Clip ids are positions in the sorted list."""

    failure_adaptive_sampler: FailureAdaptiveSamplerConfig = field(default_factory=FailureAdaptiveSamplerConfig)
    """The corpus sampler and its pool size."""

    adaptive_motion_pool_resample_iterations: int = 250
    """Iterations over which the whole pool turns over once."""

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
    starting from the same NumPy state. 1 draws every clip from the global stream."""

    upper_body_replacement_prob: float = 0.0
    """Probability that a loaded recipient clip gets the upper body of a non-recipient clip of the pool."""

    upper_body_replacement_recipient_filename_regex: str = LOCOMOTION_RECIPIENT_REGEX
    """Clips whose name (without the ``<source>--`` prefix) matches are upper-body recipients."""

    def __post_init__(self) -> None:
        if self.adaptive_motion_pool_resample_iterations < 1 or self.adaptive_counter_sync_iterations < 1:
            raise ValueError(
                "adaptive_motion_pool_resample_iterations and adaptive_counter_sync_iterations must be positive"
            )
        if not 0.0 <= self.freeze_frame_aug_prob <= 1.0:
            raise ValueError("freeze_frame_aug_prob must be in [0, 1]")
        if self.freeze_frame_loader_workers < 1:
            raise ValueError("freeze_frame_loader_workers must be positive")
        if not 0.0 <= self.upper_body_replacement_prob < 1.0:
            raise ValueError("upper_body_replacement_prob must be in [0, 1)")
        re.compile(self.upper_body_replacement_recipient_filename_regex)


@dataclass(frozen=True)
class GlobalMotionConfig(TrackerMotionConfigBase):
    """Core motion options plus the failure-adaptive sampler and the augmentations of ``GlobalMotionCommand``."""

    failure_adaptive_sampler: FailureAdaptiveSamplerConfig | None = None
    """Failure-adaptive reset sampler over the clips in ``motion_dir`` (every ``*.npz``, sorted by name). Takes
    precedence over ``use_adaptive_timesteps_sampler``."""

    pool_resample_interval_steps: int = 6000
    """Environment steps between the sampler's active-pool redraws. The sampler intervals count environment (control)
    steps: with ``num_steps_per_env`` steps per PPO iteration, ``k * num_steps_per_env`` is ``k`` iterations."""

    probability_refresh_interval_steps: int = 24
    """Environment steps between refreshes of the sampling distribution."""

    counter_sync_interval_steps: int = 4800
    """Environment steps between cross-rank averages of the sampler counters (multi-GPU only)."""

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
    """Recompute reference velocities from the (augmented) poses with ``augmentation``'s convention, instead of using
    the file's."""

    def __post_init__(self) -> None:
        low, high = self.time_warp_range
        if not 0.0 < low <= high:
            raise ValueError(f"time_warp_range must satisfy 0 < min <= max, got {self.time_warp_range}")
        if not 0.0 <= self.restart_near_failure_prob <= 1.0 or self.restart_near_failure_backoff_frames < 0:
            raise ValueError("restart_near_failure_prob must be in [0, 1] and the backoff non-negative")
        if not 0.0 <= self.freeze_frame_prob <= 1.0:
            raise ValueError("freeze_frame_prob must be in [0, 1]")
        if self.freeze_frame_prob > 0.0 and not self.recompute_velocities:
            raise ValueError("freeze_frame_prob requires recompute_velocities=True")


__all__ = [
    "LOCOMOTION_RECIPIENT_REGEX",
    "MOTION_COMMAND_TERM",
    "FailureAdaptiveSamplerConfig",
    "GlobalMotionConfig",
    "TrackerMotionConfig",
    "TrackerMotionConfigBase",
]
