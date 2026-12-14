"""Motion command of Holosoma-Global: failure-adaptive resets over a clip corpus, with reference augmentation.

``GlobalMotionCommand`` extends ``TrackerMotionCommandBase`` with the ``GlobalMotionConfig`` options; with all of them
at their defaults it behaves like ``TrackerMotionCommandBase``.

- ``failure_adaptive_sampler``: resets are drawn by a ``FailureAdaptiveSampler``, credited with every control step
  (exposure) and every termination (failure, at the frame it failed at). Each rank draws its active pool from the
  whole corpus in ``motion_dir``, redraws it every ``pool_resample_interval_steps`` and holds in memory only the clips
  of the pool and those environments are still on. The sampler and the freeze-frame draws run over the whole corpus,
  so what a run draws does not depend on which clips are loaded. In evaluation environment ``i`` plays corpus clip
  ``i mod N`` of the ``N`` corpus clips, loaded when first needed.
- ``restart_near_failure_prob``: a failed environment may restart on the same clip, a fixed number of frames before
  the frame it failed at.
- ``time_warp_range``: each training episode plays its clip at a random speed; fractional speeds accumulate sub-frame
  offsets on the integer frame index.
- ``freeze_frame_prob``: clips freeze their reference from a random frame to their end (training only); the draw is
  repeated with every pool redraw.
- ``recompute_velocities``: reference velocities follow the poses (``augmentation``'s velocity convention).
"""

from __future__ import annotations

import dataclasses
from glob import has_magic
from pathlib import Path
from typing import Any

import torch

from holosoma_tracker import distributed
from holosoma_tracker.command.augmentation import FREEZE_FIELDS, freeze_range, recompute_velocities
from holosoma_tracker.command.base import TrackerMotionCommandBase
from holosoma_tracker.command.config import GlobalMotionConfig
from holosoma_tracker.command.corpus import MotionCorpus, validate_clip
from holosoma_tracker.command.loader import TrackerMotionLoader, TrackerMultiMotionLoader
from holosoma_tracker.command.oversample import clip_prior
from holosoma_tracker.command.rolling_pool import splice_pool
from holosoma_tracker.command.sampler import FailureAdaptiveSampler


class GlobalMotionCommand(TrackerMotionCommandBase):
    """Motion command with failure-adaptive resets, restarts near failures and augmentation (module docstring).

    ``motion_ids`` index the loaded clips; ``clip_ids[i]`` is the corpus clip of loaded clip ``i``.
    """

    motion_cfg: GlobalMotionConfig

    def __init__(self, cfg: Any, env: Any) -> None:
        raw = cfg.params["motion_config"]
        motion_config = GlobalMotionConfig(**raw) if isinstance(raw, dict) else raw
        if not isinstance(motion_config, GlobalMotionConfig):
            raise TypeError(f"{type(self).__name__} needs a GlobalMotionConfig, got {type(motion_config).__name__}")
        super().__init__(dataclasses.replace(cfg, params={**cfg.params, "motion_config": motion_config}), env)
        self.sampler: FailureAdaptiveSampler | None = None
        self.corpus: MotionCorpus | None = None
        self._sampler_steps = 0

    def setup(self) -> None:
        cfg = self.motion_cfg
        low, high = cfg.time_warp_range
        if not 0.0 < low <= high:
            raise ValueError(f"time_warp_range must satisfy 0 < min <= max, got {cfg.time_warp_range}")
        if not 0.0 <= cfg.restart_near_failure_prob <= 1.0 or cfg.restart_near_failure_backoff_frames < 0:
            raise ValueError("restart_near_failure_prob must be in [0, 1] and the backoff non-negative")
        if not 0.0 <= cfg.freeze_frame_prob <= 1.0:
            raise ValueError("freeze_frame_prob must be in [0, 1]")
        if cfg.freeze_frame_prob > 0.0 and not cfg.recompute_velocities:
            raise ValueError("freeze_frame_prob requires recompute_velocities=True")
        if cfg.failure_adaptive_sampler is not None and not cfg.motion_dir:
            raise ValueError("failure_adaptive_sampler requires motion_dir")
        super().setup()
        self._setup_augmentation()

    def _setup_augmentation(self) -> None:
        """Per-environment playback state, and the velocity recomputation and freeze-frame draw of the loaded clips."""
        cfg = self.motion_cfg
        if self.sampler is None:
            self._set_clip_ids(torch.arange(self.motion.num_motions, dtype=torch.long, device=self.device))
            self.clip_lengths = self.motion.motion_end_idx - self.motion.motion_start_idx
        self._time_warp_scale = torch.ones(self.num_envs, device=self.device)
        self._time_warp_residual = torch.zeros(self.num_envs, device=self.device)
        self._no_failures = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._failed_env_ids: torch.Tensor | None = None
        self._failed_motion_ids = torch.zeros(0, dtype=torch.long, device=self.device)
        self._failed_time_steps = torch.zeros(0, dtype=torch.long, device=self.device)
        self._freeze_starts: dict[int, int] = {}
        self._frozen_segments: dict[int, dict[str, torch.Tensor]] = {}
        if cfg.recompute_velocities:
            recompute_velocities(self.motion, range(self.motion.num_motions))
        self._redraw_frozen_frames()

    # ------------------------------------------------------------------------------------------
    # Corpus and loaded clips
    # ------------------------------------------------------------------------------------------
    def _load_motion(
        self, robot_body_names: list[str], robot_joint_names: list[str]
    ) -> TrackerMotionLoader | TrackerMultiMotionLoader:
        cfg = self.motion_cfg
        if cfg.failure_adaptive_sampler is None:
            return super()._load_motion(robot_body_names, robot_joint_names)
        if "," in cfg.motion_dir or has_magic(cfg.motion_dir):
            raise ValueError(
                "failure_adaptive_sampler reads every *.npz of one motion_dir: comma-separated or glob motion_dir are "
                "not supported"
            )
        env_fps = round(1.0 / float(self._env.dt))
        self.corpus = MotionCorpus.scan(cfg.motion_dir, "", expected_fps=env_fps, device=self.device)
        self._validate_corpus(robot_body_names, robot_joint_names)
        self.clip_lengths = self.corpus.motion_lengths
        sampler_cfg = cfg.failure_adaptive_sampler
        self.sampler = FailureAdaptiveSampler(
            self.clip_lengths,
            bin_size_frames=sampler_cfg.bin_size_frames,
            uniform_ratio=sampler_cfg.uniform_ratio,
            failure_rate_max_over_mean=sampler_cfg.failure_rate_max_over_mean,
            initial_count=sampler_cfg.initial_count,
            pre_failure_window_frames=sampler_cfg.pre_failure_window_frames,
            device=self.device,
            motion_prior=clip_prior(cfg.oversample_spec, self.corpus.names, self.device),
        )
        self._redraw_pool()
        self._robot_names = (robot_body_names, robot_joint_names)
        clip_ids = torch.unique(self._pool_clips())
        self._set_clip_ids(clip_ids)
        return self._load_clips(clip_ids)

    def _pool_clips(self) -> torch.Tensor:
        assert self.sampler is not None and self.sampler.pool_clip_ids is not None
        return self.sampler.pool_clip_ids

    def _redraw_pool(self) -> None:
        """Draw a new active pool from the corpus distribution (every clip if the corpus is small)."""
        assert self.sampler is not None and self.motion_cfg.failure_adaptive_sampler is not None
        size = self.motion_cfg.failure_adaptive_sampler.active_pool_size
        if self.sampler.num_motions <= size:
            pool = torch.arange(self.sampler.num_motions, dtype=torch.long, device=self.device)
        else:
            pool = self.sampler.draw_clips(size)
        self.sampler.set_pool(pool)

    def _validate_corpus(self, robot_body_names: list[str], robot_joint_names: list[str]) -> None:
        """Check every corpus clip loads (``corpus.validate_clip``) at startup, not when a pool first draws it; each
        rank checks its share."""
        assert self.corpus is not None
        error: Exception | None = None
        try:
            for clip in range(distributed.rank(), self.corpus.num_clips, distributed.world_size()):
                validate_clip(Path(self.corpus.path(clip)), robot_body_names, robot_joint_names)
        except Exception as caught:
            error = caught
        distributed.raise_collective_error(error, self.device, "Motion corpus validation")

    def _set_clip_ids(self, clip_ids: torch.Tensor) -> None:
        self.clip_ids = clip_ids
        num_clips = self.corpus.num_clips if self.corpus is not None else int(clip_ids.numel())
        self._slot_of = torch.full((num_clips,), -1, dtype=torch.long, device=self.device)
        self._slot_of[clip_ids] = torch.arange(clip_ids.numel(), dtype=torch.long, device=self.device)

    def _load_clips(self, clip_ids: torch.Tensor) -> TrackerMultiMotionLoader:
        assert self.corpus is not None
        body_names, joint_names = self._robot_names
        return TrackerMultiMotionLoader.from_files(
            [self.corpus.path(clip) for clip in clip_ids.tolist()],
            body_names,
            joint_names,
            device=self.device,
            recompute_velocities_from_positions=self.motion_cfg.recompute_velocities_from_positions,
            load_workers=self.motion_cfg.motion_load_workers,
        )

    def _reload_pool(self, extra_clips: torch.Tensor | None = None) -> None:
        """Hold the clips of the active pool, those environments are on and ``extra_clips``, and move the environments
        onto them.

        Clips that stay keep their frames (and their freeze); new clips are read from the corpus with the current
        freeze-frame draw applied.
        """
        assert self.sampler is not None
        in_use = self.clip_ids[self.motion_ids]
        parts = [self._pool_clips(), in_use] + ([] if extra_clips is None else [extra_clips])
        wanted = torch.unique(torch.cat(parts))
        if torch.equal(wanted, torch.sort(self.clip_ids).values):
            return
        old_motion, old_ids = self.motion, self.clip_ids
        assert isinstance(old_motion, TrackerMultiMotionLoader)
        keep = torch.isin(old_ids, wanted)
        new_ids = wanted[~torch.isin(wanted, old_ids)]
        keep_frames = keep[old_motion.motion_idxs]
        batch = self._load_clips(new_ids) if new_ids.numel() else None
        local_steps = self.time_steps - old_motion.motion_start_idx[self.motion_ids]
        self.motion = splice_pool(old_motion, keep, keep_frames, batch)
        self._set_clip_ids(torch.cat((old_ids[keep], new_ids)))
        self.motion_ids.copy_(self._slot_of[in_use])
        self.time_steps.copy_(self.motion.motion_start_idx[self.motion_ids] + local_steps)
        kept = set(self.clip_ids.tolist())
        self._frozen_segments = {clip: segments for clip, segments in self._frozen_segments.items() if clip in kept}
        loaded = range(int(keep.sum().item()), int(self.clip_ids.numel()))
        for slot in loaded:
            self._freeze(slot)
        if self.motion_cfg.recompute_velocities:
            recompute_velocities(self.motion, loaded)

    # ------------------------------------------------------------------------------------------
    # Reference augmentation
    # ------------------------------------------------------------------------------------------
    def _freeze(self, slot: int) -> bool:
        """Freeze loaded clip ``slot`` from its drawn frame to its end; False when its clip is not drawn."""
        clip = int(self.clip_ids[slot])
        offset = self._freeze_starts.get(clip)
        if offset is None:
            return False
        motion = self.motion
        start = int(motion.motion_start_idx[slot]) + offset
        end = int(motion.motion_end_idx[slot])
        self._frozen_segments[clip] = {name: getattr(motion, name)[start:end].clone() for name in FREEZE_FIELDS}
        freeze_range(motion, start, end)
        return True

    def _redraw_frozen_frames(self) -> None:
        """Restore the frozen clips, then freeze a new random subset of the corpus (training only)."""
        probability = self.motion_cfg.freeze_frame_prob
        if probability == 0.0 or self._env.is_evaluating:
            return
        motion = self.motion
        changed = []
        for clip, segments in self._frozen_segments.items():
            slot = int(self._slot_of[clip])
            start = int(motion.motion_end_idx[slot]) - segments["_joint_pos"].shape[0]
            for name, original in segments.items():
                getattr(motion, name)[start : start + original.shape[0]] = original
            changed.append(slot)
        self._frozen_segments = {}
        lengths = self.clip_lengths
        selected = torch.nonzero(torch.rand(lengths.numel(), device=self.device) < probability).flatten()
        offsets = (torch.rand(selected.numel(), device=self.device) * lengths[selected]).long()
        self._freeze_starts = dict(zip(selected.tolist(), offsets.tolist(), strict=True))
        changed += [slot for slot in range(int(self.clip_ids.numel())) if self._freeze(slot)]
        recompute_velocities(self.motion, sorted(set(changed)))

    # ------------------------------------------------------------------------------------------
    # Resets
    # ------------------------------------------------------------------------------------------
    def reset(self, env_ids: torch.Tensor | None) -> None:
        env_ids = self._ensure_index_tensor(env_ids)
        if env_ids.numel() == 0:
            return
        failed = torch.zeros(env_ids.numel(), dtype=torch.bool, device=self.device)
        if not self._env.is_evaluating:
            had_episode = self._env._pending_episode_lengths[env_ids] > 0
            failed = self._terminated_at_reset(env_ids) & had_episode
        failed_env_ids = env_ids[failed]
        self._failed_motion_ids = self.motion_ids[failed_env_ids].clone()
        self._failed_time_steps = self.time_steps[failed_env_ids].clone()
        self._failed_env_ids = failed_env_ids

        if self.sampler is not None and failed_env_ids.numel() > 0:
            # A termination is credited to the bin the environment failed in.
            local = self._failed_time_steps - self.motion.motion_start_idx[self._failed_motion_ids]
            failures = torch.ones_like(failed_env_ids, dtype=torch.bool)
            self.sampler.record(self.clip_ids[self._failed_motion_ids], local, failures)

        super().reset(env_ids)

        if self._env.is_evaluating:
            self._time_warp_scale[env_ids] = 1.0
        else:
            low, high = self.motion_cfg.time_warp_range
            self._time_warp_scale[env_ids] = low + (high - low) * torch.rand(env_ids.numel(), device=self.device)
        self._time_warp_residual[env_ids] = 0.0

    def _sample_motion_frames(self, env_ids: torch.Tensor) -> None:
        if self.sampler is None:
            super()._sample_motion_frames(env_ids)
            if self._env.is_evaluating:  # environment i plays clip i mod N from its first frame
                self.motion_ids[env_ids] = env_ids % self.motion.num_motions
                self.time_steps[env_ids] = self.motion.motion_start_idx[self.motion_ids[env_ids]]
        elif self._env.is_evaluating:
            self._sample_evaluation_frames(env_ids)
        else:
            entries, local_frames = self.sampler.sample(env_ids.numel())
            motion_ids = self._slot_of[self._pool_clips()[entries]]
            self.motion_ids[env_ids] = motion_ids
            start_idx = self.motion.motion_start_idx[motion_ids]
            end_idx = self.motion.motion_end_idx[motion_ids]
            # With the sampler, start_at_timestep_zero_prob does not apply (as the released checkpoints trained).
            self.time_steps[env_ids] = torch.minimum(start_idx + local_frames, end_idx - 2).clamp_min(start_idx)
        self._restart_near_failures()

    def _sample_evaluation_frames(self, env_ids: torch.Tensor) -> None:
        """Environment ``i`` restarts corpus clip ``i mod N`` at its first frame; the core draws are kept."""
        assert self.corpus is not None
        clips = env_ids % self.corpus.num_clips
        if not bool(torch.isin(clips, self.clip_ids).all()):
            self._reload_pool(clips)
        super()._sample_motion_frames(env_ids)
        motion_ids = self._slot_of[clips]
        self.motion_ids[env_ids] = motion_ids
        self.time_steps[env_ids] = self.motion.motion_start_idx[motion_ids]

    def _restart_near_failures(self) -> None:
        """Move a random subset of the failed environments back to just before their failure frame."""
        probability = self.motion_cfg.restart_near_failure_prob
        failed_env_ids = self._failed_env_ids
        self._failed_env_ids = None
        if probability == 0.0 or failed_env_ids is None or failed_env_ids.numel() == 0:
            return
        keep = torch.rand(failed_env_ids.numel(), device=self.device) < probability
        env_ids = failed_env_ids[keep]
        motion_ids = self._failed_motion_ids[keep]
        start_idx = self.motion.motion_start_idx[motion_ids]
        end_idx = self.motion.motion_end_idx[motion_ids]
        frames = self._failed_time_steps[keep] - self.motion_cfg.restart_near_failure_backoff_frames
        self.motion_ids[env_ids] = motion_ids
        self.time_steps[env_ids] = torch.minimum(frames.clamp_min(0).maximum(start_idx), end_idx - 2)

    # ------------------------------------------------------------------------------------------
    # Stepping
    # ------------------------------------------------------------------------------------------
    def step(self) -> None:
        if self.sampler is not None and not self._env.is_evaluating:
            local = self.time_steps - self.motion.motion_start_idx[self.motion_ids]
            self.sampler.record(self.clip_ids[self.motion_ids], local, self._no_failures)
            self._advance_sampler_schedule()
        super().step()

    def _advance_sampler_schedule(self) -> None:
        """One environment step of the sampler schedule: counter averaging, distribution refresh, pool redraw."""
        assert self.sampler is not None and self.motion_cfg.failure_adaptive_sampler is not None
        cfg = self.motion_cfg.failure_adaptive_sampler
        self._sampler_steps += 1
        if self._sampler_steps % cfg.counter_sync_interval_steps == 0:
            self.sampler.synchronize()
        if self._sampler_steps % cfg.probability_refresh_interval_steps == 0:
            self.sampler.refresh()
        if self._sampler_steps % cfg.pool_resample_interval_steps == 0:
            self._redraw_pool()
            self._reload_pool()
            self._redraw_frozen_frames()

    def _advance_time_steps(self, advance_mask: torch.Tensor) -> None:
        if self._env.is_evaluating or self.motion_cfg.time_warp_range == (1.0, 1.0):
            super()._advance_time_steps(advance_mask)
            return
        advance_mask = self._hold_clip_ends(advance_mask)
        # Fractional speeds: accumulate (scale - 1) and add its integer part to the one-frame advance, inside the clip.
        residual = self._time_warp_residual + torch.where(
            advance_mask, self._time_warp_scale - 1.0, torch.zeros_like(self._time_warp_scale)
        )
        extra = torch.floor(residual).long()
        self._time_warp_residual.copy_(residual - extra.float())
        start_idx = self.motion.motion_start_idx[self.motion_ids]
        last_idx = self.motion.motion_end_idx[self.motion_ids] - 1
        warped = torch.minimum(torch.maximum(self.time_steps + extra, start_idx), last_idx)
        self.time_steps.copy_(torch.where(advance_mask, warped, self.time_steps) + advance_mask.long())

    # ------------------------------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------------------------------
    def state_dict(self) -> dict[str, Any]:
        if self.sampler is None:
            return {}
        sampler = self.sampler
        return {
            "failure_adaptive_sampler": {
                "motion_lengths": sampler.motion_lengths.cpu(),
                "bin_exposures": sampler.bin_exposures.cpu(),
                "bin_failures": sampler.bin_failures.cpu(),
                "steps": self._sampler_steps,
            }
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if self.sampler is None or "failure_adaptive_sampler" not in state:
            return
        saved = state["failure_adaptive_sampler"]
        if not torch.equal(torch.as_tensor(saved["motion_lengths"]).to(self.sampler.motion_lengths), self.clip_lengths):
            raise ValueError("adaptive sampler state was saved for a different motion set")
        self.sampler.load_counters(saved["bin_exposures"], saved["bin_failures"])
        self._sampler_steps = int(saved["steps"])
        # The active pool is redrawn from the restored counters; the freeze-frame draw is kept.
        self._redraw_pool()
        self._reload_pool()


__all__ = ["GlobalMotionCommand"]
