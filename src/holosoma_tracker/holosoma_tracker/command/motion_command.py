"""Motion command of the Holosoma trackers: a per-rank pool of clips drawn adaptively from the whole corpus.

At setup each rank reads the corpus metadata, draws ``adaptive_active_motion_pool_size`` clips with replacement from
the corpus distribution of a ``CorpusPoolSampler``, loads them and applies the load-time augmentations: upper-body
replacement of recipient clips, freeze-frame, and velocities re-derived from the augmented poses. Resets draw a clip,
a bin and a frame from the pool. Every environment step credits a visit to each environment's bin, and a failure to
the bin an environment starts in after a failed episode. At the end of every training iteration the distributions
are refreshed from the counters, the counters are averaged across ranks every ``adaptive_counter_sync_iterations``,
and the pool rolls over a slice of its clips (``RollingMotionPool``).
"""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import torch
from loguru import logger

from holosoma.managers.command.terms.wbt import FAKE_BODY_NAME_ALIASES, AdaptiveTimestepsSampler
from holosoma_tracker import distributed
from holosoma_tracker.command.augmentation import UpperBodyReplacer, freeze_frames, recompute_velocities
from holosoma_tracker.command.base import TrackerMotionCommandBase
from holosoma_tracker.command.config import TrackerMotionConfig
from holosoma_tracker.command.corpus import MotionCorpus
from holosoma_tracker.command.loader import TrackerMotionLoader, TrackerMultiMotionLoader
from holosoma_tracker.command.oversample import clip_prior
from holosoma_tracker.command.rolling_pool import RollingMotionPool
from holosoma_tracker.command.sampler import CorpusPoolSampler


class InactiveTimestepsSampler(AdaptiveTimestepsSampler):
    """Stands in for the core whole-motion bin sampler, which ``CorpusPoolSampler`` replaces."""

    def __init__(self, device: str) -> None:
        super().__init__(1, device, 1)
        self.metrics.update(
            {name: torch.zeros((), device=device) for name in ("sampling_entropy", "sampling_top1_prob")}
        )
        self.metrics["sampling_top1_bin"] = torch.zeros((), device=device)

    def update_current_bin_failed_count(self, failed_at_time_step: torch.Tensor) -> None:
        return

    def update_bin_failed_count(self) -> None:
        return

    def get_stats(self) -> None:
        return


class TrackerMotionCommand(TrackerMotionCommandBase):
    """Motion command with the corpus-wide adaptive sampler, the rolling motion pool and the load augmentations."""

    motion_cfg: TrackerMotionConfig
    # TrackerManager refreshes the relative body targets once the reset scene is written.
    refresh_targets_on_reset = False

    def __init__(self, cfg: Any, env: Any) -> None:
        raw = cfg.params["motion_config"]
        motion_config = TrackerMotionConfig(**raw) if isinstance(raw, dict) else raw
        if not isinstance(motion_config, TrackerMotionConfig):
            raise TypeError(f"{type(self).__name__} needs a TrackerMotionConfig, got {type(motion_config).__name__}")
        super().__init__(dataclasses.replace(cfg, params={**cfg.params, "motion_config": motion_config}), env)
        self._rolling_pool: RollingMotionPool | None = None

    # ------------------------------------------------------------------ setup

    def _validate_motion_config(self) -> None:
        cfg = self.motion_cfg
        problems = []
        if not cfg.motion_dir:
            problems.append("motion_dir must name the corpus directory")
        if not (cfg.use_adaptive_timesteps_sampler and cfg.adaptive_phase_per_motion and cfg.failure_weighted_sampler):
            problems.append("use_adaptive_timesteps_sampler, adaptive_phase_per_motion, failure_weighted_sampler")
        if not cfg.failure_counts_monotonic or cfg.adaptive_motion_weighting != "failure":
            problems.append("failure_counts_monotonic must be True and adaptive_motion_weighting 'failure'")
        if not cfg.recompute_velocities_from_positions:
            problems.append("recompute_velocities_from_positions must be True (velocities follow the augmented poses)")
        if cfg.enable_default_pose_prepend or cfg.enable_default_pose_append:
            problems.append("default-pose prepend/append clips have no corpus identity")
        if problems:
            raise ValueError(f"{type(self).__name__} motion config: " + "; ".join(problems))

    def setup(self) -> None:
        self._validate_motion_config()
        super().setup()
        pool = self._pool()
        sampler = self.sampler
        sampler.replace_loaded_pool(pool.motion_start_idx, pool.motion_end_idx, self._loaded_global_ids)
        self.two_layer_sampler = sampler
        self.adaptive_timesteps_sampler = InactiveTimestepsSampler(self.device)
        self._pending_failures = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._frame_terminated = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._in_step = False
        self._suppress_reset_credit = False
        self._iterations_since_sync = 0
        if self.corpus.num_clips > self.motion_cfg.adaptive_active_motion_pool_size:
            self._rolling_pool = RollingMotionPool(
                self, sampler, self.corpus, interval=self.motion_cfg.adaptive_motion_pool_resample_iterations
            )

    def _load_motion(
        self, robot_body_names: list[str], robot_joint_names: list[str]
    ) -> TrackerMotionLoader | TrackerMultiMotionLoader:
        cfg = self.motion_cfg
        env_fps = round(1.0 / float(self._env.dt))
        self.corpus = MotionCorpus.scan(cfg.motion_dir, cfg.motion_catalog, expected_fps=env_fps, device=self.device)
        # The prior belongs to the training corpus; evaluation corpora are drawn without it.
        prior: torch.Tensor | None = None
        error: Exception | None = None
        try:
            if not self._env.is_evaluating:
                prior = clip_prior(cfg.oversample_spec, self.corpus.names, self.device)
        except Exception as caught:
            error = caught
        distributed.raise_collective_error(error, self.device, "Oversampling spec")
        self.sampler = CorpusPoolSampler(
            self.corpus.motion_lengths,
            catalog_fingerprint=self.corpus.fingerprint,
            device=self.device,
            env_fps=env_fps,
            bin_size_frames=cfg.adaptive_bin_size_frames,
            init_num_failures=cfg.adaptive_init_num_failures,
            pre_failure_window_frames=cfg.adaptive_pre_failure_window_frames,
            uniform_ratio=cfg.adaptive_uniform_ratio,
            failure_rate_max_over_mean=cfg.failure_rate_max_over_mean,
            motion_prior=prior,
        )
        self._recipients = self.corpus.recipient_mask(cfg.upper_body_replacement_recipient_filename_regex)
        if cfg.upper_body_replacement_prob > 0.0 and not any(self._recipients):
            raise ValueError("upper_body_replacement_prob > 0 but no corpus clip matches the recipient regex")
        logger.info(
            f"Motion corpus: {self.corpus.num_clips} clips, {int(self.corpus.motion_lengths.sum())} frames; "
            f"{sum(self._recipients)} upper-body recipients"
        )
        return self._draw_and_load_pool(robot_body_names, robot_joint_names, initial=True)

    def _draw_and_load_pool(
        self, robot_body_names: list[str], robot_joint_names: list[str], *, initial: bool = False
    ) -> TrackerMultiMotionLoader:
        pool_size = self.motion_cfg.adaptive_active_motion_pool_size
        if self.corpus.num_clips <= pool_size:
            global_ids = torch.arange(self.corpus.num_clips, dtype=torch.long, device=self.device)
        elif initial:
            global_ids = self.sampler.draw_initial_clips(pool_size)
        else:
            global_ids = self.sampler.draw_clips(pool_size)
        motion: TrackerMultiMotionLoader | None = None
        error: Exception | None = None
        try:
            motion = TrackerMultiMotionLoader.from_files(
                [self.corpus.path(clip) for clip in global_ids.tolist()],
                robot_body_names,
                robot_joint_names,
                device=self.device,
                load_workers=self.motion_cfg.motion_load_workers,
            )
            self._augment_pool(motion, global_ids, robot_joint_names)
        except Exception as caught:
            error = caught
        distributed.raise_collective_error(error, self.device, "Motion pool load")
        assert motion is not None
        self._loaded_global_ids = global_ids
        return motion

    def _augment_pool(
        self, motion: TrackerMultiMotionLoader, global_ids: torch.Tensor, robot_joint_names: list[str]
    ) -> None:
        """Upper-body replacement and freeze-frame (training only), then the velocity convention."""
        if not self._env.is_evaluating:
            probability = self.motion_cfg.upper_body_replacement_prob
            if probability > 0.0:
                recipient = [self._recipients[clip] for clip in global_ids.tolist()]
                chosen = [
                    slot for slot, eligible in enumerate(recipient) if eligible and np.random.random() < probability
                ]
                donors = [slot for slot, eligible in enumerate(recipient) if not eligible]
                if chosen and not donors:
                    picked = set(chosen)
                    donors = [slot for slot in range(len(recipient)) if slot not in picked]
                    logger.warning(f"The motion pool has no non-recipient donors; using {len(donors)} unselected clips")
                if chosen and not donors:
                    raise RuntimeError("upper-body replacement selected every clip of the pool")
                replacer = UpperBodyReplacer(motion, robot_joint_names, list(self._env.simulator.body_names))
                for slot in chosen:
                    donor = donors[int(np.random.randint(0, len(donors)))]
                    seed = int(np.random.randint(0, np.iinfo(np.int64).max))
                    replacer.replace(motion, slot, motion, donor, seed)
                logger.info(f"Upper-body replacement: {len(chosen)} of {sum(recipient)} recipient clips in the pool")
            freeze_frames(
                motion,
                self.motion_cfg.freeze_frame_aug_prob,
                loader_workers=self.motion_cfg.freeze_frame_loader_workers,
            )
        recompute_velocities(motion)

    def _pool(self) -> TrackerMultiMotionLoader:
        if not isinstance(self.motion, TrackerMultiMotionLoader):
            raise TypeError("the tracker motion command holds a TrackerMultiMotionLoader pool")
        return self.motion

    def refresh_motion_caches(self) -> None:
        """Re-read the body and joint index tables after the loaded motion object changed."""
        self._body_indexes_in_motion = self.motion._body_indexes
        self._joint_indexes_in_motion = self.motion._joint_indexes
        self._motion_root_body_index = int(self._body_indexes_in_motion[self.root_body_index].item())
        self._motion_ref_body_index = int(self._body_indexes_in_motion[self.ref_body_index].item())
        self._motion_tracked_body_indexes = self._body_indexes_in_motion[self.tracked_body_indexes]

    # ------------------------------------------------------------------ episodes

    def reset(self, env_ids: torch.Tensor | None) -> None:
        env_ids = self._ensure_index_tensor(env_ids)
        if env_ids.numel() == 0:
            return
        suppress = self._suppress_reset_credit
        self._suppress_reset_credit = False
        self._pending_failures[env_ids] = False
        if not self._env.is_evaluating and not self._in_step and not suppress:
            had_episode = self._env._pending_episode_lengths[env_ids] > 0
            self._pending_failures[env_ids] = self._frame_terminated[env_ids] & had_episode
        self._frame_terminated[env_ids] = False
        # The core reset maps a phase to frame ``start + phase * (length - 1)``; seen through a one-frame-longer
        # clip, the sampler's frame-centred phase lands exactly on its frame, the clip's last frame included.
        pool = self._pool()
        end_idx = pool._motion_end_idx
        pool._motion_end_idx = end_idx + 1
        try:
            super().reset(env_ids)
        finally:
            pool._motion_end_idx = end_idx

    def record_terminations(self, terminated: torch.Tensor) -> None:
        """Keep the frame's termination flags for the resets that follow; the termination manager clears its flags
        before the command resets."""
        self._frame_terminated.copy_(terminated)

    def step(self) -> None:
        if not self._env.is_evaluating:
            local_steps = self.time_steps - self.motion.motion_start_idx[self.motion_ids]
            self.sampler.update_step_exposure_and_failures(self.motion_ids, local_steps, self._pending_failures)
            self._pending_failures.zero_()
        self._in_step = True
        try:
            super().step()
        finally:
            self._in_step = False

    # ------------------------------------------------------------------ training iterations

    def end_learning_iteration(self, iteration: int) -> None:
        """Refresh the distributions, average the counters across ranks when due, and roll the pool."""
        if self._env.is_evaluating:
            return
        self._iterations_since_sync += 1
        if self._iterations_since_sync >= self.motion_cfg.adaptive_counter_sync_iterations:
            self._iterations_since_sync = 0
            self.sampler.synchronize_counters()
        error: Exception | None = None
        try:
            self.sampler.refresh_probability_snapshot()
            if self._rolling_pool is not None:
                self._rolling_pool.advance(iteration)
        except Exception as caught:
            error = caught
        distributed.raise_collective_error(error, self.device, "Motion pool turnover")

    def resume_after_iteration(self, completed_iteration: int) -> None:
        """Align the counter-sync schedule with a run resumed after ``completed_iteration``."""
        self._iterations_since_sync = (int(completed_iteration) + 1) % self.motion_cfg.adaptive_counter_sync_iterations

    def checkpoint_state(self) -> dict[str, Any]:
        return self.sampler.counter_state()

    def load_checkpoint_state(self, state: dict[str, Any]) -> None:
        """Restore the counters and draw a fresh pool from them; pool membership itself is not checkpointed."""
        error: Exception | None = None
        try:
            self.sampler.load_counter_state(state)
        except Exception as caught:
            error = caught
        distributed.raise_collective_error(error, self.device, "Adaptive sampler restore")
        self._iterations_since_sync = 0
        self.reload_pool()

    def reload_pool(self) -> None:
        """Replace the whole pool with a fresh draw (environments must be reset afterwards)."""
        simulator = self._env.simulator
        body_names = [FAKE_BODY_NAME_ALIASES.get(name, name) for name in simulator.body_names]
        motion = self._draw_and_load_pool(body_names, list(simulator.dof_names))
        self.motion = motion
        self.refresh_motion_caches()
        self.sampler.replace_loaded_pool(motion.motion_start_idx, motion.motion_end_idx, self._loaded_global_ids)
        self._pending_failures.zero_()
        self._suppress_reset_credit = True
        if self._rolling_pool is not None:
            self._rolling_pool.reset_after_full_reload()


__all__ = ["InactiveTimestepsSampler", "TrackerMotionCommand"]
