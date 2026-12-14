"""Motion command of the Holosoma trackers: a per-rank pool of clips drawn adaptively from the whole corpus.

At setup each rank reads the corpus metadata, draws ``adaptive_active_motion_pool_size`` clips with replacement from
the corpus distribution of a ``FailureAdaptiveSampler``, loads them and applies the load-time augmentations:
upper-body replacement of recipient clips, freeze-frame, and velocities re-derived from the augmented poses. Resets
draw a clip, a bin and a frame from the pool. Every environment step credits a visit to each environment's bin, and a
failed episode's failure to the bin the environment resets into, not the bin it failed in: the released Holosoma-Local
checkpoints trained with this credit. At the end of every training iteration the
distributions are refreshed from the counters, the counters are averaged across ranks every
``adaptive_counter_sync_iterations``, and the pool rolls over a slice of its clips (``RollingMotionPool``).
"""

from __future__ import annotations

import dataclasses
from typing import Any

import torch
from loguru import logger

from holosoma.managers.command.terms.wbt import FAKE_BODY_NAME_ALIASES
from holosoma_tracker import distributed
from holosoma_tracker.command.augmentation import (
    UpperBodyReplacer,
    freeze_frames,
    plan_upper_body_replacements,
    recompute_velocities,
)
from holosoma_tracker.command.base import TrackerMotionCommandBase
from holosoma_tracker.command.config import TrackerMotionConfig
from holosoma_tracker.command.corpus import MotionCorpus
from holosoma_tracker.command.loader import TrackerMotionLoader, TrackerMultiMotionLoader
from holosoma_tracker.command.oversample import clip_prior
from holosoma_tracker.command.rolling_pool import RollingMotionPool
from holosoma_tracker.command.sampler import FailureAdaptiveSampler

COUNTER_STATE_VERSION = 1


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
        # The corpus sampler replaces the core's whole-motion sampler, which saved configs may still turn on.
        motion_config = dataclasses.replace(motion_config, use_adaptive_timesteps_sampler=False)
        super().__init__(dataclasses.replace(cfg, params={**cfg.params, "motion_config": motion_config}), env)
        self._rolling_pool: RollingMotionPool | None = None

    # ------------------------------------------------------------------ setup

    def setup(self) -> None:
        if not self.motion_cfg.motion_dir:
            raise ValueError(f"{type(self).__name__} motion config: motion_dir must name the corpus directory")
        super().setup()
        self.install_pool(self._pool(), self._loaded_global_ids)
        self._pending_failures = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._slot_errors = torch.zeros((), dtype=torch.bool, device=self.device)
        self._in_step = False
        self._suppress_reset_credit = False
        self._iterations_since_sync = 0
        if self.corpus.num_clips > self.motion_cfg.adaptive_active_motion_pool_size:
            self._rolling_pool = RollingMotionPool(
                self, self.sampler, self.corpus, interval=self.motion_cfg.adaptive_motion_pool_resample_iterations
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
        self.sampler = FailureAdaptiveSampler(
            self.corpus.motion_lengths,
            bin_size_frames=cfg.adaptive_bin_size_frames,
            uniform_ratio=cfg.adaptive_uniform_ratio,
            failure_rate_max_over_mean=cfg.failure_rate_max_over_mean,
            initial_count=cfg.adaptive_init_num_failures,
            pre_failure_window_frames=cfg.adaptive_pre_failure_window_frames,
            device=self.device,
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
            global_ids = self.sampler.draw_clips(pool_size, self.sampler.initial_clip_probabilities())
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
                chosen, donors, seeds = plan_upper_body_replacements(
                    recipient, probability, list(range(len(recipient))), recipient
                )
                replacer = UpperBodyReplacer(motion, robot_joint_names, list(self._env.simulator.body_names))
                for slot, donor, seed in zip(chosen, donors, seeds, strict=True):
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

    def install_pool(
        self, motion: TrackerMultiMotionLoader, global_ids: torch.Tensor, sampling_mask: torch.Tensor | None = None
    ) -> None:
        """Make ``motion``, whose slot ``i`` is corpus clip ``global_ids[i]``, the sampler's pool; ``sampling_mask``
        keeps slots loaded but out of the reset distribution."""
        lengths = (motion.motion_end_idx - motion.motion_start_idx).to(self.sampler.device)
        global_ids = global_ids.to(device=self.sampler.device, dtype=torch.long)
        if lengths.shape != global_ids.shape:
            raise ValueError("pool boundaries and corpus ids must be matching vectors")
        if bool(torch.any(global_ids < 0)) or bool(torch.any(global_ids >= self.sampler.num_motions)):
            raise ValueError("the pool contains an out-of-range corpus clip id")
        if not torch.equal(lengths, self.sampler.motion_lengths[global_ids]):
            raise ValueError("pool clip lengths do not match the corpus frame counts")
        self.sampler.set_pool(global_ids, sampling_mask)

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
            # Credited at the next step, to the bin the environment resets into (module docstring).
            had_episode = self._env._pending_episode_lengths[env_ids] > 0
            self._pending_failures[env_ids] = self._terminated_at_reset(env_ids) & had_episode
        super().reset(env_ids)

    def _sample_motion_frames(self, env_ids: torch.Tensor) -> None:
        slots, local_steps = self.sampler.sample(env_ids.numel())
        if self._env.is_evaluating:
            slots = env_ids % self.motion.num_motions
            local_steps = torch.zeros_like(local_steps)
        self.motion_ids[env_ids] = slots
        start_idx = self.motion.motion_start_idx[slots]
        self.time_steps[env_ids] = start_idx + local_steps
        # A reset may start on its clip's last frame: an end index past the clip keeps the hook's last-frame clamp off,
        # so only its start-at-first-frame draw applies (as the released checkpoints trained).
        self._finish_reset_time_steps(env_ids, start_idx, self.motion.motion_end_idx[slots] + 1)

    def step(self) -> None:
        if not self._env.is_evaluating:
            self._record_exposure(self._pending_failures)
            self._pending_failures.zero_()
        self._in_step = True
        try:
            super().step()
        finally:
            self._in_step = False

    # ------------------------------------------------------------------ training iterations

    def _record_exposure(self, failed: torch.Tensor) -> None:
        """Credit this step's exposure (and ``failed``) to every environment's bin; an out-of-range slot is clamped
        and raised at the next counter read."""
        pool = self.sampler.pool_clip_ids
        assert pool is not None
        slots = self.motion_ids
        self._slot_errors |= ((slots < 0) | (slots >= pool.numel())).any()
        clips = pool[slots.clamp(0, pool.numel() - 1)]
        self.sampler.record(clips, self.time_steps - self.motion.motion_start_idx[slots], failed)

    def _raise_range_errors(self) -> None:
        if bool(self._slot_errors):
            raise ValueError("the sampler was credited an out-of-range pool slot")
        self.sampler.raise_range_errors()

    def update_metrics(self) -> None:
        super().update_metrics()
        stats = self.sampler.stats()
        self.metrics["motion/two_layer_motion_entropy"] = stats["motion_sampling_entropy"]
        self.metrics["motion/two_layer_motion_top1_prob"] = stats["motion_sampling_top1_prob"]
        self.metrics["motion/two_layer_motion_top1_id"] = stats["motion_sampling_top1_id"]

    def end_learning_iteration(self, iteration: int) -> None:
        """Refresh the distributions, average the counters across ranks when due, and roll the pool."""
        if self._env.is_evaluating:
            return
        self._iterations_since_sync += 1
        error: Exception | None = None
        if self._iterations_since_sync >= self.motion_cfg.adaptive_counter_sync_iterations:
            self._iterations_since_sync = 0
            try:
                self._raise_range_errors()
            except ValueError as caught:
                error = caught
            distributed.raise_collective_error(error, self.device, "Adaptive sampler credit")
            self.sampler.synchronize()
        error = None
        try:
            self.sampler.refresh()
            if self._rolling_pool is not None:
                self._rolling_pool.advance(iteration)
        except Exception as caught:
            error = caught
        distributed.raise_collective_error(error, self.device, "Motion pool turnover")

    def resume_after_iteration(self, completed_iteration: int) -> None:
        """Align the counter-sync schedule with a run resumed after ``completed_iteration``."""
        self._iterations_since_sync = (int(completed_iteration) + 1) % self.motion_cfg.adaptive_counter_sync_iterations

    def state_dict(self) -> dict[str, Any]:
        self._raise_range_errors()
        sampler = self.sampler
        return {
            "version": COUNTER_STATE_VERSION,
            "catalog_fingerprint": self.corpus.fingerprint,
            "corpus_motion_lengths": sampler.motion_lengths.detach().cpu().clone(),
            "bin_episode_counts": sampler.bin_exposures.detach().cpu().clone(),
            "bin_failure_counts": sampler.bin_failures.detach().cpu().clone(),
            "motion_failure_counts": sampler.motion_failures.detach().cpu().clone(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore the counters and draw a fresh pool from them; pool membership itself is not checkpointed."""
        error: Exception | None = None
        try:
            if int(state.get("version", 0)) != COUNTER_STATE_VERSION:
                raise RuntimeError("unsupported adaptive sampler checkpoint version")
            if int(state.get("catalog_fingerprint", -1)) != self.corpus.fingerprint:
                raise RuntimeError("the checkpointed sampler counters belong to a different motion catalog")
            lengths = torch.as_tensor(state["corpus_motion_lengths"], dtype=torch.long, device=self.device)
            if not torch.equal(lengths, self.sampler.motion_lengths):
                raise RuntimeError("the checkpointed sampler counters belong to clips of different lengths")
            self.sampler.load_counters(
                state["bin_episode_counts"], state["bin_failure_counts"], state["motion_failure_counts"]
            )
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
        self.install_pool(motion, self._loaded_global_ids)
        self._pending_failures.zero_()
        self._suppress_reset_credit = True
        if self._rolling_pool is not None:
            self._rolling_pool.reset_after_full_reload()


__all__ = ["COUNTER_STATE_VERSION", "TrackerMotionCommand"]
