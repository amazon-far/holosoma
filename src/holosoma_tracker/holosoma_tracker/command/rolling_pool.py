"""Rolling turnover of a rank's motion pool.

- Rate: after completed iteration ``s`` the pool has retired ``floor((s + 1) * pool_size / interval)`` clips in total,
  so every iteration retires its share and any ``interval`` consecutive iterations retire exactly ``pool_size`` clips.
- Order: oldest first (first in, first out over load order). Every clip therefore stays in the sampling distribution
  for one interval; the initial pool is an i.i.d. draw, so its order is random.
- No reset: a retired clip leaves the sampling distribution at once but stays loaded ("draining") until no environment
  is on it. Environments finish their episodes on it and draw a new clip at their own reset, so the sampling pool
  always holds exactly ``pool_size`` clips.
- Replacements are drawn like the initial pool (with replacement, from the corpus distribution) and get the same
  load-time augmentations, with upper-body donors drawn from the non-recipient clips of the pool and the new batch.
- I/O: the batch for iteration ``t + 1`` is drawn at the end of iteration ``t`` and read by a background thread
  during the next rollout, then augmented and spliced in at the end of iteration ``t + 1``.
"""

from __future__ import annotations

import dataclasses
from concurrent.futures import Future, ThreadPoolExecutor
from typing import TYPE_CHECKING

import numpy as np
import torch
from loguru import logger

from holosoma.managers.command.terms.wbt import FAKE_BODY_NAME_ALIASES
from holosoma_tracker.command.augmentation import UpperBodyReplacer, freeze_frames, recompute_velocities
from holosoma_tracker.command.loader import TrackerMultiMotionLoader

if TYPE_CHECKING:
    from holosoma_tracker.command.corpus import MotionCorpus
    from holosoma_tracker.command.motion_command import TrackerMotionCommand
    from holosoma_tracker.command.sampler import CorpusPoolSampler

FRAME_FIELDS = (
    "_joint_pos",
    "_joint_vel",
    "_body_pos_w",
    "_body_quat_w",
    "_body_lin_vel_w",
    "_body_ang_vel_w",
    "motion_ends",
)
OBJECT_FRAME_FIELDS = ("_object_pos_w", "_object_quat_w", "_object_lin_vel_w")
BOUNDARY_FIELDS = ("_motion_start_idx", "_motion_end_idx", "motion_idxs")
ROBOT_INDEX_FIELDS = ("_body_indexes", "_joint_indexes")
"""Robot body and joint maps of the loader, shared by all its clips."""


def retirement_quota(completed_iteration: int, pool_size: int, interval: int) -> int:
    """Clips to retire after ``completed_iteration``; any ``interval`` consecutive quotas sum to ``pool_size``."""
    if pool_size <= 0 or interval <= 0:
        raise ValueError("the rolling refresh needs a positive pool size and interval")
    step = int(completed_iteration) + 1
    if step <= 0:
        raise ValueError(f"completed_iteration must be at least 0, got {completed_iteration}")
    return (step * pool_size) // interval - ((step - 1) * pool_size) // interval


@dataclasses.dataclass
class _Batch:
    target_iteration: int
    global_ids: torch.Tensor
    recipients: list[int] = dataclasses.field(default_factory=list)
    donor_ids: list[int] = dataclasses.field(default_factory=list)
    offset_seeds: list[int] = dataclasses.field(default_factory=list)
    future: Future[tuple[TrackerMultiMotionLoader, TrackerMultiMotionLoader | None]] | None = None


def load_clips_cpu(paths: list[str], body_names: list[str], dof_names: list[str]) -> TrackerMultiMotionLoader:
    """Load clips into CPU memory, in order and with repeats; velocities are recomputed after augmentation."""
    return TrackerMultiMotionLoader.from_files(paths, body_names, dof_names, device="cpu")


def move_to_device(loader: TrackerMultiMotionLoader, device: str) -> TrackerMultiMotionLoader:
    for name, value in list(vars(loader).items()):
        if isinstance(value, torch.Tensor):
            setattr(loader, name, value.to(device))
    return loader


def splice_pool(
    motion: TrackerMultiMotionLoader,
    keep: torch.Tensor,
    keep_frames: torch.Tensor,
    batch: TrackerMultiMotionLoader | None,
) -> TrackerMultiMotionLoader:
    """A new loader with the kept clips of ``motion`` followed by the clips of ``batch``."""
    frame_count = int(motion._joint_pos.shape[0])
    motion_count = int(motion.num_motions)
    frame_fields = FRAME_FIELDS + (OBJECT_FRAME_FIELDS if motion.has_object else ())
    handled = set(frame_fields) | set(OBJECT_FRAME_FIELDS) | set(BOUNDARY_FIELDS) | set(ROBOT_INDEX_FIELDS)
    unknown = sorted(
        name
        for name, value in vars(motion).items()
        if name not in handled
        and isinstance(value, torch.Tensor)
        and value.ndim > 0
        and int(value.shape[0]) in {frame_count, motion_count}
    )
    if unknown:
        raise NotImplementedError(f"the rolling refresh cannot splice the per-frame or per-clip fields {unknown}")

    spliced = TrackerMultiMotionLoader.__new__(TrackerMultiMotionLoader)
    spliced.__dict__.update(motion.__dict__)
    for name in frame_fields:
        kept = getattr(motion, name)[keep_frames]
        setattr(spliced, name, kept if batch is None else torch.cat((kept, getattr(batch, name).to(kept.device))))
    lengths = (motion._motion_end_idx - motion._motion_start_idx)[keep]
    names = [name for name, kept_slot in zip(motion.motion_filenames, keep.tolist(), strict=False) if kept_slot]
    if batch is not None:
        lengths = torch.cat((lengths, (batch._motion_end_idx - batch._motion_start_idx).to(lengths.device)))
        names += list(batch.motion_filenames)
    ends = lengths.cumsum(0)
    spliced._motion_end_idx = ends
    spliced._motion_start_idx = ends - lengths
    spliced._num_motions = int(lengths.numel())
    spliced._motion_filenames = names
    spliced.motion_idxs = torch.repeat_interleave(
        torch.arange(spliced._num_motions, dtype=torch.long, device=lengths.device), lengths
    )
    spliced.time_step_total = int(spliced._joint_pos.shape[0])
    return spliced


class RollingMotionPool:
    """Rolling turnover of a ``TrackerMotionCommand``'s pool (see the module docstring)."""

    def __init__(
        self,
        command: TrackerMotionCommand,
        sampler: CorpusPoolSampler,
        corpus: MotionCorpus,
        *,
        interval: int,
        prefetch: bool = True,
    ) -> None:
        self.command = command
        self.sampler = sampler
        self.corpus = corpus
        self.pool_size = int(command.motion_cfg.adaptive_active_motion_pool_size)
        self.interval = int(interval)
        simulator = command._env.simulator
        self._body_names = [FAKE_BODY_NAME_ALIASES.get(name, name) for name in simulator.body_names]
        self._dof_names = list(simulator.dof_names)
        self._recipient = corpus.recipient_mask(command.motion_cfg.upper_body_replacement_recipient_filename_regex)
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rolling-pool") if prefetch else None
        self._pending: _Batch | None = None
        self.retired_total = 0
        self.evicted_total = 0
        self.reset_after_full_reload()

    def reset_after_full_reload(self) -> None:
        """A full load (start of training, resume) restarts the turnover order on the fresh pool."""
        self._discard_pending()
        loaded = int(self.command.motion.num_motions)
        self.birth = torch.full((loaded,), -1, dtype=torch.long)
        self.sampling = torch.ones(loaded, dtype=torch.bool)

    def _discard_pending(self) -> None:
        pending, self._pending = self._pending, None
        if pending is not None and pending.future is not None:
            try:
                pending.future.result()
            except Exception as error:
                logger.warning(f"Discarded rolling pool batch for iteration {pending.target_iteration} failed: {error}")

    # ------------------------------------------------------------------ per iteration

    def advance(self, completed_iteration: int) -> None:
        quota = retirement_quota(completed_iteration, self.pool_size, self.interval)
        batch = self._pending
        self._pending = None
        if batch is None or batch.target_iteration != completed_iteration:
            if batch is not None:
                self._pending = batch
                self._discard_pending()
            batch = self._draw(completed_iteration, quota)
            self._start_load(batch)
        if int(batch.global_ids.numel()) != quota:
            raise RuntimeError(f"the rolling batch has {int(batch.global_ids.numel())} clips, the quota is {quota}")
        self._install(batch, completed_iteration)
        if self._executor is not None:
            following = completed_iteration + 1
            self._pending = self._draw(following, retirement_quota(following, self.pool_size, self.interval))
            self._start_load(self._pending)

    # ------------------------------------------------------------------ draw and load

    def _draw(self, target_iteration: int, count: int) -> _Batch:
        if count <= 0:
            return _Batch(target_iteration, torch.zeros(0, dtype=torch.long))
        batch = _Batch(target_iteration, self.sampler.draw_clips(count).detach().cpu())
        self._plan_upper_bodies(batch)
        return batch

    def _plan_upper_bodies(self, batch: _Batch) -> None:
        probability = float(self.command.motion_cfg.upper_body_replacement_prob)
        if probability == 0.0:
            return
        batch_ids = batch.global_ids.tolist()
        batch.recipients = [
            index for index, clip in enumerate(batch_ids) if self._recipient[clip] and np.random.random() < probability
        ]
        if not batch.recipients:
            return
        resident = self.sampler.loaded_global_motion_ids.detach().cpu()[self.sampling].tolist()
        occurrences = resident + batch_ids
        donors = [clip for clip in occurrences if not self._recipient[clip]]
        if not donors:
            chosen = {len(resident) + index for index in batch.recipients}
            donors = [clip for index, clip in enumerate(occurrences) if index not in chosen]
            logger.warning(f"The rolling pool has no non-recipient donors; using {len(donors)} unselected clips")
        if not donors:
            raise RuntimeError("upper-body replacement selected every clip of the pool")
        for _ in batch.recipients:
            batch.donor_ids.append(donors[int(np.random.randint(0, len(donors)))])
            batch.offset_seeds.append(int(np.random.randint(0, np.iinfo(np.int64).max)))

    def _load(self, batch: _Batch) -> tuple[TrackerMultiMotionLoader, TrackerMultiMotionLoader | None]:
        clips = load_clips_cpu(
            [self.corpus.path(i) for i in batch.global_ids.tolist()], self._body_names, self._dof_names
        )
        donors = None
        if batch.donor_ids:
            donors = load_clips_cpu([self.corpus.path(i) for i in batch.donor_ids], self._body_names, self._dof_names)
        return clips, donors

    def _start_load(self, batch: _Batch) -> None:
        if batch.global_ids.numel() == 0:
            return
        if self._executor is None:
            completed: Future[tuple[TrackerMultiMotionLoader, TrackerMultiMotionLoader | None]] = Future()
            completed.set_result(self._load(batch))
            batch.future = completed
        else:
            batch.future = self._executor.submit(self._load, batch)

    # ------------------------------------------------------------------ install

    def _prepare(self, batch: _Batch) -> TrackerMultiMotionLoader:
        command = self.command
        assert batch.future is not None
        clips, donors = batch.future.result()
        clips = move_to_device(clips, command.device)
        expected = self.sampler.corpus_motion_lengths[batch.global_ids.to(self.sampler.device)]
        if not torch.equal((clips.motion_end_idx - clips.motion_start_idx).to(expected.device), expected):
            raise RuntimeError("the rolling batch frame counts do not match the corpus")
        pool = command._pool()
        if not np.isclose(float(clips.fps), float(pool.fps)):
            raise RuntimeError(f"the rolling batch runs at {clips.fps} fps, the pool at {pool.fps}")
        if not torch.equal(clips._joint_indexes.cpu(), pool._joint_indexes.cpu()) or not torch.equal(
            clips._body_indexes.cpu(), pool._body_indexes.cpu()
        ):
            raise RuntimeError("the rolling batch joint or body layout does not match the pool")
        if bool(clips.has_object) != bool(pool.has_object):
            raise RuntimeError("the rolling batch object tracking does not match the pool")
        if batch.recipients:
            if donors is None:
                raise RuntimeError("the rolling batch planned upper-body replacements without donors")
            donors = move_to_device(donors, command.device)
            simulator = command._env.simulator
            replacer = UpperBodyReplacer(clips, list(simulator.dof_names), list(simulator.body_names))
            for donor_index, (recipient, seed) in enumerate(zip(batch.recipients, batch.offset_seeds, strict=False)):
                replacer.replace(clips, recipient, donors, donor_index, seed)
        if not command._env.is_evaluating:
            config = command.motion_cfg
            freeze_frames(clips, config.freeze_frame_aug_prob, loader_workers=config.freeze_frame_loader_workers)
        recompute_velocities(clips)
        return clips

    def _install(self, batch: _Batch, completed_iteration: int) -> None:
        command = self.command
        motion = command._pool()
        loaded = int(motion.num_motions)
        count = int(batch.global_ids.numel())

        # 1. Retire the oldest sampled slots (load iteration, then slot order).
        candidates = torch.nonzero(self.sampling, as_tuple=False).flatten()
        order = torch.argsort(self.birth[candidates] * (loaded + 1) + candidates, stable=True)
        retired = candidates[order[:count]]
        sampling = self.sampling.clone()
        sampling[retired] = False

        # 2. Evict retired slots no environment is on any more.
        occupied = torch.bincount(command.motion_ids.detach().cpu(), minlength=loaded) > 0
        evict = ~sampling & ~occupied
        self.retired_total += int(retired.numel())
        if count == 0 and not bool(evict.any()):
            self.sampling = sampling
            return

        batch_motion = self._prepare(batch) if count > 0 else None
        keep = ~evict
        keep_device = keep.to(motion.motion_idxs.device)
        keep_frames = keep_device[motion.motion_idxs]
        new_motion = splice_pool(motion, keep_device, keep_frames, batch_motion)

        # 3. Move every environment to its clip's new slot and frame without resetting it.
        slot_ids = command.motion_ids.to(keep_device.device)
        if not bool(keep_device[slot_ids].all()):
            raise RuntimeError("the rolling refresh would evict a clip an environment is on")
        old_to_new = torch.cumsum(keep_device.long(), 0) - 1
        local_steps = command.time_steps.to(keep_device.device) - motion.motion_start_idx[slot_ids]
        new_slot_ids = old_to_new[slot_ids]
        new_time_steps = new_motion.motion_start_idx[new_slot_ids] + local_steps
        new_global_ids = torch.cat(
            (
                self.sampler.loaded_global_motion_ids[keep.to(self.sampler.device)],
                batch.global_ids.to(self.sampler.device),
            )
        )
        new_sampling = torch.cat((sampling[keep], torch.ones(count, dtype=torch.bool)))

        command.motion = new_motion
        with torch.inference_mode(False):
            command.motion_ids.copy_(new_slot_ids.to(command.motion_ids.device))
            command.time_steps.copy_(new_time_steps.to(command.time_steps.device))
        command.refresh_motion_caches()
        self.sampler.replace_loaded_pool(
            new_motion.motion_start_idx,
            new_motion.motion_end_idx,
            new_global_ids,
            sampling_mask=new_sampling.to(self.sampler.device),
        )

        self.birth = torch.cat((self.birth[keep], torch.full((count,), completed_iteration, dtype=torch.long)))
        self.sampling = new_sampling
        self.evicted_total += int(evict.sum())


__all__ = ["RollingMotionPool", "load_clips_cpu", "retirement_quota", "splice_pool"]
