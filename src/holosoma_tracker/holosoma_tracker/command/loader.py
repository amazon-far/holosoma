"""Motion loaders of the Holosoma trackers.

``TrackerMotionLoader`` and ``TrackerMultiMotionLoader`` are the core loaders plus what the tracker motion commands
read: per-frame clip boundaries (``motion_ends``, ``motion_idxs``, also read from the motion file), the clip file
names, threaded loading of the files of a directory (``motion_load_workers``) and
``TrackerMultiMotionLoader.from_files``, which loads an exact list of clips. They validate the arrays of every motion
file.
"""

from __future__ import annotations

import concurrent.futures
import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch

from holosoma.managers.command.terms.wbt import MotionLoader, MultiMotionLoader
from holosoma_tracker.command.corpus import CLIP_FRAME_ARRAYS, OBJECT_FRAME_ARRAYS


def _motion_load_workers(num_files: int, configured: int | None = None) -> int:
    """Thread count for per-file motion loading; ``configured=1`` forces the serial path.

    By default the node's CPUs are divided among its local ranks (torchrun ``LOCAL_WORLD_SIZE``), between 4 and 32
    threads per rank, so ranks sharing a node do not oversubscribe it while they load.
    """
    if configured is not None:
        workers = configured
    else:
        cpus = os.cpu_count() or 1
        try:
            local_ranks = max(1, int(os.environ.get("LOCAL_WORLD_SIZE", "1")))
        except ValueError:
            local_ranks = 1
        workers = min(32, max(4, cpus // local_ranks))
    return max(1, min(workers, num_files))


def _clip_fps(fps_value: Any, motion_file: str) -> float:
    fps_raw = np.asarray(fps_value)
    if fps_raw.size != 1:
        raise ValueError(f"{motion_file}: fps must be a scalar, got shape {fps_raw.shape}")
    fps = float(fps_raw.item())
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError(f"{motion_file}: fps must be finite and positive, got {fps}")
    return fps


class TrackerMotionLoader(MotionLoader):
    """``MotionLoader`` with clip boundaries and validated arrays (module docstring)."""

    def _post_load(self, data: np.lib.npyio.NpzFile, motion_file: str, device: str) -> None:
        self._motion_filename = Path(motion_file).stem
        self.fps = _clip_fps(self.fps, motion_file)
        num_frames = int(self._joint_pos.shape[0])
        if num_frames == 0:
            raise ValueError(f"{motion_file}: motion must contain at least one frame")
        for name in CLIP_FRAME_ARRAYS + (OBJECT_FRAME_ARRAYS if self.has_object else ()):
            frames = int(getattr(self, f"_{name}").shape[0])
            if frames != num_frames:
                raise ValueError(f"{motion_file}: {name} has {frames} frames, expected {num_frames}")
        self.motion_ends, self.motion_idxs = self._load_motion_metadata(
            data,
            motion_file=motion_file,
            num_frames=num_frames,
            device=device,
        )

    @staticmethod
    def _load_motion_metadata(
        data: np.lib.npyio.NpzFile,
        *,
        motion_file: str,
        num_frames: int,
        device: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Validate per-frame source-clip metadata from a motion archive."""
        if "motion_ends" in data.files:
            raw_ends = np.asarray(data["motion_ends"])
            if raw_ends.ndim != 1 or raw_ends.shape[0] != num_frames:
                raise ValueError(f"{motion_file}: motion_ends must have shape ({num_frames},), got {raw_ends.shape}")
            if not np.all(np.isin(raw_ends, (0, 1, False, True))):
                raise ValueError(f"{motion_file}: motion_ends must contain only boolean values")
            motion_ends = raw_ends.astype(bool, copy=False)
            if not motion_ends[-1]:
                raise ValueError(f"{motion_file}: motion_ends must mark the final frame")
        else:
            motion_ends = np.zeros(num_frames, dtype=bool)
            motion_ends[-1] = True

        if "motion_idxs" in data.files:
            raw_idxs = np.asarray(data["motion_idxs"])
            if raw_idxs.ndim != 1 or raw_idxs.shape[0] != num_frames:
                raise ValueError(f"{motion_file}: motion_idxs must have shape ({num_frames},), got {raw_idxs.shape}")
            if not np.issubdtype(raw_idxs.dtype, np.integer) or np.issubdtype(raw_idxs.dtype, np.bool_):
                raise ValueError(f"{motion_file}: motion_idxs must contain integers, got {raw_idxs.dtype}")
            if np.any(raw_idxs < 0):
                raise ValueError(f"{motion_file}: motion_idxs must be non-negative")
            motion_idxs = raw_idxs.astype(np.int64, copy=False)
            changed_after = np.flatnonzero(motion_idxs[1:] != motion_idxs[:-1])
            if changed_after.size and not np.all(motion_ends[changed_after]):
                raise ValueError(f"{motion_file}: motion_idxs may change only after a frame marked in motion_ends")
        else:
            motion_idxs = np.zeros(num_frames, dtype=np.int64)

        return (
            torch.as_tensor(motion_ends.copy(), dtype=torch.bool, device=device),
            torch.as_tensor(motion_idxs.copy(), dtype=torch.long, device=device),
        )

    @property
    def motion_filenames(self) -> list[str]:
        return [self._motion_filename]


class TrackerMultiMotionLoader(MultiMotionLoader):
    """``MultiMotionLoader`` over ``TrackerMotionLoader`` clips, loaded on threads (module docstring)."""

    _load_workers: int | None = None

    def __init__(
        self,
        motion_dir: str,
        robot_body_names: list[str],
        robot_joint_names: list[str],
        device: str = "cpu",
        load_workers: int | None = None,
    ):
        self._load_workers = load_workers
        super().__init__(motion_dir, robot_body_names, robot_joint_names, device=device)

    @classmethod
    def from_files(
        cls,
        motion_files: Sequence[str],
        robot_body_names: list[str],
        robot_joint_names: list[str],
        device: str = "cpu",
        load_workers: int | None = None,
    ) -> TrackerMultiMotionLoader:
        """Load exactly ``motion_files``, in order: motion id ``i`` is file ``i`` and a repeated file is a separate
        clip. Unlike a directory load, a file that cannot be loaded raises instead of being skipped."""
        if not motion_files:
            raise ValueError("from_files needs at least one motion file")
        loader = cls.__new__(cls)
        loader._load_workers = load_workers
        loader._skip_invalid = False
        loader._load_clips(list(motion_files), robot_body_names, robot_joint_names, device=device)
        return loader

    def _load_clip(
        self, motion_file: str, robot_body_names: list[str], robot_joint_names: list[str], device: str
    ) -> TrackerMotionLoader:
        return TrackerMotionLoader(motion_file, robot_body_names, robot_joint_names, device=device)

    def _map_motion_files(self, load_one: Callable[[str], Any], motion_files: list[str]) -> list[Any]:
        """``load_one`` of every file, in order, on ``_motion_load_workers`` threads (serially for one)."""
        workers = _motion_load_workers(len(motion_files), self._load_workers)
        if workers <= 1:
            return [load_one(mf) for mf in motion_files]
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(load_one, motion_files))

    def _load_clip_list(
        self, motion_files: list[str], robot_body_names: list[str], robot_joint_names: list[str], device: str
    ) -> Sequence[MotionLoader]:
        loaders = super()._load_clip_list(motion_files, robot_body_names, robot_joint_names, device)
        expected_fps = loaders[0].fps
        mismatched_fps = [loader for loader in loaders if not np.isclose(loader.fps, expected_fps)]
        if mismatched_fps:
            sample = ", ".join(
                f"{cast('TrackerMotionLoader', ld)._motion_filename}={ld.fps:g}" for ld in mismatched_fps[:3]
            )
            raise ValueError(f"All motion files must use the same fps ({expected_fps:g}); mismatches: {sample}")
        return loaders

    def _post_load(self, loaders: Sequence[Any]) -> None:
        self._motion_filenames = [loader._motion_filename for loader in loaders]
        self.motion_ends = torch.cat([ld.motion_ends for ld in loaders], dim=0)
        device = self.motion_ends.device
        self.motion_idxs = torch.cat(
            [torch.full((ld.time_step_total,), i, dtype=torch.long, device=device) for i, ld in enumerate(loaders)],
            dim=0,
        )

    @property
    def motion_filenames(self) -> list[str]:
        """Return filename stems aligned with motion ids."""
        return self._motion_filenames


__all__ = ["TrackerMotionLoader", "TrackerMultiMotionLoader"]
