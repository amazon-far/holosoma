"""Motion loaders of the Holosoma trackers.

``TrackerMotionLoader`` and ``TrackerMultiMotionLoader`` are the core loaders plus what the tracker motion commands
read: per-frame clip boundaries (``motion_ends``, ``motion_idxs``, also read from the motion file), velocities
recomputed from positions within each source clip, the clip file names, threaded loading of the files of a directory
(``motion_load_workers``) and ``TrackerMultiMotionLoader.from_files``, which loads an exact list of clips. They validate
the arrays of every motion file.
"""

from __future__ import annotations

import concurrent.futures
import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
import torch
from loguru import logger

from holosoma.managers.command.terms.wbt import MotionLoader, MultiMotionLoader
from holosoma.utils.rotations import quat_conjugate, quat_mul, quat_to_angle_axis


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


_Loaded = TypeVar("_Loaded")


def _map_motion_files(
    load_one: Callable[[str], _Loaded], motion_files: list[str], workers_cfg: int | None = None
) -> list[_Loaded]:
    """Apply ``load_one`` to every file, preserving input order (threaded unless workers == 1)."""
    workers = _motion_load_workers(len(motion_files), workers_cfg)
    if workers <= 1:
        return [load_one(mf) for mf in motion_files]
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(load_one, motion_files))


def _clip_fps(fps_value: Any, motion_file: str) -> float:
    fps_raw = np.asarray(fps_value)
    if fps_raw.size != 1:
        raise ValueError(f"{motion_file}: fps must be a scalar, got shape {fps_raw.shape}")
    fps = float(fps_raw.item())
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError(f"{motion_file}: fps must be finite and positive, got {fps}")
    return fps


_FRAME_ARRAYS = {
    "joint_vel": "_joint_vel",
    "body_pos_w": "_body_pos_w",
    "body_quat_w": "_body_quat_w",
    "body_lin_vel_w": "_body_lin_vel_w",
    "body_ang_vel_w": "_body_ang_vel_w",
}
_OBJECT_FRAME_ARRAYS = {
    "object_pos_w": "_object_pos_w",
    "object_quat_w": "_object_quat_w",
    "object_lin_vel_w": "_object_lin_vel_w",
}


class TrackerMotionLoader(MotionLoader):
    """``MotionLoader`` with clip boundaries, recomputed velocities and validated arrays (module docstring)."""

    def __init__(
        self,
        motion_file: str,
        robot_body_names: list[str],
        robot_joint_names: list[str],
        device: str = "cpu",
        recompute_velocities_from_positions: bool = False,
    ):
        self._recompute_velocities = recompute_velocities_from_positions
        super().__init__(motion_file, robot_body_names, robot_joint_names, device=device)

    def _post_load(self, data: np.lib.npyio.NpzFile, motion_file: str, device: str) -> None:
        self._motion_filename = Path(motion_file).stem
        self.fps = _clip_fps(self.fps, motion_file)
        num_frames = int(self._joint_pos.shape[0])
        if num_frames == 0:
            raise ValueError(f"{motion_file}: motion must contain at least one frame")
        arrays = {**_FRAME_ARRAYS, **(_OBJECT_FRAME_ARRAYS if self.has_object else {})}
        for name, attribute in arrays.items():
            frames = int(getattr(self, attribute).shape[0])
            if frames != num_frames:
                raise ValueError(f"{motion_file}: {name} has {frames} frames, expected {num_frames}")
        self.motion_ends, self.motion_idxs = self._load_motion_metadata(
            data,
            motion_file=motion_file,
            num_frames=num_frames,
            device=device,
        )
        if self._recompute_velocities:
            self._recompute_velocity_fields(motion_file)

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

    def _recompute_velocity_fields(self, motion_file: str) -> None:
        """Replace stored velocity arrays with finite-difference estimates from positions.

        Each source clip is differentiated independently so a discontinuity
        between concatenated clips cannot create a velocity spike.
        """
        fps = float(self.fps)
        clip_ends = (self.motion_ends.nonzero(as_tuple=False).flatten() + 1).tolist()

        def _finite_difference(values: torch.Tensor) -> torch.Tensor:
            result = torch.zeros_like(values)
            start = 0
            for end in clip_ends:
                clip_length = end - start
                if clip_length >= 2:
                    result[start] = (values[start + 1] - values[start]) * fps
                    result[end - 1] = (values[end - 1] - values[end - 2]) * fps
                if clip_length >= 3:
                    result[start + 1 : end - 1] = (values[start + 2 : end] - values[start : end - 2]) * (fps / 2.0)
                start = end
            return result

        jv_recomputed = _finite_difference(self._joint_pos)
        blv_recomputed = _finite_difference(self._body_pos_w)

        bq = self._body_quat_w
        bav_recomputed = torch.zeros_like(self._body_ang_vel_w)
        start = 0
        for end in clip_ends:
            clip_length = end - start
            if clip_length >= 2:
                # quat_to_angle_axis returns (angle, angle * axis): the second value is already the rotation vector.
                q_rel_start = quat_mul(bq[start + 1], quat_conjugate(bq[start], w_last=True), w_last=True)
                _, rotvec_start = quat_to_angle_axis(q_rel_start)
                bav_recomputed[start] = rotvec_start * fps

                q_rel_end = quat_mul(bq[end - 1], quat_conjugate(bq[end - 2], w_last=True), w_last=True)
                _, rotvec_end = quat_to_angle_axis(q_rel_end)
                bav_recomputed[end - 1] = rotvec_end * fps
            if clip_length >= 3:
                q_rel_middle = quat_mul(
                    bq[start + 2 : end],
                    quat_conjugate(bq[start : end - 2], w_last=True),
                    w_last=True,
                )
                _, rotvec_middle = quat_to_angle_axis(q_rel_middle)
                bav_recomputed[start + 1 : end - 1] = rotvec_middle * (fps / 2.0)
            start = end

        if self._joint_vel.numel() and jv_recomputed.numel():
            old_jv_max = float(self._joint_vel.abs().max())
            new_jv_max = float(jv_recomputed.abs().max())
        else:
            old_jv_max = new_jv_max = 0.0
        if old_jv_max > new_jv_max * 2.0 + 5.0:
            logger.info(
                f"[recompute_velocities] {motion_file}: stored joint_vel disagreed with "
                f"joint_pos delta; max|joint_vel| {old_jv_max:.2f} -> {new_jv_max:.2f} rad/s"
            )

        self._joint_vel = jv_recomputed
        self._body_lin_vel_w = blv_recomputed
        self._body_ang_vel_w = bav_recomputed


class TrackerMultiMotionLoader(MultiMotionLoader):
    """``MultiMotionLoader`` over ``TrackerMotionLoader`` clips, loaded on threads (module docstring)."""

    _recompute_velocities: bool = False
    _load_workers: int | None = None
    _skip_invalid: bool = True

    def __init__(
        self,
        motion_dir: str,
        robot_body_names: list[str],
        robot_joint_names: list[str],
        device: str = "cpu",
        recompute_velocities_from_positions: bool = False,
        load_workers: int | None = None,
    ):
        self._recompute_velocities = recompute_velocities_from_positions
        self._load_workers = load_workers
        super().__init__(motion_dir, robot_body_names, robot_joint_names, device=device)

    @classmethod
    def from_files(
        cls,
        motion_files: Sequence[str],
        robot_body_names: list[str],
        robot_joint_names: list[str],
        device: str = "cpu",
        recompute_velocities_from_positions: bool = False,
        load_workers: int | None = None,
    ) -> TrackerMultiMotionLoader:
        """Load exactly ``motion_files``, in order: motion id ``i`` is file ``i`` and a repeated file is a separate
        clip. Unlike a directory load, a file that cannot be loaded raises instead of being skipped."""
        if not motion_files:
            raise ValueError("from_files needs at least one motion file")
        loader = cls.__new__(cls)
        loader._recompute_velocities = recompute_velocities_from_positions
        loader._load_workers = load_workers
        loader._skip_invalid = False
        loader._load_clips(list(motion_files), robot_body_names, robot_joint_names, device=device)
        return loader

    def _load_clip(
        self, motion_file: str, robot_body_names: list[str], robot_joint_names: list[str], device: str
    ) -> TrackerMotionLoader:
        return TrackerMotionLoader(
            motion_file,
            robot_body_names,
            robot_joint_names,
            device=device,
            recompute_velocities_from_positions=self._recompute_velocities,
        )

    def _load_clip_list(
        self, motion_files: list[str], robot_body_names: list[str], robot_joint_names: list[str], device: str
    ) -> list[TrackerMotionLoader]:
        def _load_one(mf: str) -> TrackerMotionLoader | Exception:
            try:
                return self._load_clip(mf, robot_body_names, robot_joint_names, device)
            except (KeyError, AssertionError, ValueError) as e:
                return e

        loaders: list[TrackerMotionLoader] = []
        skipped = 0
        for mf, loaded in zip(
            motion_files, _map_motion_files(_load_one, motion_files, self._load_workers), strict=True
        ):
            if isinstance(loaded, Exception):
                if not self._skip_invalid:
                    raise ValueError(f"MultiMotionLoader: cannot load {mf}: {loaded}") from loaded
                # Skip files with incompatible format (e.g., missing body_names, wrong body count)
                skipped += 1
                if skipped <= 3:
                    logger.warning(f"MultiMotionLoader: skipping {mf}: {loaded}")
                continue
            loaders.append(loaded)
        if skipped > 3:
            logger.warning(f"MultiMotionLoader: skipped {skipped} files total due to format issues")
        if not loaders:
            raise ValueError(f"No compatible motion files found (skipped {skipped})")
        expected_fps = loaders[0].fps
        mismatched_fps = [loader for loader in loaders if not np.isclose(loader.fps, expected_fps)]
        if mismatched_fps:
            sample = ", ".join(f"{ld._motion_filename}={ld.fps:g}" for ld in mismatched_fps[:3])
            raise ValueError(f"All motion files must use the same fps ({expected_fps:g}); mismatches: {sample}")
        return loaders

    def _post_load(self, loaders: Sequence[Any]) -> None:
        self._motion_filenames = [loader._motion_filename for loader in loaders]
        # Per-frame clip-end markers and per-frame source-clip index.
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
