"""Motion loaders of the Holosoma trackers.

``TrackerMotionLoader`` and ``TrackerMultiMotionLoader`` extend the core loaders with what the tracker motion commands
read: per-frame clip boundaries (``motion_ends``, ``motion_idxs``, also read from the motion file), velocities
recomputed from positions within each source clip, the clip file names, time-step-first joint gathers, threaded loading
of the files of a directory (``motion_load_workers``) and ``TrackerMultiMotionLoader.from_files``, which loads an exact
list of clips. They validate the arrays of every motion file.
"""

from __future__ import annotations

import concurrent.futures
import os
from collections.abc import Callable, Sequence
from glob import has_magic
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
import torch
from loguru import logger

from holosoma.managers.command.terms.wbt import MotionLoader, MultiMotionLoader
from holosoma.utils.file_cache import cached_open
from holosoma.utils.path import resolve_data_file_path, resolve_paths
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


def _concat_motion_frames(loaders: list[Any], attr_name: str, total_frames: int) -> torch.Tensor:
    """torch.cat along frames into one preallocated tensor, releasing each source as it is copied."""
    first = getattr(loaders[0], attr_name)
    out = torch.empty((total_frames, *first.shape[1:]), dtype=first.dtype, device=first.device)
    offset = 0
    for ld in loaders:
        src = getattr(ld, attr_name)
        if src.shape[1:] != out.shape[1:] or src.dtype != out.dtype:
            raise RuntimeError(
                f"Sizes of tensors must match for {attr_name}: got {tuple(src.shape)}, "
                f"expected (*, {tuple(out.shape[1:])})"
            )
        out[offset : offset + src.shape[0]].copy_(src)
        offset += src.shape[0]
        delattr(ld, attr_name)
    assert offset == total_frames, f"{attr_name}: copied {offset} frames, expected {total_frames}"
    return out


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
        # Resolve the motion file path using importlib.resources
        motion_file = resolve_data_file_path(motion_file)

        logger.info(f"Loading motion file: {motion_file}")
        self._recompute_velocities = recompute_velocities_from_positions
        self._motion_filename = Path(motion_file).stem
        body_names_in_motion_data, joint_names_in_motion_data = self._load_data_from_motion_npz(motion_file, device)
        body_indexes = self._get_index_of_a_in_b(robot_body_names, body_names_in_motion_data, device)
        joint_indexes = self._get_index_of_a_in_b(robot_joint_names, joint_names_in_motion_data, device)

        self._joint_indexes = joint_indexes
        self._body_indexes = body_indexes
        self._set_time_step_total(self._joint_pos.shape[0])

    def _load_data_from_motion_npz(self, motion_file: str, device: str) -> tuple[list[str], list[str]]:
        with cached_open(motion_file, "rb") as f, np.load(f) as data:
            # Sanity check: warn if not in expected holosoma format
            keys = set(data.files)
            missing = self._REQUIRED_KEYS - keys
            if missing:
                logger.warning(
                    f"Motion NPZ '{motion_file}' is missing expected holosoma keys: {missing}. "
                    f"All motion data should be in holosoma format (with body_names, joint_names, "
                    f"and root DOFs in joint_pos). Convert from TML/BeyondMimic first."
                )
                raise ValueError(
                    f"Unsupported motion format in '{motion_file}': missing keys {missing}. "
                    f"Please convert to holosoma format."
                )

            fps_raw = np.asarray(data["fps"])
            if fps_raw.size != 1:
                raise ValueError(f"{motion_file}: fps must be a scalar, got shape {fps_raw.shape}")
            self.fps = float(fps_raw.item())
            if not np.isfinite(self.fps) or self.fps <= 0:
                raise ValueError(f"{motion_file}: fps must be finite and positive, got {self.fps}")

            body_names = data["body_names"].tolist()
            joint_names = data["joint_names"].tolist()

            joint_pos_raw = data["joint_pos"]
            joint_vel_raw = data["joint_vel"]
            body_pos_w_raw = data["body_pos_w"]
            body_quat_w_raw = data["body_quat_w"]
            body_lin_vel_w_raw = data["body_lin_vel_w"]
            body_ang_vel_w_raw = data["body_ang_vel_w"]
            num_frames = joint_pos_raw.shape[0]
            if num_frames == 0:
                raise ValueError(f"{motion_file}: motion must contain at least one frame")
            frame_arrays = {
                "joint_vel": joint_vel_raw,
                "body_pos_w": body_pos_w_raw,
                "body_quat_w": body_quat_w_raw,
                "body_lin_vel_w": body_lin_vel_w_raw,
                "body_ang_vel_w": body_ang_vel_w_raw,
            }
            for name, values in frame_arrays.items():
                if values.ndim == 0 or values.shape[0] != num_frames:
                    raise ValueError(
                        f"{motion_file}: {name} has {values.shape[0] if values.ndim else 0} frames, "
                        f"expected {num_frames}"
                    )

            # Holosoma format: joint_pos includes root DOFs [xyz, wxyz] as first 7 values
            # joint_vel includes root velocity [vel_xyz, vel_wxyz] as first 6 values
            num_joint_cols = joint_pos_raw.shape[1]
            num_vel_cols = joint_vel_raw.shape[1]
            num_bodies = body_pos_w_raw.shape[1]

            if num_joint_cols != len(joint_names) + 7:
                logger.warning(
                    f"Unexpected joint_pos columns: got {num_joint_cols}, expected {len(joint_names) + 7} "
                    f"(= {len(joint_names)} joints + 7 root DOFs). File: {motion_file}"
                )
            if num_vel_cols != len(joint_names) + 6:
                logger.warning(
                    f"Unexpected joint_vel columns: got {num_vel_cols}, expected {len(joint_names) + 6} "
                    f"(= {len(joint_names)} joints + 6 root DOFs). File: {motion_file}"
                )
            if num_bodies != len(body_names):
                logger.warning(
                    f"Body count mismatch: body_pos_w has {num_bodies} bodies but body_names has "
                    f"{len(body_names)}. File: {motion_file}"
                )

            # Strip root DOFs
            self._joint_pos = torch.tensor(joint_pos_raw[:, 7:], dtype=torch.float32, device=device)
            self._joint_vel = torch.tensor(joint_vel_raw[:, 6:], dtype=torch.float32, device=device)

            assert len(joint_names) == self._joint_pos.shape[1], (
                f"Joint names ({len(joint_names)}) != joint_pos columns ({self._joint_pos.shape[1]}) in {motion_file}"
            )
            assert len(body_names) == body_pos_w_raw.shape[1], (
                f"Body names ({len(body_names)}) != body_pos_w bodies ({body_pos_w_raw.shape[1]}) in {motion_file}"
            )

            self._body_pos_w = torch.tensor(body_pos_w_raw, dtype=torch.float32, device=device)

            # NOTE: wxyz after loading from npz
            body_quat_w_wxyz = torch.tensor(body_quat_w_raw, dtype=torch.float32, device=device)  # This is wxyz
            self._body_quat_w = body_quat_w_wxyz[:, :, [1, 2, 3, 0]]  # Change to xyzw

            self._body_lin_vel_w = torch.tensor(body_lin_vel_w_raw, dtype=torch.float32, device=device)
            self._body_ang_vel_w = torch.tensor(body_ang_vel_w_raw, dtype=torch.float32, device=device)

            self.motion_ends, self.motion_idxs = self._load_motion_metadata(
                data,
                motion_file=motion_file,
                num_frames=num_frames,
                device=device,
            )

            if self._recompute_velocities:
                self._recompute_velocity_fields(motion_file)

            # add object pos and quat
            self.has_object = "object_pos_w" in data
            if self.has_object:
                required_object_keys = {"object_quat_w", "object_lin_vel_w"}
                missing_object_keys = required_object_keys - set(data.files)
                if missing_object_keys:
                    raise ValueError(
                        f"{motion_file}: object_pos_w is present but object fields are missing: "
                        f"{sorted(missing_object_keys)}"
                    )
                for name in ("object_pos_w", "object_quat_w", "object_lin_vel_w"):
                    values = data[name]
                    if values.ndim == 0 or values.shape[0] != num_frames:
                        raise ValueError(
                            f"{motion_file}: {name} has {values.shape[0] if values.ndim else 0} frames, "
                            f"expected {num_frames}"
                        )
                self._object_pos_w = torch.tensor(data["object_pos_w"], dtype=torch.float32, device=device)
                # NOTE: wxyz after loading from npz
                object_quat_w = torch.tensor(data["object_quat_w"], dtype=torch.float32, device=device)
                self._object_quat_w = object_quat_w[:, [1, 2, 3, 0]]  # Change to xyzw
                self._object_lin_vel_w = torch.tensor(data["object_lin_vel_w"], dtype=torch.float32, device=device)
            else:
                self._object_pos_w = torch.zeros(0, 3, device=device)
                self._object_quat_w = torch.zeros(0, 4, device=device)
                self._object_lin_vel_w = torch.zeros(0, 3, device=device)
        return body_names, joint_names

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

    # Time-step-first accessors: gather the requested frames before the joint columns, so no full-dataset
    # intermediate is created.
    def get_joint_pos(self, time_steps: torch.Tensor) -> torch.Tensor:
        return self._joint_pos[time_steps][:, self._joint_indexes]

    def get_joint_vel(self, time_steps: torch.Tensor) -> torch.Tensor:
        return self._joint_vel[time_steps][:, self._joint_indexes]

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

    def extend_with_segments(self, segments: dict[str, torch.Tensor], prepend: bool) -> TrackerMotionLoader:
        """Merge interpolated segments with motion data, mutating this MotionLoader."""
        concat_targets = [
            ("joint_pos", "_joint_pos"),
            ("joint_vel", "_joint_vel"),
            ("body_pos", "_body_pos_w"),
            ("body_quat", "_body_quat_w"),
            ("body_lin_vel", "_body_lin_vel_w"),
            ("body_ang_vel", "_body_ang_vel_w"),
        ]
        if self.has_object:
            concat_targets.extend(
                [
                    ("object_pos", "_object_pos_w"),
                    ("object_quat", "_object_quat_w"),
                    ("object_lin_vel", "_object_lin_vel_w"),
                ]
            )

        added_frames = segments["joint_pos"].shape[0]
        for seg_key, attr_name in concat_targets:
            existing = getattr(self, attr_name)
            tensors = (segments[seg_key], existing) if prepend else (existing, segments[seg_key])
            setattr(self, attr_name, torch.cat(tensors, dim=0))

        added_ends = torch.zeros(added_frames, dtype=torch.bool, device=self.motion_ends.device)
        if prepend:
            self.motion_ends = torch.cat([added_ends, self.motion_ends])
            source_id = int(self.motion_idxs[0].item())
            added_ids = torch.full((added_frames,), source_id, dtype=torch.long, device=self.motion_idxs.device)
            self.motion_idxs = torch.cat([added_ids, self.motion_idxs])
        else:
            # The appended interpolation is continuous with the original final
            # frame, so move the terminal marker to the end of the augmentation.
            self.motion_ends[-1] = False
            added_ends[-1] = True
            source_id = int(self.motion_idxs[-1].item())
            added_ids = torch.full((added_frames,), source_id, dtype=torch.long, device=self.motion_idxs.device)
            self.motion_ends = torch.cat([self.motion_ends, added_ends])
            self.motion_idxs = torch.cat([self.motion_idxs, added_ids])

        self._set_time_step_total(self._joint_pos.shape[0])
        return self


class TrackerMultiMotionLoader(MultiMotionLoader):
    """``MultiMotionLoader`` over ``TrackerMotionLoader`` clips, loaded on threads (module docstring)."""

    def __init__(
        self,
        motion_dir: str,
        robot_body_names: list[str],
        robot_joint_names: list[str],
        device: str = "cpu",
        recompute_velocities_from_positions: bool = False,
        load_workers: int | None = None,
    ):
        # Support comma-separated directories for combining multiple datasets
        dirs = [directory.strip() for directory in motion_dir.split(",") if directory.strip()]
        motion_files = []
        for d in dirs:
            pattern = d if has_magic(d) else f"{d.rstrip('/')}/*.npz"
            files = list(resolve_paths(pattern))
            logger.info(f"MultiMotionLoader: found {len(files)} .npz files in {d}")
            motion_files.extend(files)
        assert len(motion_files) > 0, f"No .npz files found in {motion_dir}"
        logger.info(f"MultiMotionLoader: loading {len(motion_files)} total motion files")

        self._load_files(
            motion_files,
            robot_body_names,
            robot_joint_names,
            device=device,
            recompute_velocities_from_positions=recompute_velocities_from_positions,
            load_workers=load_workers,
            skip_invalid=True,
        )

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
        loader._load_files(
            list(motion_files),
            robot_body_names,
            robot_joint_names,
            device=device,
            recompute_velocities_from_positions=recompute_velocities_from_positions,
            load_workers=load_workers,
            skip_invalid=False,
        )
        return loader

    def _load_files(
        self,
        motion_files: list[str],
        robot_body_names: list[str],
        robot_joint_names: list[str],
        *,
        device: str,
        recompute_velocities_from_positions: bool,
        load_workers: int | None,
        skip_invalid: bool,
    ) -> None:
        loaders: list[TrackerMotionLoader] = []
        loader_basenames: list[str] = []
        skipped = 0

        def _load_one(mf: str) -> TrackerMotionLoader | Exception:
            try:
                return TrackerMotionLoader(
                    mf,
                    robot_body_names,
                    robot_joint_names,
                    device=device,
                    recompute_velocities_from_positions=recompute_velocities_from_positions,
                )
            except (KeyError, AssertionError, ValueError) as e:
                return e

        for mf, loaded in zip(motion_files, _map_motion_files(_load_one, motion_files, load_workers), strict=True):
            if isinstance(loaded, Exception):
                if not skip_invalid:
                    raise ValueError(f"MultiMotionLoader: cannot load {mf}: {loaded}") from loaded
                # Skip files with incompatible format (e.g., missing body_names, wrong body count)
                skipped += 1
                if skipped <= 3:
                    logger.warning(f"MultiMotionLoader: skipping {mf}: {loaded}")
                continue
            loaders.append(loaded)
            loader_basenames.append(Path(mf).stem)
        if skipped > 3:
            logger.warning(f"MultiMotionLoader: skipped {skipped} files total due to format issues")
        if not loaders:
            raise ValueError(f"No compatible motion files found (skipped {skipped})")

        expected_fps = loaders[0].fps
        mismatched_fps = [
            (name, loader.fps)
            for name, loader in zip(loader_basenames, loaders, strict=True)
            if not np.isclose(loader.fps, expected_fps)
        ]
        if mismatched_fps:
            sample = ", ".join(f"{name}={fps:g}" for name, fps in mismatched_fps[:3])
            raise ValueError(f"All motion files must use the same fps ({expected_fps:g}); mismatches: {sample}")

        # Track per-motion boundaries
        lengths = [loader.time_step_total for loader in loaders]
        cumulative = torch.tensor(lengths, dtype=torch.long, device=device).cumsum(dim=0)
        self._motion_start_idx = torch.cat([torch.tensor([0], dtype=torch.long, device=device), cumulative[:-1]])
        self._motion_end_idx = cumulative
        self._num_motions = len(loaders)

        self._motion_filenames = loader_basenames

        # Normalize each clip to the requested robot order before concatenating: raw NPZ column orders (and extra
        # untracked bodies/joints) may differ between files.
        for ld in loaders:
            ld._joint_pos, ld._joint_vel = ld.joint_pos, ld.joint_vel
            ld._body_pos_w, ld._body_quat_w = ld.body_pos_w, ld.body_quat_w
            ld._body_lin_vel_w, ld._body_ang_vel_w = ld.body_lin_vel_w, ld.body_ang_vel_w

        # Concatenate all motion data into preallocated storage (no per-file + cat coexistence)
        total_frames = int(sum(lengths))
        self._joint_pos = _concat_motion_frames(loaders, "_joint_pos", total_frames)
        self._joint_vel = _concat_motion_frames(loaders, "_joint_vel", total_frames)
        self._body_pos_w = _concat_motion_frames(loaders, "_body_pos_w", total_frames)
        self._body_quat_w = _concat_motion_frames(loaders, "_body_quat_w", total_frames)
        self._body_lin_vel_w = _concat_motion_frames(loaders, "_body_lin_vel_w", total_frames)
        self._body_ang_vel_w = _concat_motion_frames(loaders, "_body_ang_vel_w", total_frames)

        # Per-frame clip-end markers and per-frame source-clip index.
        self.motion_ends = torch.cat([ld.motion_ends for ld in loaders], dim=0)
        self.motion_idxs = torch.cat(
            [torch.full((ld.time_step_total,), i, dtype=torch.long, device=device) for i, ld in enumerate(loaders)],
            dim=0,
        )

        self._joint_indexes = torch.arange(len(robot_joint_names), dtype=torch.long, device=device)
        self._body_indexes = torch.arange(len(robot_body_names), dtype=torch.long, device=device)
        self.fps = expected_fps
        self.time_step_total = self._joint_pos.shape[0]

        # Object support: only if ALL motions have objects
        self.has_object = all(ld.has_object for ld in loaders)
        n_with_object = sum(ld.has_object for ld in loaders)
        if 0 < n_with_object < len(loaders):
            # A subset of files carry object data but not all — we disable object tracking for the
            # whole run and discard the object data those files DID contain. Warn rather than drop
            # silently, since the user authored that object motion and it looks like it "worked".
            logger.warning(
                f"MultiMotionLoader: {n_with_object}/{len(loaders)} motion files contain object "
                f"tracking data, but not all do; object tracking is DISABLED for the whole run and "
                f"the object data from those files is discarded. Provide object data in all files or none."
            )
        if self.has_object:
            self._object_pos_w = _concat_motion_frames(loaders, "_object_pos_w", total_frames)
            self._object_quat_w = _concat_motion_frames(loaders, "_object_quat_w", total_frames)
            self._object_lin_vel_w = _concat_motion_frames(loaders, "_object_lin_vel_w", total_frames)
        else:
            self._object_pos_w = torch.zeros(0, 3, device=device)
            self._object_quat_w = torch.zeros(0, 4, device=device)
            self._object_lin_vel_w = torch.zeros(0, 3, device=device)

        logger.info(f"MultiMotionLoader: {self._num_motions} motions, {self.time_step_total} total frames")

    @property
    def motion_filenames(self) -> list[str]:
        """Return filename stems aligned with motion ids."""
        return self._motion_filenames

    # Time-step-first accessors: gather the requested frames before the joint columns, so no full-dataset
    # intermediate is created.
    def get_joint_pos(self, time_steps: torch.Tensor) -> torch.Tensor:
        return self._joint_pos[time_steps][:, self._joint_indexes]

    def get_joint_vel(self, time_steps: torch.Tensor) -> torch.Tensor:
        return self._joint_vel[time_steps][:, self._joint_indexes]

    def extend_with_segments(self, segments: dict[str, torch.Tensor], prepend: bool) -> TrackerMultiMotionLoader:
        """Merge interpolated segments with motion data, mutating this MultiMotionLoader."""
        concat_targets = [
            ("joint_pos", "_joint_pos"),
            ("joint_vel", "_joint_vel"),
            ("body_pos", "_body_pos_w"),
            ("body_quat", "_body_quat_w"),
            ("body_lin_vel", "_body_lin_vel_w"),
            ("body_ang_vel", "_body_ang_vel_w"),
        ]
        if self.has_object:
            concat_targets.extend(
                [
                    ("object_pos", "_object_pos_w"),
                    ("object_quat", "_object_quat_w"),
                    ("object_lin_vel", "_object_lin_vel_w"),
                ]
            )

        added_frames = 0
        for seg_key, attr_name in concat_targets:
            existing = getattr(self, attr_name)
            tensors = (segments[seg_key], existing) if prepend else (existing, segments[seg_key])
            setattr(self, attr_name, torch.cat(tensors, dim=0))
            if added_frames == 0:
                added_frames = segments[seg_key].shape[0]

        segment_ends = torch.zeros(added_frames, dtype=torch.bool, device=self.motion_ends.device)
        segment_ends[-1] = True

        # Update boundaries — shift all motion boundaries if prepending
        if prepend:
            self.motion_ends = torch.cat([segment_ends, self.motion_ends])
            self.motion_idxs = torch.cat(
                [
                    torch.zeros(added_frames, dtype=torch.long, device=self.motion_idxs.device),
                    self.motion_idxs + 1,
                ]
            )
            self._motion_filenames = ["<default_pose_prepend>", *self._motion_filenames]
            self._motion_start_idx = self._motion_start_idx + added_frames
            self._motion_end_idx = self._motion_end_idx + added_frames
            dev = self._motion_start_idx.device
            self._motion_start_idx = torch.cat(
                [torch.tensor([0], dtype=torch.long, device=dev), self._motion_start_idx]
            )
            self._motion_end_idx = torch.cat(
                [torch.tensor([added_frames], dtype=torch.long, device=dev), self._motion_end_idx]
            )
        else:
            old_total = self.time_step_total
            new_motion_id = self._num_motions
            self.motion_ends = torch.cat([self.motion_ends, segment_ends])
            self.motion_idxs = torch.cat(
                [
                    self.motion_idxs,
                    torch.full(
                        (added_frames,),
                        new_motion_id,
                        dtype=torch.long,
                        device=self.motion_idxs.device,
                    ),
                ]
            )
            self._motion_filenames.append("<default_pose_append>")
            dev = self._motion_start_idx.device
            self._motion_start_idx = torch.cat(
                [self._motion_start_idx, torch.tensor([old_total], dtype=torch.long, device=dev)]
            )
            self._motion_end_idx = torch.cat(
                [self._motion_end_idx, torch.tensor([old_total + added_frames], dtype=torch.long, device=dev)]
            )

        self.time_step_total = self._joint_pos.shape[0]
        self._num_motions = len(self._motion_start_idx)
        return self


__all__ = ["TrackerMotionLoader", "TrackerMultiMotionLoader"]
