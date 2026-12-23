from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Sequence
from glob import has_magic
from typing import Any

import numpy as np
import torch
from loguru import logger
from typing_extensions import Self

from holosoma.config_types.command import MotionConfig, NoiseToInitialPoseConfig
from holosoma.envs.policy_task import PolicyTask
from holosoma.managers.command.base import CommandTermBase
from holosoma.simulator.shared.dof_limits import soft_limits
from holosoma.simulator.shared.object_registry import ObjectType
from holosoma.utils.file_cache import cached_open
from holosoma.utils.name_tags import expand_name_spec
from holosoma.utils.path import resolve_data_file_path, resolve_paths
from holosoma.utils.rotations import (
    get_euler_xyz,
    quat_apply,
    quat_error_magnitude,
    quat_from_euler_xyz,
    quat_inverse,
    quat_mul,
    slerp,
    yaw_quat,
)
from holosoma.utils.simulator_config import SimulatorType


#########################################################################################################
## MotionLoader and AdaptiveTimestepsSampler
#########################################################################################################
def concat_frames(tensors: Iterable[torch.Tensor], total_frames: int) -> torch.Tensor:
    """``torch.cat`` along frames into one preallocated tensor of ``total_frames`` frames, consuming ``tensors`` one at
    a time."""
    out: torch.Tensor | None = None
    offset = 0
    for tensor in tensors:
        if out is None:
            out = torch.empty((total_frames, *tensor.shape[1:]), dtype=tensor.dtype, device=tensor.device)
        if tensor.shape[1:] != out.shape[1:] or tensor.dtype != out.dtype:
            raise ValueError(
                f"a clip has shape {tuple(tensor.shape)} and dtype {tensor.dtype}, expected "
                f"(*, {tuple(out.shape[1:])}) and {out.dtype}"
            )
        out[offset : offset + tensor.shape[0]].copy_(tensor)
        offset += tensor.shape[0]
    if out is None:
        raise ValueError("concat_frames needs at least one tensor")
    return out


def _take(loader: MotionLoader, name: str) -> torch.Tensor:
    """The clip's ``name`` frames (``loader.<name>``), dropping the loader's reference to them."""
    frames = getattr(loader, name)
    delattr(loader, f"_{name}")
    return frames


class MotionLoader:
    def __init__(
        self,
        motion_file: str,
        robot_body_names: list[str],
        robot_joint_names: list[str],
        device: str = "cpu",
    ):
        # Resolve the motion file path using importlib.resources
        motion_file = resolve_data_file_path(motion_file)

        logger.info(f"Loading motion file: {motion_file}")
        body_names_in_motion_data, joint_names_in_motion_data = self._load_data_from_motion_npz(motion_file, device)
        body_indexes = self._get_index_of_a_in_b(robot_body_names, body_names_in_motion_data, device)
        joint_indexes = self._get_index_of_a_in_b(robot_joint_names, joint_names_in_motion_data, device)

        self._joint_indexes = joint_indexes
        self._body_indexes = body_indexes
        self._set_time_step_total(self._joint_pos.shape[0])

    def _set_time_step_total(self, time_step_total: int) -> None:
        self.time_step_total = time_step_total
        device = self._joint_pos.device
        self._motion_start_idx = torch.tensor([0], dtype=torch.long, device=device)
        self._motion_end_idx = torch.tensor([time_step_total], dtype=torch.long, device=device)

    def _get_index_of_a_in_b(self, a_names: list[str], b_names: list[str], device: str = "cpu") -> torch.Tensor:
        indexes = []
        for name in a_names:
            if b_names.count(name) != 1:
                raise ValueError(
                    f"Motion data must contain exactly one entry for {name!r}; found {b_names.count(name)} in {b_names}"
                )
            indexes.append(b_names.index(name))
        return torch.tensor(indexes, dtype=torch.long, device=device)

    # Expected holosoma NPZ keys
    _REQUIRED_KEYS = {
        "fps",
        "joint_pos",
        "joint_vel",
        "body_pos_w",
        "body_quat_w",
        "body_lin_vel_w",
        "body_ang_vel_w",
        "body_names",
        "joint_names",
    }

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

            self.fps = data["fps"]

            body_names = data["body_names"].tolist()
            joint_names = data["joint_names"].tolist()

            joint_pos_raw = data["joint_pos"]
            joint_vel_raw = data["joint_vel"]
            body_pos_w_raw = data["body_pos_w"]
            body_quat_w_raw = data["body_quat_w"]
            body_lin_vel_w_raw = data["body_lin_vel_w"]
            body_ang_vel_w_raw = data["body_ang_vel_w"]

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

            # add object pos and quat
            self.has_object = "object_pos_w" in data
            if self.has_object:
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

    @property
    def joint_pos(self) -> torch.Tensor:
        return self._joint_pos[:, self._joint_indexes]

    @property
    def joint_vel(self) -> torch.Tensor:
        return self._joint_vel[:, self._joint_indexes]

    @property
    def body_pos_w(self) -> torch.Tensor:
        return self._body_pos_w[:, self._body_indexes]

    @property
    def body_quat_w(self) -> torch.Tensor:
        return self._body_quat_w[:, self._body_indexes]

    @property
    def body_lin_vel_w(self) -> torch.Tensor:
        return self._body_lin_vel_w[:, self._body_indexes]

    @property
    def body_ang_vel_w(self) -> torch.Tensor:
        return self._body_ang_vel_w[:, self._body_indexes]

    @property
    def object_pos_w(self) -> torch.Tensor:
        return self._object_pos_w[:]

    @property
    def object_quat_w(self) -> torch.Tensor:
        return self._object_quat_w[:]

    @property
    def object_lin_vel_w(self) -> torch.Tensor:
        return self._object_lin_vel_w[:]

    @property
    def num_motions(self) -> int:
        return 1

    @property
    def motion_start_idx(self) -> torch.Tensor:
        return self._motion_start_idx

    @property
    def motion_end_idx(self) -> torch.Tensor:
        return self._motion_end_idx

    def extend_with_segments(self, segments: dict[str, torch.Tensor], prepend: bool) -> MotionLoader:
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

        for seg_key, attr_name in concat_targets:
            existing = getattr(self, attr_name)
            tensors = (segments[seg_key], existing) if prepend else (existing, segments[seg_key])
            setattr(self, attr_name, torch.cat(tensors, dim=0))

        self._set_time_step_total(self._joint_pos.shape[0])
        return self


class MultiMotionLoader:
    """Loads multiple NPZ motion files from a directory and concatenates them at runtime.

    Tracks per-motion boundaries so environments can sample within individual clips.
    Compatible with the same interface as MotionLoader.
    """

    def __init__(
        self,
        motion_dir: str,
        robot_body_names: list[str],
        robot_joint_names: list[str],
        device: str = "cpu",
        *,
        motion_files: Sequence[str] | None = None,
    ):
        """Load the ``.npz`` files of ``motion_dir`` (comma-separated directories or globs), skipping files that
        cannot be loaded; with ``motion_files`` (``from_files``), exactly those files instead."""
        if motion_files is not None:
            if not motion_files:
                raise ValueError("MultiMotionLoader.from_files needs at least one motion file")
            self._load_clips(list(motion_files), robot_body_names, robot_joint_names, device=device, skip_invalid=False)
            return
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
        self._load_clips(motion_files, robot_body_names, robot_joint_names, device=device, skip_invalid=True)

    @classmethod
    def from_files(
        cls,
        motion_files: Sequence[str],
        robot_body_names: list[str],
        robot_joint_names: list[str],
        device: str = "cpu",
        **kwargs: Any,
    ) -> Self:
        """Load exactly ``motion_files``, in order: motion id ``i`` is file ``i`` and a repeated file is a separate
        clip. Unlike a directory load, a file that cannot be loaded raises. ``kwargs`` go to the constructor."""
        return cls("", robot_body_names, robot_joint_names, device, motion_files=motion_files, **kwargs)

    def _map_motion_files(self, load_one: Callable[[str], Any], motion_files: list[str]) -> list[Any]:
        """``load_one`` of every file, in order."""
        return [load_one(mf) for mf in motion_files]

    def _load_clip(
        self, motion_file: str, robot_body_names: list[str], robot_joint_names: list[str], device: str
    ) -> MotionLoader:
        return MotionLoader(motion_file, robot_body_names, robot_joint_names, device=device)

    def _load_clip_list(
        self,
        motion_files: list[str],
        robot_body_names: list[str],
        robot_joint_names: list[str],
        device: str,
        *,
        skip_invalid: bool,
    ) -> Sequence[MotionLoader]:
        """One loader per loadable file, in order; files of an incompatible format are skipped (``skip_invalid``) or
        raise."""

        def load_one(mf: str) -> MotionLoader | Exception:
            try:
                return self._load_clip(mf, robot_body_names, robot_joint_names, device)
            except (KeyError, AssertionError, ValueError) as e:
                return e

        loaders = []
        skipped = 0
        for mf, loaded in zip(motion_files, self._map_motion_files(load_one, motion_files), strict=True):
            if isinstance(loaded, Exception):
                if not skip_invalid:
                    raise ValueError(f"MultiMotionLoader: cannot load {mf}: {loaded}") from loaded
                # Skip files with incompatible format (e.g., missing body_names, wrong body count)
                skipped += 1
                if skipped <= 3:
                    logger.warning(f"MultiMotionLoader: skipping {mf}: {loaded}")
                continue
            loaders.append(loaded)
        if skipped > 3:
            logger.warning(f"MultiMotionLoader: skipped {skipped} files total due to format issues")
        assert len(loaders) > 0, f"No compatible motion files found (skipped {skipped})"
        return loaders

    def _load_clips(
        self,
        motion_files: list[str],
        robot_body_names: list[str],
        robot_joint_names: list[str],
        *,
        device: str,
        skip_invalid: bool,
    ) -> None:
        """Load ``motion_files`` (``_load_clip_list``) and concatenate them along frames."""
        loaders = self._load_clip_list(
            motion_files, robot_body_names, robot_joint_names, device, skip_invalid=skip_invalid
        )

        # Track per-motion boundaries
        lengths = [loader.time_step_total for loader in loaders]
        cumulative = torch.tensor(lengths, dtype=torch.long, device=device).cumsum(dim=0)
        self._motion_start_idx = torch.cat([torch.tensor([0], dtype=torch.long, device=device), cumulative[:-1]])
        self._motion_end_idx = cumulative
        self._num_motions = len(loaders)

        # Normalize each clip to the requested robot order before concatenating: raw NPZ column
        # orders (and extra untracked bodies/joints) may differ between files.
        total_frames = int(sum(lengths))
        self._joint_pos = concat_frames((_take(ld, "joint_pos") for ld in loaders), total_frames)
        self._joint_vel = concat_frames((_take(ld, "joint_vel") for ld in loaders), total_frames)
        self._body_pos_w = concat_frames((_take(ld, "body_pos_w") for ld in loaders), total_frames)
        self._body_quat_w = concat_frames((_take(ld, "body_quat_w") for ld in loaders), total_frames)
        self._body_lin_vel_w = concat_frames((_take(ld, "body_lin_vel_w") for ld in loaders), total_frames)
        self._body_ang_vel_w = concat_frames((_take(ld, "body_ang_vel_w") for ld in loaders), total_frames)

        self._joint_indexes = torch.arange(len(robot_joint_names), dtype=torch.long, device=device)
        self._body_indexes = torch.arange(len(robot_body_names), dtype=torch.long, device=device)
        self.fps = loaders[0].fps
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
            self._object_pos_w = concat_frames((_take(ld, "object_pos_w") for ld in loaders), total_frames)
            self._object_quat_w = concat_frames((_take(ld, "object_quat_w") for ld in loaders), total_frames)
            self._object_lin_vel_w = concat_frames((_take(ld, "object_lin_vel_w") for ld in loaders), total_frames)
        else:
            self._object_pos_w = torch.zeros(0, 3, device=device)
            self._object_quat_w = torch.zeros(0, 4, device=device)
            self._object_lin_vel_w = torch.zeros(0, 3, device=device)

        logger.info(f"MultiMotionLoader: {self._num_motions} motions, {self.time_step_total} total frames")

    @property
    def num_motions(self) -> int:
        return self._num_motions

    @property
    def motion_start_idx(self) -> torch.Tensor:
        return self._motion_start_idx

    @property
    def motion_end_idx(self) -> torch.Tensor:
        return self._motion_end_idx

    @property
    def joint_pos(self) -> torch.Tensor:
        return self._joint_pos[:, self._joint_indexes]

    @property
    def joint_vel(self) -> torch.Tensor:
        return self._joint_vel[:, self._joint_indexes]

    @property
    def body_pos_w(self) -> torch.Tensor:
        return self._body_pos_w[:, self._body_indexes]

    @property
    def body_quat_w(self) -> torch.Tensor:
        return self._body_quat_w[:, self._body_indexes]

    @property
    def body_lin_vel_w(self) -> torch.Tensor:
        return self._body_lin_vel_w[:, self._body_indexes]

    @property
    def body_ang_vel_w(self) -> torch.Tensor:
        return self._body_ang_vel_w[:, self._body_indexes]

    @property
    def object_pos_w(self) -> torch.Tensor:
        return self._object_pos_w[:]

    @property
    def object_quat_w(self) -> torch.Tensor:
        return self._object_quat_w[:]

    @property
    def object_lin_vel_w(self) -> torch.Tensor:
        return self._object_lin_vel_w[:]

    def extend_with_segments(self, segments: dict[str, torch.Tensor], prepend: bool) -> MultiMotionLoader:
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

        # Update boundaries — shift all motion boundaries if prepending
        if prepend:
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


class AdaptiveTimestepsSampler:
    """Prioritizes training on motion segments where the robot fails most often."""

    def __init__(
        self,
        motion_time_step_total: int,
        device: str,
        env_fps: int,
        adaptive_kernel_size: int = 1,
        adaptive_lambda: float = 0.8,
        adaptive_uniform_ratio: float = 0.1,
        adaptive_alpha: float = 0.001,
    ):
        self.device = device
        # length of the motion in rl environment time steps
        self.motion_time_step_total = motion_time_step_total
        # fps of the rl environment
        self.env_fps = env_fps

        self.adaptive_kernel_size = adaptive_kernel_size
        self.adaptive_lambda = adaptive_lambda
        self.adaptive_uniform_ratio = adaptive_uniform_ratio
        self.adaptive_alpha = adaptive_alpha

        # Match BeyondMimic binning: ~1 second bins at env FPS, with +1 tail bin.
        self.num_bins = int(self.motion_time_step_total // max(self.env_fps, 1)) + 1

        # Match BeyondMimic non-causal kernel.
        self.kernel = torch.tensor(
            [self.adaptive_lambda**i for i in range(self.adaptive_kernel_size)],
            device=self.device,
        )
        self.kernel = self.kernel / self.kernel.sum()

        # key data: failure counts
        self.init_buffers()
        # metrics
        self.metrics: dict[str, torch.Tensor] = {}

    def init_buffers(self) -> None:
        self.current_bin_failed_count = torch.zeros(self.num_bins, dtype=torch.float, device=self.device)
        self.bin_failed_count = torch.zeros(self.num_bins, dtype=torch.float, device=self.device)

    def update_current_bin_failed_count(self, failed_at_time_step: torch.Tensor) -> None:
        """Update the current bin failed count with terminated time steps."""
        failed_bin = torch.clamp(
            (failed_at_time_step * self.num_bins) // max(self.motion_time_step_total, 1),
            0,
            self.num_bins - 1,
        ).long()
        assert failed_bin.min() >= 0 and failed_bin.max() < self.num_bins, "Failed bin is out of range"
        # Accumulate: EPISODE_END can fire more than once before update_bin_failed_count() folds and
        # clears this buffer.
        self.current_bin_failed_count += torch.bincount(failed_bin, minlength=self.num_bins).float()

    def update_bin_failed_count(self) -> None:
        """At every rl environment step, update the failed count with the current bin failed count."""
        self.bin_failed_count = (self.adaptive_alpha * self.current_bin_failed_count) + (
            1 - self.adaptive_alpha
        ) * self.bin_failed_count
        self.current_bin_failed_count.zero_()

    @property
    def sampling_probabilities(self) -> torch.Tensor:
        sampling_probabilities = self.bin_failed_count + self.adaptive_uniform_ratio / float(self.num_bins)
        sampling_probabilities = torch.nn.functional.pad(
            sampling_probabilities.unsqueeze(0).unsqueeze(0),
            (0, self.adaptive_kernel_size - 1),  # Non-causal kernel
            mode="replicate",
        )
        sampling_probabilities = torch.nn.functional.conv1d(sampling_probabilities, self.kernel.view(1, 1, -1)).view(-1)
        return sampling_probabilities / sampling_probabilities.sum()

    def sample(self, num_samples: int) -> torch.Tensor:
        sampled_bins = torch.multinomial(self.sampling_probabilities, num_samples, replacement=True)
        # inside of each bin, randomly sample a time step, ignoring the borders
        return (sampled_bins + torch.rand(num_samples, device=self.device)) / self.num_bins

    def sample_global_time_steps(self, num_samples: int) -> torch.Tensor:
        """Sample absolute (global) frame indices in [0, motion_time_step_total).

        The bins live in the GLOBAL concatenated-motion frame space, so a sampled
        phase must be mapped back to a global frame index — NOT reinterpreted as a
        per-motion fraction of an unrelated clip. The caller derives the motion id
        from which clip's [start, end) interval the returned index falls into, so
        the failure-prioritized location stays attached to the motion it came from.
        """
        phase = self.sample(num_samples)
        global_idx = (phase * self.motion_time_step_total).long()
        return global_idx.clamp_(0, self.motion_time_step_total - 1)

    def get_stats(self) -> None:
        # Metrics
        prob = self.sampling_probabilities
        H = -(prob * (prob + 1e-12).log()).sum()
        H_norm = H / np.log(max(self.num_bins, 2))  # guard num_bins==1 (log(1)=0 -> nan)
        pmax, imax = prob.max(dim=0)
        self.metrics["sampling_entropy"] = H_norm
        self.metrics["sampling_top1_prob"] = pmax
        self.metrics["sampling_top1_bin"] = imax.float() / self.num_bins


#########################################################################################################
## Helper functions
#########################################################################################################
FAKE_BODY_NAME_ALIASES: dict[str, str] = {
    # Fake foot contact bodies are authored in the URDF purely for height computation.
    # They do not exist in the motion-capture dataset, so we alias them back to the
    # closest real body when indexing into motion data. These are not actually used in training.
    "left_foot_contact_point": "left_ankle_roll_link",
    "right_foot_contact_point": "right_ankle_roll_link",
}


def get_filtered_body_names(body_list: list[str], pattern: str) -> list[str]:
    return [body_name for body_name in body_list if re.match(pattern, body_name)]


class MotionCommand(CommandTermBase):
    refresh_targets_on_reset: bool = True
    """Refresh the relative body targets at the end of a reset outside ``step``. A task that refreshes them itself once
    the reset scene is in place turns this off."""

    motion_root_anchor_on_episode_start: bool = True
    """On an episode's first frame, anchor the motion side of the relative body targets at the motion root, as the
    robot side is. False anchors the motion side at the reference body (``body_name_ref``) on every frame."""

    def __init__(self, cfg: Any, env: PolicyTask):
        super().__init__(cfg, env)

        self._env = env
        self._stepping = False
        # self.motion_cfg: MotionConfig = cfg.params["motion_config"]
        # TODO(jchen):temporary fix for motion_config being a dict after tyro.cli
        if isinstance(cfg.params["motion_config"], MotionConfig):
            self.motion_cfg = cfg.params["motion_config"]
        else:
            self.motion_cfg = MotionConfig(**cfg.params["motion_config"])
        self.init_pose_cfg: NoiseToInitialPoseConfig = self.motion_cfg.noise_to_initial_pose
        self._soft_dof_pos_limits: torch.Tensor | None = None  # derived from get_dof_limits_properties on first reset

    def setup(self) -> None:
        if self._env.robot_config.asset.fix_base_link:
            raise ValueError(
                "MotionCommand writes the robot root pose from the motion clip and requires a floating base "
                "(robot.asset.fix_base_link=False)"
            )
        self.num_envs = self._env.num_envs
        self.device = self._env.device

        robot_body_names = self._env.simulator.body_names
        physical_root = self._env.simulator.root_body_name
        if physical_root is None:
            raise ValueError("MotionCommand needs the physical articulation root in robot.body_names.")
        if self.motion_cfg.root_body is None:
            root_names = [physical_root]
        else:
            try:
                root_names = expand_name_spec(
                    [self.motion_cfg.root_body], self._env.robot_config.body_tags, robot_body_names, kind="body"
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(f"MotionConfig.root_body={self.motion_cfg.root_body!r}: {exc}") from exc
        if root_names != [physical_root]:
            raise ValueError(
                f"MotionConfig.root_body={self.motion_cfg.root_body!r} must resolve to the physical root "
                f"{physical_root!r}; got {root_names}."
            )
        self.root_body_index = robot_body_names.index(physical_root)
        robot_body_names_alias = [FAKE_BODY_NAME_ALIASES.get(bn, bn) for bn in robot_body_names]

        robot_joint_names = self._env.simulator.dof_names

        # 1. load motion data
        self.motion = self._load_motion(robot_body_names_alias, robot_joint_names)

        # Store body and joint indexes for interpolation
        self._body_indexes_in_motion = self.motion._body_indexes
        self._joint_indexes_in_motion = self.motion._joint_indexes

        # Maybe prepend interpolated transition from default pose
        self._maybe_add_default_pose_transition(prepend=True)

        # Maybe append interpolated transition back to default pose
        self._maybe_add_default_pose_transition(prepend=False)

        # 2. get the indexes of the reference frame and the tracked links
        self.ref_body_index = robot_body_names.index(self.motion_cfg.body_name_ref[0])  # int
        self.tracked_body_indexes = self._get_index_of_a_in_b(
            self.motion_cfg.body_names_to_track, robot_body_names, self.device
        )
        self.refresh_motion_indexes()

        # 3. get the name of the object, or indices of the object
        if self.motion.has_object:
            # Derive the object name from the registered rigid object (object names vary
            # per scene, e.g. "box").
            rigid_object_names = self._env.simulator.object_registry.get_names_by_type(ObjectType.INDIVIDUAL)
            if not rigid_object_names:
                raise RuntimeError("Set 'has_object' to true, but loaded no rigid bodies in the scene.")
            self.object_name = rigid_object_names[0]

        # 4. get the adaptive timesteps sampler
        if self.motion_cfg.use_adaptive_timesteps_sampler:
            self.adaptive_timesteps_sampler = AdaptiveTimestepsSampler(
                self.motion.time_step_total, self.device, int(1 / (self._env.dt))
            )

        # 5. metrics
        self.metrics: dict[str, torch.Tensor] = {}

        noise_scale = self.init_pose_cfg.overall_noise_scale
        self._root_pos_noise = torch.tensor(self.init_pose_cfg.root_pos, device=self.device) * noise_scale
        self._root_rot_noise_rpy = torch.tensor(self.init_pose_cfg.root_rot, device=self.device) * noise_scale
        self._root_vel_noise = torch.tensor(self.init_pose_cfg.root_lin_vel, device=self.device) * noise_scale
        self._root_ang_vel_noise_rpy = torch.tensor(self.init_pose_cfg.root_ang_vel, device=self.device) * noise_scale
        self._obj_pos_noise = torch.tensor([self.init_pose_cfg.object_pos], device=self.device) * noise_scale

        self.init_buffers()

        # 6. visualization markers for isaacsim
        if self._env.viewer and self._env.simulator.get_simulator_type() == SimulatorType.ISAACSIM:
            self._setup_visualization_markers_for_isaacsim()

    def on_episode_end(self, env_ids: torch.Tensor) -> None:
        """Record in the adaptive sampler the time steps at which the ended episodes failed.

        Training only, so evaluation episodes don't contaminate the training sampler's failure distribution.
        """
        if not self.motion_cfg.use_adaptive_timesteps_sampler or self._env.is_evaluating:
            return
        episode_failed = self._env.termination_manager.terminated[env_ids]
        if torch.any(episode_failed):
            self.adaptive_timesteps_sampler.update_current_bin_failed_count(self.time_steps[env_ids][episode_failed])

    def refresh_motion_indexes(self) -> None:
        """Read the loaded motion's body and joint index tables, and the reference, root and tracked bodies on its raw
        (motion-file) body axis; call again after replacing ``self.motion``."""
        self._body_indexes_in_motion = self.motion._body_indexes
        self._joint_indexes_in_motion = self.motion._joint_indexes
        self._motion_tracked_body_indexes = self._body_indexes_in_motion[self.tracked_body_indexes]
        self._motion_ref_body_index = int(self._body_indexes_in_motion[self.ref_body_index])
        self._motion_root_body_index = int(self._body_indexes_in_motion[self.root_body_index])

    def _load_motion(
        self, robot_body_names: list[str], robot_joint_names: list[str]
    ) -> MotionLoader | MultiMotionLoader:
        """Load the configured motion file or directory (``robot_body_names`` with the fake bodies aliased)."""
        assert self.motion_cfg.motion_file or self.motion_cfg.motion_dir, (
            "Either motion_file or motion_dir must be set in MotionConfig"
        )
        if self.motion_cfg.motion_dir:
            return MultiMotionLoader(
                self.motion_cfg.motion_dir, robot_body_names, robot_joint_names, device=self.device
            )
        return MotionLoader(self.motion_cfg.motion_file, robot_body_names, robot_joint_names, device=self.device)

    def on_episode_start(self, env_ids: torch.Tensor | None) -> None:
        """Start new episodes in ``env_ids``: sample their time steps and write the robot and object poses."""
        env_ids = self._ensure_index_tensor(env_ids)
        if env_ids.numel() == 0:
            return
        self._sample_motion_frames(env_ids)
        self._initialize_reset_states(env_ids)

    def _sample_motion_frames(self, env_ids: torch.Tensor) -> None:
        """Set ``motion_ids`` and ``time_steps`` of the resetting environments."""
        n = env_ids.numel()
        num_motions = self.motion.num_motions

        # 0. Sample the time steps (and, for the adaptive sampler, the motion id).
        adaptive_global_idx = None
        if self.motion_cfg.use_adaptive_timesteps_sampler:
            # The sampler bins failures over the GLOBAL concatenated-motion frame
            # axis, so it must return a global frame index here. The motion id is
            # then derived from that index (NOT chosen independently), keeping the
            # failure-prioritized phase attached to the motion it was recorded on.
            adaptive_global_idx = self.adaptive_timesteps_sampler.sample_global_time_steps(n)
            phase = None
        else:
            phase = torch.rand(n, device=self.device)

        if self._env.is_evaluating:
            # Eval forces every env through the uniform/else branch below, which
            # indexes `phase`, so it must be a real zero tensor even when the
            # adaptive sampler left it as None.
            phase = torch.zeros(n, device=self.device)
            adaptive_global_idx = None  # eval starts every env at its motion's first frame

        if adaptive_global_idx is not None:
            # Map global frame index -> (motion_id, time_step). searchsorted on the
            # per-motion end indices yields the clip whose [start, end) contains it.
            motion_ids = torch.searchsorted(self.motion.motion_end_idx, adaptive_global_idx, right=True)
            motion_ids = motion_ids.clamp_(0, num_motions - 1)
            self.motion_ids[env_ids] = motion_ids
            start_idx = self.motion.motion_start_idx[motion_ids]
            end_idx = self.motion.motion_end_idx[motion_ids]
            self.time_steps[env_ids] = adaptive_global_idx.clamp(start_idx, end_idx - 1)
        else:
            # Uniform path (or eval): randomly assign each env to a motion, sample
            # a phase within that motion's range.
            self.motion_ids[env_ids] = torch.randint(0, num_motions, (n,), device=self.device)
            start_idx = self.motion.motion_start_idx[self.motion_ids[env_ids]]
            end_idx = self.motion.motion_end_idx[self.motion_ids[env_ids]]
            motion_len = end_idx - start_idx
            self.time_steps[env_ids] = start_idx + (phase * (motion_len - 1).float()).long()
        self._apply_start_at_first_frame(env_ids, start_idx)
        self._move_off_last_frame(env_ids, start_idx, end_idx)

    def _apply_start_at_first_frame(self, env_ids: torch.Tensor, start_idx: torch.Tensor) -> None:
        """Move the sampled frames of ``env_ids`` to their clip's first frame ``start_idx`` with
        ``start_at_timestep_zero_prob``."""
        # Handle start_at_timestep_zero_prob (reset to start of assigned motion)
        prob = self.motion_cfg.start_at_timestep_zero_prob
        if prob >= 1.0:
            self.time_steps[env_ids] = start_idx
        elif prob > 0.0:
            subset = self.time_steps[env_ids]
            rand_vals = torch.rand_like(subset, dtype=torch.float32)
            subset = torch.where(rand_vals < prob, start_idx, subset)
            self.time_steps[env_ids] = subset

    def _move_off_last_frame(self, env_ids: torch.Tensor, start_idx: torch.Tensor, end_idx: torch.Tensor) -> None:
        """Move the sampled frames of ``env_ids`` that are on their clip's last frame (clips ``[start_idx, end_idx)``)
        to the frame before it."""
        # If the motion is at the last timestep, set it to the second last timestep;
        # Otherwise, update_tasks_callback will advance the timestep to the next timestep -> out of bounds error.
        # A one-frame clip stays on its only frame.
        already_last_timestep_mask = self.time_steps[env_ids] >= end_idx - 1
        second_last = torch.maximum(end_idx - 2, start_idx)
        self.time_steps[env_ids] = torch.where(already_last_timestep_mask, second_last, self.time_steps[env_ids])

    def _initialize_reset_states(self, env_ids: torch.Tensor) -> None:
        """Write the (noised) reference state at the sampled frames of ``env_ids`` into the simulator."""
        # 1. Get the root/body poses from the motion data
        time_steps = self.time_steps[env_ids]
        root = self._motion_root_body_index
        root_pos = self.motion._body_pos_w[time_steps, root] + self._env.simulator.scene.env_origins[env_ids]
        root_rot = self.motion._body_quat_w[time_steps, root]
        root_lin_vel = self.motion._body_lin_vel_w[time_steps, root]
        root_ang_vel = self.motion._body_ang_vel_w[time_steps, root]

        dof_pos = self.motion._joint_pos[time_steps[:, None], self._joint_indexes_in_motion]
        dof_vel = self.motion._joint_vel[time_steps[:, None], self._joint_indexes_in_motion]

        # 2. Adding noise
        # 2.1 prepare the noise scale
        dof_pos_noise = self.init_pose_cfg.dof_pos * self.init_pose_cfg.overall_noise_scale  # float
        root_pos_noise = self._root_pos_noise  # (3,)
        root_rot_noise_rpy = self._root_rot_noise_rpy  # (3,)
        root_vel_noise = self._root_vel_noise  # (3,)
        root_ang_vel_noise_rpy = self._root_ang_vel_noise_rpy  # (3,)

        # 2.2 Adding noise to dof_pos, root_pos, root_vel, root_ang_vel, root_rot
        # 1.2.1 dof_pos
        target_dof_pos = (
            dof_pos + (torch.rand(dof_pos.shape, device=self.device) - 0.5) * 2 * dof_pos_noise
        )  # (num_envs, num_dofs)
        if self._soft_dof_pos_limits is None:
            self._soft_dof_pos_limits = soft_limits(
                self._env.simulator.get_dof_limits_properties()[0], self.init_pose_cfg.soft_dof_pos_limit
            )  # (num_dofs, 2)
        target_dof_pos = torch.clip(target_dof_pos, self._soft_dof_pos_limits[:, 0], self._soft_dof_pos_limits[:, 1])

        # 1.2.2 dof_vel no noise
        target_dof_vel = dof_vel

        # 1.2.3 root_pos
        target_root_pos = root_pos + (
            torch.rand(root_pos.shape, device=self.device) - 0.5
        ) * 2 * root_pos_noise.unsqueeze(0)  # (num_envs, 3)

        # 1.2.4 root_rot
        rand_sample_rpy = (torch.rand((len(env_ids), 3), device=self.device) - 0.5) * 2 * root_rot_noise_rpy
        orientations_delta = quat_from_euler_xyz(
            rand_sample_rpy[:, 0], rand_sample_rpy[:, 1], rand_sample_rpy[:, 2]
        )  # (num_envs, 4), xyzw
        target_root_rot = quat_mul(orientations_delta, root_rot, w_last=True)  # (num_envs, 4), xyzw

        # 1.2.5 root_lin_vel
        target_root_lin_vel = root_lin_vel + (
            torch.rand(root_lin_vel.shape, device=self.device) - 0.5
        ) * 2 * root_vel_noise.unsqueeze(0)  # (num_envs, 3)

        # 1.2.6 root_ang_vel
        target_root_ang_vel = root_ang_vel + (
            torch.rand(root_ang_vel.shape, device=self.device) - 0.5
        ) * 2 * root_ang_vel_noise_rpy.unsqueeze(0)  # (num_envs, 3)

        # 3. Set the robot states in simulator
        self._env.simulator.dof_pos[env_ids] = target_dof_pos
        self._env.simulator.dof_vel[env_ids] = target_dof_vel

        self._env.simulator.robot_root_states[env_ids, :3] = target_root_pos
        self._env.simulator.robot_root_states[env_ids, 3:7] = target_root_rot
        self._env.simulator.robot_root_states[env_ids, 7:10] = target_root_lin_vel
        self._env.simulator.robot_root_states[env_ids, 10:13] = target_root_ang_vel

        # 4. Set the object states in simulator
        if self.motion.has_object:
            obj_pos = self.motion._object_pos_w[time_steps] + self._env.simulator.scene.env_origins[env_ids]
            obj_ori = self.motion._object_quat_w[time_steps]
            obj_lin_vel = self.motion._object_lin_vel_w[time_steps]

            # 4.2 add noise to the object states
            obj_pos_noise = self._obj_pos_noise  # (1, 3)
            target_obj_pos = obj_pos + (torch.rand(obj_pos.shape, device=self.device) - 0.5) * 2 * obj_pos_noise

            object_states = torch.cat(
                [target_obj_pos, obj_ori, obj_lin_vel, torch.zeros_like(obj_lin_vel)], dim=-1
            )  # (num_envs, 13): pos(3) + quat(4) + lin_vel(3) + ang_vel(3)
            # 4.3 set the object states in simulator
            self._env.simulator.set_actor_states([self.object_name], env_ids, object_states)

        # Observations, terminations and step()'s metrics read the targets before step() refreshes them.
        # A reset from inside step() is followed by that refresh.
        if not self._stepping and self.refresh_targets_on_reset:
            self.update_relative_body_targets()

    def step(self) -> None:
        """Advance the clip once per control frame, after rewards and resets and before observations."""
        self.update_metrics()
        # 0. update time steps, all motion joint/body poses are updated automatically with the time steps.
        advance_mask = torch.ones_like(self.time_steps, dtype=torch.bool)

        # Handle freeze_at_timestep_zero_prob: for envs at their motion's start, randomly decide whether to advance
        freeze_prob = self.motion_cfg.freeze_at_timestep_zero_prob
        if freeze_prob > 0.0:
            zero_mask = self.time_steps == self.motion.motion_start_idx[self.motion_ids]
            if zero_mask.any():
                rand_vals = torch.rand(self.num_envs, device=self.device)
                freeze_mask = (rand_vals < freeze_prob) & zero_mask
                advance_mask = advance_mask & ~freeze_mask

        self._advance_time_steps(advance_mask)

        # BeyondMimic-style behavior: when the clip ends, resample motion and
        # reset robot/object state without terminating the whole episode.
        per_motion_end = self.motion.motion_end_idx[self.motion_ids]
        ended_env_ids = torch.where(self.time_steps >= per_motion_end)[0]
        if ended_env_ids.numel() > 0:
            self._stepping = True
            try:
                self.on_episode_start(ended_env_ids)
            finally:
                self._stepping = False
            # Flush the mutated root/dof state into the simulator so that
            # rigid-body positions are up-to-date for downstream consumers
            # (termination checks, observations, rewards).
            self._env.simulator.forward_kinematics()
            # The teleport is an observation reset: re-render these envs' sensors, then drop their
            # history. It is not an episode start, so the EPISODE_START re-render does not run.
            simulator = self._env.simulator
            simulator.sensor_manager.reset_contacts(ended_env_ids)
            simulator.render_sensors(ended_env_ids, simulator.simulator_config.sim.num_rerenders_on_reset)
            self._env.observation_manager.on_episode_start(ended_env_ids)

        self.update_relative_body_targets()

        ### update the adaptive timesteps sampler (training only — eval episodes
        ### must not decay/fold failure stats into the training sampler).
        if self.motion_cfg.use_adaptive_timesteps_sampler and not self._env.is_evaluating:
            self.adaptive_timesteps_sampler.update_bin_failed_count()

    def _advance_time_steps(self, advance_mask: torch.Tensor) -> None:
        """Advance the reference frame of every environment selected by ``advance_mask`` by one."""
        self.time_steps += advance_mask.long()

    def update_relative_body_targets(self) -> None:
        """Recompute the tracked bodies' target poses for the current motion frame and robot pose.

        Does not advance the motion clip.
        """
        # definition of body_pos/quat_relative_w:
        # If I take this motion data and adapt it to where my robot currently is
        # (accounting for position(x, y) offset and yaw difference of a reference body),
        # what should each body part's target pose be?

        ## 1.0 get the reference body poses

        # Issue:
        # ------------------------------------------------------------
        # Immediately after reset (self._env.episode_length_buf == 0), the root and DOF writes
        # update robot_root_pos_w and robot_root_quat_w, but on a backend whose body poses lag
        # until the next forward-kinematics pass, robot_body_pos_w and robot_body_quat_w still
        # hold the pre-reset poses, so robot_ref_pos_w and robot_ref_quat_w would be stale.
        # Derived body states can remain stale until the next physics update.

        # Solution:
        # ------------------------------------------------------------
        # if episode_length_buf == 0, use robot_root_pos_w and robot_root_quat_w as reference body.
        # else, use configured reference body as reference body.
        use_root = (self._env.episode_length_buf == 0).unsqueeze(1).float()

        if self.motion_root_anchor_on_episode_start:
            ref_pos_w = self.root_pos_w * use_root + self.ref_pos_w * (1 - use_root)
            ref_quat_w = self.root_quat_w * use_root + self.ref_quat_w * (1 - use_root)
        else:
            ref_pos_w, ref_quat_w = self.ref_pos_w, self.ref_quat_w
        robot_ref_pos_w = self.robot_root_pos_w * use_root + self.robot_ref_pos_w * (1 - use_root)
        robot_ref_quat_w = self.robot_root_quat_w * use_root + self.robot_ref_quat_w * (1 - use_root)

        ## 1.1 expand to match the number of body parts
        num_bodies = len(self.motion_cfg.body_names_to_track)
        ref_pos_w_expanded = ref_pos_w[:, None, :].expand(-1, num_bodies, -1)
        ref_quat_w_expanded = ref_quat_w[:, None, :].expand(-1, num_bodies, -1)
        robot_ref_pos_w_expanded = robot_ref_pos_w[:, None, :].expand(-1, num_bodies, -1)
        robot_ref_quat_w_expanded = robot_ref_quat_w[:, None, :].expand(-1, num_bodies, -1)

        ## 1.2 compute the relative body poses, anchored at the robot anchor's xy and the reference anchor's height
        delta_pos_w_height = ref_pos_w_expanded - robot_ref_pos_w_expanded
        delta_pos_w_height[..., :2] = 0.0  # adjusting for height differences
        self.body_pos_relative_w, self.body_quat_relative_w = anchor_reference_bodies(
            robot_ref_pos_w_expanded + delta_pos_w_height,
            robot_ref_quat_w_expanded,
            ref_pos_w_expanded,
            ref_quat_w_expanded,
            self.body_pos_w,
            self.body_quat_w,
        )

    @property
    def command(self) -> torch.Tensor:
        return torch.cat([self.joint_pos, self.joint_vel], dim=1)

    #########################################################################################
    ## Robot from motion data
    #########################################################################################
    @property
    def joint_pos(self) -> torch.Tensor:
        return self.motion._joint_pos[self.time_steps[:, None], self._joint_indexes_in_motion]

    @property
    def joint_vel(self) -> torch.Tensor:
        return self.motion._joint_vel[self.time_steps[:, None], self._joint_indexes_in_motion]

    @property
    def body_pos_w(self) -> torch.Tensor:
        return (
            self.motion._body_pos_w[self.time_steps[:, None], self._motion_tracked_body_indexes]
            + self._env.simulator.scene.env_origins[:, None, :]
        )

    @property
    def body_quat_w(self) -> torch.Tensor:
        return self.motion._body_quat_w[self.time_steps[:, None], self._motion_tracked_body_indexes]

    @property
    def body_lin_vel_w(self) -> torch.Tensor:
        return self.motion._body_lin_vel_w[self.time_steps[:, None], self._motion_tracked_body_indexes]

    @property
    def body_ang_vel_w(self) -> torch.Tensor:
        return self.motion._body_ang_vel_w[self.time_steps[:, None], self._motion_tracked_body_indexes]

    @property
    def ref_pos_w(self) -> torch.Tensor:
        return (
            self.motion._body_pos_w[self.time_steps, self._motion_ref_body_index]
            + self._env.simulator.scene.env_origins
        )

    @property
    def ref_quat_w(self) -> torch.Tensor:
        return self.motion._body_quat_w[self.time_steps, self._motion_ref_body_index]

    @property
    def ref_lin_vel_w(self) -> torch.Tensor:
        return self.motion._body_lin_vel_w[self.time_steps, self._motion_ref_body_index]

    @property
    def ref_ang_vel_w(self) -> torch.Tensor:
        return self.motion._body_ang_vel_w[self.time_steps, self._motion_ref_body_index]

    @property
    def root_pos_w(self) -> torch.Tensor:
        return (
            self.motion._body_pos_w[self.time_steps, self._motion_root_body_index]
            + self._env.simulator.scene.env_origins
        )

    @property
    def root_quat_w(self) -> torch.Tensor:
        return self.motion._body_quat_w[self.time_steps, self._motion_root_body_index]

    @property
    def root_lin_vel_w(self) -> torch.Tensor:
        return self.motion._body_lin_vel_w[self.time_steps, self._motion_root_body_index]

    @property
    def root_ang_vel_w(self) -> torch.Tensor:
        return self.motion._body_ang_vel_w[self.time_steps, self._motion_root_body_index]

    #########################################################################################
    ## Robot from simulator
    #########################################################################################
    @property
    def robot_joint_pos(self) -> torch.Tensor:
        return self._env.simulator.dof_pos  # (num_envs, num_dofs)

    @property
    def robot_joint_vel(self) -> torch.Tensor:
        return self._env.simulator.dof_vel

    @property
    def robot_body_pos_w(self) -> torch.Tensor:
        return self._env.simulator.rigid_body_pos_w[:, self.tracked_body_indexes, :]

    @property
    def robot_body_quat_w(self) -> torch.Tensor:
        return self._env.simulator.rigid_body_quat_w[:, self.tracked_body_indexes, :]  # xyzw

    @property
    def robot_body_lin_vel_w(self) -> torch.Tensor:
        return self._env.simulator.rigid_body_lin_vel_w[:, self.tracked_body_indexes, :]

    @property
    def robot_body_ang_vel_w(self) -> torch.Tensor:
        return self._env.simulator.rigid_body_ang_vel_w[:, self.tracked_body_indexes, :]

    @property
    def robot_root_pos_w(self) -> torch.Tensor:
        return self._env.simulator.robot_root_states[:, :3]

    @property
    def robot_root_quat_w(self) -> torch.Tensor:
        return self._env.simulator.robot_root_states[:, 3:7]

    @property
    def robot_root_lin_vel_w(self) -> torch.Tensor:
        return self._env.simulator.robot_root_states[:, 7:10]

    @property
    def robot_root_ang_vel_w(self) -> torch.Tensor:
        return self._env.simulator.robot_root_states[:, 10:13]

    @property
    def robot_ref_pos_w(self) -> torch.Tensor:
        return self._env.simulator.rigid_body_pos_w[:, self.ref_body_index, :]

    @property
    def robot_ref_quat_w(self) -> torch.Tensor:
        return self._env.simulator.rigid_body_quat_w[:, self.ref_body_index, :]  # xyzw

    @property
    def robot_ref_lin_vel_w(self) -> torch.Tensor:
        return self._env.simulator.rigid_body_lin_vel_w[:, self.ref_body_index, :]

    @property
    def robot_ref_ang_vel_w(self) -> torch.Tensor:
        return self._env.simulator.rigid_body_ang_vel_w[:, self.ref_body_index, :]

    #########################################################################################
    ## Object from motion data
    #########################################################################################
    @property
    def object_pos_w(self) -> torch.Tensor:
        # Applies env origins, but ideally we should rely on the simulator
        return self.motion.object_pos_w[self.time_steps] + self._env.simulator.scene.env_origins

    @property
    def object_quat_w(self) -> torch.Tensor:
        return self.motion.object_quat_w[self.time_steps]

    @property
    def object_lin_vel_w(self) -> torch.Tensor:
        return self.motion.object_lin_vel_w[self.time_steps]

    #########################################################################################
    ## Object from simulator
    #########################################################################################
    def _simulator_object_states(self) -> torch.Tensor:
        """Current object states [num_envs, 13] via the unified actor API.

        Reads through ``get_actor_states`` rather than indexing ``all_root_states``
        directly: on MuJoCo ``all_root_states`` is robot-only, so indexing it with an
        object index would be out of bounds. The unified API resolves the object's own
        per-env state on every backend.
        """
        return self._env.simulator.get_actor_states([self.object_name], env_ids=None)

    @property
    def simulator_object_pos_w(self) -> torch.Tensor:
        return self._simulator_object_states()[:, :3]

    @property
    def simulator_object_quat_w(self) -> torch.Tensor:
        return self._simulator_object_states()[:, 3:7]

    @property
    def simulator_object_lin_vel_w(self) -> torch.Tensor:
        return self._simulator_object_states()[:, 7:10]

    #########################################################################################
    ## Methods that does not fit into setup/step/reset pattern
    #########################################################################################

    def init_buffers(self) -> None:
        self.time_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.motion_ids = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.body_pos_relative_w = torch.zeros(
            self.num_envs, len(self.motion_cfg.body_names_to_track), 3, device=self.device
        )
        self.body_quat_relative_w = torch.zeros(
            self.num_envs, len(self.motion_cfg.body_names_to_track), 4, device=self.device
        )
        self.body_quat_relative_w[:, :, 0] = 1.0

        if self.motion_cfg.use_adaptive_timesteps_sampler:
            self.adaptive_timesteps_sampler.init_buffers()

    def update_metrics(self) -> None:
        """Update the metrics. After action, before step() is called."""
        self.metrics["motion/error_ref_pos"] = torch.norm(self.ref_pos_w - self.robot_ref_pos_w, dim=-1)
        self.metrics["motion/error_ref_rot"] = quat_error_magnitude(self.ref_quat_w, self.robot_ref_quat_w)
        self.metrics["motion/error_ref_lin_vel"] = torch.norm(self.ref_lin_vel_w - self.robot_ref_lin_vel_w, dim=-1)
        self.metrics["motion/error_ref_ang_vel"] = torch.norm(self.ref_ang_vel_w - self.robot_ref_ang_vel_w, dim=-1)

        self.metrics["motion/error_body_pos"] = torch.norm(
            self.body_pos_relative_w - self.robot_body_pos_w, dim=-1
        ).mean(dim=-1)

        self.metrics["motion/error_body_rot"] = quat_error_magnitude(
            self.body_quat_relative_w, self.robot_body_quat_w
        ).mean(dim=-1)

        self.metrics["motion/error_body_lin_vel"] = torch.norm(
            self.body_lin_vel_w - self.robot_body_lin_vel_w, dim=-1
        ).mean(dim=-1)
        self.metrics["motion/error_body_ang_vel"] = torch.norm(
            self.body_ang_vel_w - self.robot_body_ang_vel_w, dim=-1
        ).mean(dim=-1)

        self.metrics["motion/error_joint_pos"] = torch.norm(self.joint_pos - self.robot_joint_pos, dim=-1)
        self.metrics["motion/error_joint_vel"] = torch.norm(self.joint_vel - self.robot_joint_vel, dim=-1)

        if self.motion_cfg.use_adaptive_timesteps_sampler:
            self.adaptive_timesteps_sampler.get_stats()
            self.metrics["motion/adaptive_timesteps_sampler_entropy"] = self.adaptive_timesteps_sampler.metrics[
                "sampling_entropy"
            ]
            self.metrics["motion/adaptive_timesteps_sampler_top1_prob"] = self.adaptive_timesteps_sampler.metrics[
                "sampling_top1_prob"
            ]
            self.metrics["motion/adaptive_timesteps_sampler_top1_bin"] = self.adaptive_timesteps_sampler.metrics[
                "sampling_top1_bin"
            ]

    #########################################################################################
    ## Internal helpers
    #########################################################################################
    def _maybe_add_default_pose_transition(self, *, prepend: bool) -> None:
        """Shared path for optionally inserting default-pose interpolation before/after the clip."""
        enabled = self.motion_cfg.enable_default_pose_prepend if prepend else self.motion_cfg.enable_default_pose_append
        if not enabled:
            return

        duration = (
            self.motion_cfg.default_pose_prepend_duration_s
            if prepend
            else self.motion_cfg.default_pose_append_duration_s
        )
        if duration <= 0.0:
            return

        num_steps = round(duration / self._env.dt)
        if num_steps <= 1:
            logger.warning(
                "Default pose {} duration {}s is too short for dt {}; skipping augmentation.",
                "prepend" if prepend else "append",
                duration,
                self._env.dt,
            )
            return

        default_state = self._build_default_pose_state(use_motion_end=not prepend)

        action = "prepend" if prepend else "append"
        log_str = f"{action} {num_steps} interpolated frames ({duration}s) from default pose to motion"
        try:
            self._add_transition_to_motion(default_state, num_steps, prepend=prepend)
            logger.info(log_str)
        except Exception as exc:
            logger.error(f"Failed to {action} default pose transition: {exc}")
            raise RuntimeError(
                f"Critical error during motion interpolation setup: {exc}\n"
                "This indicates a mismatch in tensor dimensions during interpolation. "
                "Please check that the motion file and robot configuration are compatible."
            ) from exc

    def _build_default_pose_state(self, use_motion_end: bool = False) -> dict[str, torch.Tensor]:
        """Build the state dict representing the robot's default standing pose.

        By default, anchor root pos/yaw to the motion start; when use_motion_end is True, anchor to motion end.
        """
        init_state = self._env.robot_config.init_state
        joint_pos = self._env.default_dof_pos_base.squeeze(0).to(self.device)
        joint_vel = torch.zeros_like(joint_pos)

        init_root_quat = torch.tensor(init_state.orientation_xyzw, dtype=torch.float32, device=self.device).unsqueeze(0)
        init_roll, init_pitch, _ = get_euler_xyz(init_root_quat, w_last=True)

        motion_idx = -1 if use_motion_end else 0

        motion_root_pos = self.motion.body_pos_w[motion_idx, self.root_body_index].to(self.device)
        motion_root_quat = self.motion.body_quat_w[motion_idx, self.root_body_index].to(self.device).unsqueeze(0)
        _, _, motion_yaw = get_euler_xyz(motion_root_quat, w_last=True)

        # Keep z from init config but adopt the clip's x,y at the chosen anchor frame.
        default_root_pos = torch.tensor(
            [motion_root_pos[0], motion_root_pos[1], init_state.position[2]],
            dtype=torch.float32,
            device=self.device,
        ).unsqueeze(0)
        # Keep roll/pitch from init config but adopt the clip's yaw at the chosen anchor frame.
        default_root_quat = quat_from_euler_xyz(
            init_roll.squeeze(0),
            init_pitch.squeeze(0),
            motion_yaw.squeeze(0),
        )
        default_root_lin_vel = torch.tensor(init_state.lin_vel, dtype=torch.float32, device=self.device)
        default_root_ang_vel = torch.tensor(init_state.ang_vel, dtype=torch.float32, device=self.device)

        body_states = self._capture_body_states(
            joint_pos,
            joint_vel,
            default_root_pos,
            default_root_quat,
            default_root_lin_vel,
            default_root_ang_vel,
        )

        default_body_pos = self._map_robot_bodies_to_motion_order(body_states["pos"])
        default_body_quat = self._map_robot_bodies_to_motion_order(body_states["quat"])
        default_body_lin_vel = self._map_robot_bodies_to_motion_order(body_states["lin_vel"])
        default_body_ang_vel = self._map_robot_bodies_to_motion_order(body_states["ang_vel"])

        if self.motion.has_object:
            object_pos = self.motion._object_pos_w[motion_idx].to(self.device)
            object_quat = self.motion._object_quat_w[motion_idx].to(self.device)
            object_lin_vel = self.motion._object_lin_vel_w[motion_idx].to(self.device)
        else:
            object_pos = torch.zeros(0, 3, device=self.device, dtype=torch.float32)
            object_quat = torch.zeros(0, 4, device=self.device, dtype=torch.float32)
            object_lin_vel = torch.zeros(0, 3, device=self.device, dtype=torch.float32)

        return {
            "joint_pos": joint_pos.clone(),
            "joint_vel": joint_vel,
            "root_pos": default_root_pos,
            "root_quat": default_root_quat,
            "root_lin_vel": default_root_lin_vel,
            "root_ang_vel": default_root_ang_vel,
            "body_pos": default_body_pos,
            "body_quat": default_body_quat,
            "body_lin_vel": default_body_lin_vel,
            "body_ang_vel": default_body_ang_vel,
            "object_pos": object_pos,
            "object_quat": object_quat,
            "object_lin_vel": object_lin_vel,
        }

    def _add_transition_to_motion(self, default_state: dict[str, torch.Tensor], num_steps: int, prepend: bool) -> None:
        """Add interpolated frames either before or after the motion data."""
        assert self._body_indexes_in_motion is not None
        assert self._joint_indexes_in_motion is not None

        if num_steps <= 0:
            return

        device = self.device
        dtype = self.motion._joint_pos.dtype

        default_motion_state = self._default_motion_state(default_state, dtype=dtype, device=device)
        motion_state = self._motion_state(0 if prepend else -1, dtype=dtype, device=device)

        start_state = default_motion_state if prepend else motion_state
        target_state = motion_state if prepend else default_motion_state
        drop_first, drop_last = (False, True) if prepend else (True, False)

        self._build_and_apply_transition(
            start_state=start_state,
            target_state=target_state,
            num_steps=num_steps,
            prepend=prepend,
            drop_first=drop_first,
            drop_last=drop_last,
            dtype=dtype,
            device=device,
        )

    def _slerp_quat_sequence(self, start: torch.Tensor, end: torch.Tensor, alphas: torch.Tensor) -> torch.Tensor:
        """Spherically interpolate quaternions across multiple time steps."""
        if alphas.numel() == 0:
            return start.new_zeros((0,) + start.shape)

        num_steps = alphas.shape[0]
        start_expand = start.unsqueeze(0).expand(num_steps, -1, -1)
        end_expand = end.unsqueeze(0).expand(num_steps, -1, -1)
        alpha_flat = alphas.repeat_interleave(start.shape[0]).unsqueeze(-1)
        blended = slerp(
            start_expand.reshape(-1, 4),
            end_expand.reshape(-1, 4),
            alpha_flat,
        )
        return blended.view(num_steps, start.shape[0], 4)

    def _capture_body_states(
        self,
        joint_pos: torch.Tensor,
        joint_vel: torch.Tensor,
        root_pos: torch.Tensor,
        root_quat: torch.Tensor,
        root_lin_vel: torch.Tensor,
        root_ang_vel: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Capture body states by temporarily setting the robot state in the simulator."""
        simulator = self._env.simulator
        env_id = 0
        env_origin = simulator.scene.env_origins[env_id].to(self.device)

        root_backup = simulator.robot_root_states[env_id].clone()
        dof_pos_backup = simulator.dof_pos[env_id].clone()
        dof_vel_backup = simulator.dof_vel[env_id].clone()

        try:
            simulator.robot_root_states[env_id, :3] = root_pos + env_origin
            simulator.robot_root_states[env_id, 3:7] = root_quat
            simulator.robot_root_states[env_id, 7:10] = root_lin_vel
            simulator.robot_root_states[env_id, 10:13] = root_ang_vel
            simulator.dof_pos[env_id] = joint_pos
            simulator.dof_vel[env_id] = joint_vel
            simulator.forward_kinematics()

            body_pos = (simulator.rigid_body_pos_w[env_id] - env_origin).clone()
            body_quat = simulator.rigid_body_quat_w[env_id].clone()
            body_lin_vel = simulator.rigid_body_lin_vel_w[env_id].clone()
            body_ang_vel = simulator.rigid_body_ang_vel_w[env_id].clone()
        finally:
            simulator.robot_root_states[env_id] = root_backup
            simulator.dof_pos[env_id] = dof_pos_backup
            simulator.dof_vel[env_id] = dof_vel_backup
            simulator.forward_kinematics()

        return {
            "pos": body_pos,
            "quat": body_quat,
            "lin_vel": body_lin_vel,
            "ang_vel": body_ang_vel,
        }

    def _map_robot_bodies_to_motion_order(self, robot_tensor: torch.Tensor) -> torch.Tensor:
        """Map robot body tensor to motion data order using body indexes."""
        assert self._body_indexes_in_motion is not None
        num_motion_bodies = self.motion._body_pos_w.shape[1]
        motion_shape = (num_motion_bodies,) + robot_tensor.shape[1:]
        motion_tensor = torch.zeros(motion_shape, device=robot_tensor.device, dtype=robot_tensor.dtype)
        motion_tensor[self._body_indexes_in_motion] = robot_tensor
        return motion_tensor

    def _map_robot_joints_to_motion_order(
        self, robot_tensor: torch.Tensor, num_motion_joints: int | None = None
    ) -> torch.Tensor:
        """Map robot joint tensor to motion data order using joint indexes."""
        assert self._joint_indexes_in_motion is not None
        if num_motion_joints is None:
            num_motion_joints = self.motion._joint_pos.shape[1]
        motion_shape = robot_tensor.shape[:-1] + (num_motion_joints,)
        motion_tensor = torch.zeros(motion_shape, device=robot_tensor.device, dtype=robot_tensor.dtype)
        motion_tensor[..., self._joint_indexes_in_motion] = robot_tensor
        return motion_tensor

    def _motion_state(self, idx: int, dtype: torch.dtype, device: torch.device) -> dict[str, torch.Tensor]:
        """Slice motion tensors at a given index into a state dict."""
        state = {
            "joint_pos": self.motion._joint_pos[idx].to(device=device, dtype=dtype),
            "joint_vel": self.motion._joint_vel[idx].to(device=device, dtype=dtype),
            "body_pos": self.motion._body_pos_w[idx].to(device=device, dtype=dtype),
            "body_quat": self.motion._body_quat_w[idx].to(device=device, dtype=dtype),
            "body_lin_vel": self.motion._body_lin_vel_w[idx].to(device=device, dtype=dtype),
            "body_ang_vel": self.motion._body_ang_vel_w[idx].to(device=device, dtype=dtype),
        }
        if self.motion.has_object:
            state["object_pos"] = self.motion._object_pos_w[idx].to(device=device, dtype=dtype)
            state["object_quat"] = self.motion._object_quat_w[idx].to(device=device, dtype=dtype)
            state["object_lin_vel"] = self.motion._object_lin_vel_w[idx].to(device=device, dtype=dtype)
        return state

    def _default_motion_state(
        self, default_state: dict[str, torch.Tensor], dtype: torch.dtype, device: torch.device
    ) -> dict[str, torch.Tensor]:
        """Map default robot-state tensors into motion order for interpolation."""
        state = {
            "joint_pos": self._map_robot_joints_to_motion_order(
                default_state["joint_pos"].to(device=device, dtype=dtype),
                num_motion_joints=self.motion._joint_pos.shape[1],
            ),
            "joint_vel": self._map_robot_joints_to_motion_order(
                default_state["joint_vel"].to(device=device, dtype=dtype),
                num_motion_joints=self.motion._joint_vel.shape[1],
            ),
            "body_pos": default_state["body_pos"].to(device=device, dtype=dtype),
            "body_quat": default_state["body_quat"].to(device=device, dtype=dtype),
            "body_lin_vel": default_state["body_lin_vel"].to(device=device, dtype=dtype),
            "body_ang_vel": default_state["body_ang_vel"].to(device=device, dtype=dtype),
        }
        if self.motion.has_object:
            state["object_pos"] = default_state["object_pos"].to(device=device, dtype=dtype)
            state["object_quat"] = default_state["object_quat"].to(device=device, dtype=dtype)
            state["object_lin_vel"] = default_state["object_lin_vel"].to(device=device, dtype=dtype)
        return state

    def _build_transition_segments(
        self,
        start: dict[str, torch.Tensor],
        target: dict[str, torch.Tensor],
        alphas: torch.Tensor,
        alphas_joint: torch.Tensor,
        alphas_body: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Linearly/spherically interpolate between start and target states."""

        def _lerp(a: torch.Tensor, b: torch.Tensor, view: torch.Tensor) -> torch.Tensor:
            return a.unsqueeze(0) + view * (b - a).unsqueeze(0)

        segments = {
            "joint_pos": _lerp(start["joint_pos"], target["joint_pos"], alphas_joint),
            "joint_vel": _lerp(start["joint_vel"], target["joint_vel"], alphas_joint),
            "body_pos": _lerp(start["body_pos"], target["body_pos"], alphas_body),
            "body_lin_vel": _lerp(start["body_lin_vel"], target["body_lin_vel"], alphas_body),
            "body_ang_vel": _lerp(start["body_ang_vel"], target["body_ang_vel"], alphas_body),
            "body_quat": self._slerp_quat_sequence(start["body_quat"], target["body_quat"], alphas),
        }

        if self.motion.has_object:
            segments["object_pos"] = _lerp(start["object_pos"], target["object_pos"], alphas_joint)
            segments["object_lin_vel"] = _lerp(start["object_lin_vel"], target["object_lin_vel"], alphas_joint)
            segments["object_quat"] = self._slerp_quat_sequence(
                start["object_quat"].unsqueeze(0), target["object_quat"].unsqueeze(0), alphas
            ).squeeze(1)

        return segments

    def _apply_transition_segments(self, segments: dict[str, torch.Tensor], prepend: bool) -> None:
        """Splice interpolated segments into motion data, either prepending or appending."""
        self.motion = self.motion.extend_with_segments(segments, prepend=prepend)

    def _build_and_apply_transition(
        self,
        start_state: dict[str, torch.Tensor],
        target_state: dict[str, torch.Tensor],
        num_steps: int,
        prepend: bool,
        drop_first: bool,
        drop_last: bool,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        """Shared interpolation path for prepend/append transitions."""
        if num_steps <= 0:
            return

        alphas = torch.linspace(0.0, 1.0, steps=num_steps + 1, device=device, dtype=dtype)
        if drop_first:
            alphas = alphas[1:]
        if drop_last:
            alphas = alphas[:-1]
        if alphas.numel() == 0:
            return

        alphas_joint = alphas.view(num_steps, 1)
        alphas_body = alphas.view(num_steps, 1, 1)

        segments = self._build_transition_segments(start_state, target_state, alphas, alphas_joint, alphas_body)
        self._apply_transition_segments(segments, prepend=prepend)

    def _setup_visualization_markers_for_isaacsim(self) -> None:
        from isaaclab.markers import VisualizationMarkers
        from isaaclab.markers.config import FRAME_MARKER_CFG, RAY_CASTER_MARKER_CFG

        visualization_markers_cfg = FRAME_MARKER_CFG.replace(
            prim_path="/Visuals/Command/real_robot",
        )
        visualization_markers_cfg.markers["frame"].scale = (0.2, 0.2, 0.2)
        real_robot_visualizer = VisualizationMarkers(visualization_markers_cfg)

        visualization_markers_cfg = FRAME_MARKER_CFG.replace(
            prim_path="/Visuals/Command/motion_robot",
        )
        visualization_markers_cfg.markers["frame"].scale = (0.2, 0.2, 0.2)
        motion_robot_visualizer = VisualizationMarkers(visualization_markers_cfg)
        self.visualization_markers = {
            "real_robot": real_robot_visualizer,
            "motion_robot": motion_robot_visualizer,
        }

        for body_names in self.motion_cfg.body_names_to_track:
            visualization_markers_cfg = RAY_CASTER_MARKER_CFG.replace(
                prim_path=f"/Visuals/Command/motion_robot_body/motion_{body_names}",
            )
            visualization_markers_cfg.markers["hit"].radius = 0.03
            visualization_markers_cfg.markers["hit"].visual_material.diffuse_color = (0.0, 1.0, 0.0)
            self.visualization_markers[f"motion_{body_names}"] = VisualizationMarkers(visualization_markers_cfg)

        if self.motion.has_object:
            visualization_markers_cfg = FRAME_MARKER_CFG.replace(
                prim_path="/Visuals/Command/real_object",
            )
            visualization_markers_cfg.markers["frame"].scale = (0.2, 0.2, 0.2)
            real_object_visualizer = VisualizationMarkers(visualization_markers_cfg)

            visualization_markers_cfg = FRAME_MARKER_CFG.replace(
                prim_path="/Visuals/Command/motion_object",
            )
            visualization_markers_cfg.markers["frame"].scale = (0.2, 0.2, 0.2)
            motion_object_visualizer = VisualizationMarkers(visualization_markers_cfg)

            self.visualization_markers["real_object"] = real_object_visualizer
            self.visualization_markers["motion_object"] = motion_object_visualizer

    def _ensure_index_tensor(self, env_ids: torch.Tensor | None) -> torch.Tensor:
        if env_ids is None:
            return torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        if isinstance(env_ids, torch.Tensor):
            return env_ids.to(device=self.device, dtype=torch.long)
        return torch.as_tensor(env_ids, device=self.device, dtype=torch.long)

    def _get_index_of_a_in_b(self, a_names: list[str], b_names: list[str], device: str = "cpu") -> torch.Tensor:
        indexes = []
        for name in a_names:
            assert name in b_names, f"The specified name ({name}) doesn't exist: {b_names}"
            indexes.append(b_names.index(name))
        return torch.tensor(indexes, dtype=torch.long, device=device)


def anchor_reference_bodies(
    anchor_pos: torch.Tensor,
    robot_anchor_quat: torch.Tensor,
    ref_anchor_pos: torch.Tensor,
    ref_anchor_quat: torch.Tensor,
    body_pos: torch.Tensor,
    body_quat: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference body poses ``body_pos`` / ``body_quat`` moved from the reference anchor onto the robot anchor: rotated
    by the yaw from ``ref_anchor_quat`` to ``robot_anchor_quat`` and placed at ``anchor_pos`` (quaternions ``xyzw``).
    The positions broadcast over the bodies; the quaternions must match ``body_quat``'s shape."""
    delta_quat = yaw_quat(
        quat_mul(robot_anchor_quat, quat_inverse(ref_anchor_quat, w_last=True), w_last=True), w_last=True
    )
    body_pos_anchored = anchor_pos + quat_apply(delta_quat, body_pos - ref_anchor_pos, w_last=True)
    return body_pos_anchored, quat_mul(delta_quat, body_quat, w_last=True)


def get_motion_command(env: PolicyTask) -> MotionCommand:
    """The environment's ``motion_command`` term."""
    motion_command = env.command_manager.get_term("motion_command")
    assert motion_command is not None, "motion_command not found in command manager"
    assert isinstance(motion_command, MotionCommand), f"Expected MotionCommand, got {type(motion_command)}"
    return motion_command
