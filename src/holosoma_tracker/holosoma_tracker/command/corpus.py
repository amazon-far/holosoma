"""The motion corpus a tracker samples its clips from: clip file names and frame counts.

Every rank sees the whole corpus directory. Ranks read the frame counts of a strided share of the clips from the NPZ
headers and combine them, so building the corpus metadata costs one pass over the catalog regardless of world size.
``motion_dir``, the catalog and the clips resolve through the registered path loaders (``holosoma.utils.path``), as a
core ``MultiMotionLoader`` directory does.
"""

from __future__ import annotations

import dataclasses
import hashlib
import re
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.distributed as dist

from holosoma.managers.command.terms.wbt import MotionLoader
from holosoma.utils.file_cache import cached_open
from holosoma.utils.path import resolve_path, resolve_paths
from holosoma_tracker import distributed

if TYPE_CHECKING:
    from holosoma_tracker.command.loader import TrackerMultiMotionLoader

CLIP_NAMESPACE = "--"


def clip_key(file_name: str) -> str:
    """A clip's name without its ``<source>--`` namespace and ``.npz`` suffix."""
    stem = Path(file_name).stem
    _source, separator, clip = stem.partition(CLIP_NAMESPACE)
    return clip if separator else stem


def read_catalog(path: Path | str) -> list[str]:
    """Sorted clip file names of a catalog file: one ``<clip>.npz`` per line, ``#`` comments and blank lines skipped."""
    with cached_open(str(path), "rb") as stream:
        text = stream.read().decode("utf-8")
    names = {line.strip() for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#")}
    invalid = sorted(name for name in names if Path(name).name != name or not name.endswith(".npz"))
    if invalid:
        raise ValueError(f"{path}: catalog entries must be .npz file names, got {invalid[:3]}")
    if not names:
        raise ValueError(f"{path}: the catalog lists no clips")
    return sorted(names)


def _npy_shape(archive: zipfile.ZipFile, member: str) -> tuple[int, ...]:
    with archive.open(member) as stream:
        version = np.lib.format.read_magic(stream)
        if version == (1, 0):
            shape, _fortran_order, _dtype = np.lib.format.read_array_header_1_0(stream)
        elif version in ((2, 0), (3, 0)):
            shape, _fortran_order, _dtype = np.lib.format.read_array_header_2_0(stream)
        else:
            raise ValueError(f"unsupported NPY header version {version} for {member!r}")
    return tuple(int(value) for value in shape)


def clip_fps(fps_value: Any, motion_file: str) -> float:
    """A clip's frame rate: its ``fps`` entry, a finite positive scalar."""
    fps_raw = np.asarray(fps_value)
    if fps_raw.size != 1:
        raise ValueError(f"{motion_file}: fps must be a scalar, got shape {fps_raw.shape}")
    fps = float(fps_raw.item())
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError(f"{motion_file}: fps must be finite and positive, got {fps}")
    return fps


def read_clip_header(path: Path | str) -> tuple[int, float]:
    """Frame count and frame rate of a motion NPZ, without loading its arrays."""
    with cached_open(str(path), "rb") as handle, zipfile.ZipFile(handle) as archive:
        frames = _npy_shape(archive, "joint_pos.npy")[0]
        with archive.open("fps.npy") as stream:
            fps = clip_fps(np.load(stream, allow_pickle=False), str(path))
    if frames <= 0:
        raise ValueError(f"{path}: invalid motion header (frames={frames})")
    return frames, fps


CLIP_FRAME_ARRAYS = ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w")
OBJECT_FRAME_ARRAYS = ("object_pos_w", "object_quat_w", "object_lin_vel_w")


def validate_clip(path: Path | str, body_names: Sequence[str], joint_names: Sequence[str]) -> None:
    """Raise unless the motion NPZ at ``path`` has every array the core loader requires
    (``MotionLoader._REQUIRED_KEYS``), with one frame count, and lists ``body_names`` and ``joint_names``. It reads the
    array headers and the name lists only, so a whole corpus is checked without loading it."""
    with cached_open(str(path), "rb") as handle, zipfile.ZipFile(handle) as archive:
        members = set(archive.namelist())
        missing = sorted(f"{name}.npy" for name in MotionLoader._REQUIRED_KEYS if f"{name}.npy" not in members)
        if missing:
            raise ValueError(f"{path}: missing {missing}")
        shapes = {name: _npy_shape(archive, f"{name}.npy") for name in CLIP_FRAME_ARRAYS}
        with archive.open("body_names.npy") as stream:
            clip_bodies = [str(name) for name in np.load(stream, allow_pickle=False).tolist()]
        with archive.open("joint_names.npy") as stream:
            clip_joints = [str(name) for name in np.load(stream, allow_pickle=False).tolist()]
    frames = {shape[0] if shape else 0 for shape in shapes.values()}
    if len(frames) != 1 or 0 in frames:
        raise ValueError(f"{path}: the frame arrays disagree on the frame count: {shapes}")
    if shapes["joint_pos"][1:] != (len(clip_joints) + 7,) or shapes["body_pos_w"][1:2] != (len(clip_bodies),):
        raise ValueError(
            f"{path}: the arrays do not match the clip's {len(clip_joints)} joints / {len(clip_bodies)} bodies"
        )
    absent = [name for name in body_names if name not in clip_bodies]
    absent += [name for name in joint_names if name not in clip_joints]
    if absent:
        raise ValueError(f"{path}: the clip lacks the robot's {absent[:5]}")


def catalog_fingerprint(names: list[str]) -> int:
    """63-bit digest of the ordered clip names; checkpointed sampler counters are tied to it."""
    digest = hashlib.sha256("\0".join(names).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)


@dataclasses.dataclass(frozen=True)
class MotionCorpus:
    """Clip file names, their frame counts (``motion_lengths[i]`` is clip ``names[i]``) and the catalog digest."""

    root: str
    names: tuple[str, ...]
    motion_lengths: torch.Tensor
    fingerprint: int
    sources: tuple[str, ...] = ()
    """Per clip, the path the path loaders resolve (default: ``<root>/<name>``)."""

    @property
    def num_clips(self) -> int:
        return len(self.names)

    def path(self, clip_id: int) -> str:
        """The local path of clip ``clip_id``, resolved through the path loaders (a remote clip is fetched once)."""
        source = self.sources[clip_id] if self.sources else f"{self.root.rstrip('/')}/{self.names[clip_id]}"
        return resolve_path(source)

    def load(
        self,
        clip_ids: Sequence[int],
        body_names: list[str],
        joint_names: list[str],
        *,
        device: str,
        load_workers: int | None = None,
    ) -> TrackerMultiMotionLoader:
        """Load clips ``clip_ids`` in order (``TrackerMultiMotionLoader.from_files``): motion id ``i`` is clip
        ``clip_ids[i]``."""
        from holosoma_tracker.command.loader import TrackerMultiMotionLoader  # the loader imports this module

        paths = [self.path(clip) for clip in clip_ids]
        return TrackerMultiMotionLoader.from_files(
            paths, body_names, joint_names, device=device, load_workers=load_workers
        )

    def recipient_mask(self, pattern: str) -> list[bool]:
        """Per clip: does its name match the upper-body recipient regex."""
        compiled = re.compile(pattern)
        return [compiled.search(clip_key(name)) is not None for name in self.names]

    @classmethod
    def scan(cls, motion_dir: str, catalog: str, *, expected_fps: float, device: str) -> MotionCorpus:
        """Read the corpus metadata; under multi-GPU every rank reads its share and all ranks get the whole table.

        With a catalog the clips are ``<motion_dir>/<name>`` for its names; without one, the ``*.npz`` files the path
        loaders list for ``motion_dir`` (named by their local file names).
        """
        root = motion_dir.rstrip("/")
        names: list[str] = []
        sources: tuple[str, ...] = ()
        local_ids: list[int] = []
        local_lengths: list[int] = []
        with distributed.collective_errors(device, "Motion corpus scan"):
            if catalog:
                names = read_catalog(resolve_path(catalog))
            else:
                if "://" in root:
                    raise ValueError(f"a remote motion_dir ({root}) needs a motion_catalog naming its clips")
                # Hidden files (e.g. ._*.npz resource forks copied from macOS) are not clips.
                listed = sorted((Path(path).name, path) for path in resolve_paths(f"{root}/*.npz"))
                listed = [(name, path) for name, path in listed if not name.startswith(".")]
                names = [name for name, _ in listed]
                sources = tuple(path for _, path in listed)
            if not names:
                raise ValueError(f"no .npz clips in {root}")
            corpus = cls(root=root, names=tuple(names), motion_lengths=torch.zeros(0), fingerprint=0, sources=sources)
            for clip_id in range(distributed.rank(), len(names), distributed.world_size()):
                frames, fps = read_clip_header(corpus.path(clip_id))
                if not np.isclose(fps, expected_fps):
                    raise ValueError(f"{names[clip_id]}: {fps:g} fps, the tracker runs at {expected_fps:g} Hz")
                local_ids.append(clip_id)
                local_lengths.append(frames)
        fingerprint = catalog_fingerprint(names)
        distributed.require_identical([len(names), fingerprint], device, "The motion corpus catalog")

        lengths = torch.zeros(len(names), dtype=torch.long, device=device)
        lengths[torch.tensor(local_ids, dtype=torch.long, device=device)] = torch.tensor(
            local_lengths, dtype=torch.long, device=device
        )
        if distributed.is_distributed():
            dist.all_reduce(lengths, op=dist.ReduceOp.SUM)
        if bool(torch.any(lengths <= 0)):
            raise RuntimeError("The motion corpus scan left clips without a frame count")
        return cls(root=root, names=tuple(names), motion_lengths=lengths, fingerprint=fingerprint, sources=sources)


__all__ = [
    "CLIP_FRAME_ARRAYS",
    "CLIP_NAMESPACE",
    "OBJECT_FRAME_ARRAYS",
    "MotionCorpus",
    "catalog_fingerprint",
    "clip_fps",
    "clip_key",
    "read_catalog",
    "read_clip_header",
    "validate_clip",
]
