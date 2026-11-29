"""The motion corpus a tracker samples its clips from: clip file names and frame counts.

Every rank sees the whole corpus directory. Ranks read the frame counts of a strided share of the clips from the NPZ
headers and combine them, so building the corpus metadata costs one pass over the catalog regardless of world size.
"""

from __future__ import annotations

import dataclasses
import hashlib
import re
import zipfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from holosoma_tracker import distributed

CLIP_NAMESPACE = "--"


def clip_key(file_name: str) -> str:
    """A clip's name without its ``<source>--`` namespace and ``.npz`` suffix."""
    stem = Path(file_name).stem
    _source, separator, clip = stem.partition(CLIP_NAMESPACE)
    return clip if separator else stem


def read_catalog(path: Path) -> list[str]:
    """Sorted clip file names of a catalog file: one ``<clip>.npz`` per line, ``#`` comments and blank lines skipped."""
    names = {
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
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


def read_clip_header(path: Path) -> tuple[int, float]:
    """Frame count and frame rate of a motion NPZ, without loading its arrays."""
    with zipfile.ZipFile(path) as archive:
        frames = _npy_shape(archive, "joint_pos.npy")[0]
        with archive.open("fps.npy") as stream:
            fps = float(np.asarray(np.load(stream, allow_pickle=False)).item())
    if frames <= 0 or not np.isfinite(fps) or fps <= 0.0:
        raise ValueError(f"{path}: invalid motion header (frames={frames}, fps={fps})")
    return frames, fps


CLIP_FRAME_ARRAYS = ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w")


def validate_clip(path: Path, body_names: Sequence[str], joint_names: Sequence[str]) -> None:
    """Raise unless the motion NPZ at ``path`` has every array a clip load reads, with one frame count, and lists
    ``body_names`` and ``joint_names``; reads the array headers and the name lists only."""
    with zipfile.ZipFile(path) as archive:
        members = set(archive.namelist())
        missing = sorted(f"{name}.npy" for name in (*CLIP_FRAME_ARRAYS, "fps", "body_names", "joint_names"))
        missing = [member for member in missing if member not in members]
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

    root: Path
    names: tuple[str, ...]
    motion_lengths: torch.Tensor
    fingerprint: int

    @property
    def num_clips(self) -> int:
        return len(self.names)

    def path(self, clip_id: int) -> str:
        return str(self.root / self.names[clip_id])

    def recipient_mask(self, pattern: str) -> list[bool]:
        """Per clip: does its name match the upper-body recipient regex."""
        compiled = re.compile(pattern)
        return [compiled.search(clip_key(name)) is not None for name in self.names]

    @classmethod
    def scan(cls, motion_dir: str, catalog: str, *, expected_fps: float, device: str) -> MotionCorpus:
        """Read the corpus metadata; under multi-GPU every rank reads its share and all ranks get the whole table."""
        root = Path(motion_dir).expanduser()
        error: Exception | None = None
        names: list[str] = []
        local_ids: list[int] = []
        local_lengths: list[int] = []
        try:
            # Hidden files (e.g. ._*.npz resource forks copied from macOS) are not clips.
            listed = sorted(p.name for p in root.glob("*.npz") if not p.name.startswith("."))
            names = read_catalog(Path(catalog).expanduser()) if catalog else listed
            if not names:
                raise ValueError(f"no .npz clips in {root}")
            for clip_id in range(distributed.rank(), len(names), distributed.world_size()):
                frames, fps = read_clip_header(root / names[clip_id])
                if not np.isclose(fps, expected_fps):
                    raise ValueError(f"{names[clip_id]}: {fps:g} fps, the tracker runs at {expected_fps:g} Hz")
                local_ids.append(clip_id)
                local_lengths.append(frames)
        except Exception as caught:
            error = caught
        distributed.raise_collective_error(error, device, "Motion corpus scan")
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
        return cls(root=root, names=tuple(names), motion_lengths=lengths, fingerprint=fingerprint)


__all__ = [
    "CLIP_FRAME_ARRAYS",
    "CLIP_NAMESPACE",
    "MotionCorpus",
    "catalog_fingerprint",
    "clip_key",
    "read_catalog",
    "read_clip_header",
    "validate_clip",
]
