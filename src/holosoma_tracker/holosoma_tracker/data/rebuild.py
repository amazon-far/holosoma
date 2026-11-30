"""Regenerate training clips from each source's public release, for users who hold their own licensed copy.

- ``groot-wbc-release`` (Bones-seed): the robot PKLs that SONIC's release makes from the Bones-SEED G1 CSVs with its
  convert and filter steps, put through that release's forward kinematics and its interpolation to 50 Hz. This
  needs a checkout of GR00T-WholeBodyControl at the revision in ``sources.json`` (``--groot-wbc``), the
  requirements of its ``gear_sonic`` package, and PyTorch.
- ``holosoma-retargeting`` (HiPHI): the clips that ``holosoma-retarget-cascaded`` (the cascaded retargeting pipeline)
  writes from a licensed copy of HiPHI at the revision in ``sources.json`` (one training-format NPZ per admitted
  clip). This step checks and hashes them; the retargeting itself runs in ``holosoma_retargeting``. Clips of the
  source's ``fallback_clips`` list (the training clips of a SoMA-based fallback solver) that the input lacks are
  counted apart from missing inputs.
- ``robot-qpos`` (AMASS, 100STYLE, OMOMO): G1 trajectories with a ``qpos`` array each (root position, root
  quaternion wxyz, 29 joints in the G1 joint order) and their frame rate, as an ``fps`` array in each NPZ (for
  example ``holosoma_retargeting``'s robot-only outputs) or in a ``manifest.json`` beside a ``motions/`` directory of
  NPZs. The root quaternion is normalized and made sign-continuous; other frame rates are resampled to 50 Hz (linear
  for the root position and joints, slerp for the root rotation); bodies are MuJoCo forward kinematics on Holosoma's
  G1 model; velocities are second-order finite differences (``numpy.gradient``), angular ones from the rotation
  between neighbouring frames. Everything is computed in float64 and stored as float32. The corpus' clips of these
  sources come from public G1 retargets.

Outputs are compared with a release catalog by content hash (``training_content_sha256``: names, dtypes, shapes and
bytes of the arrays) and by the sha256 of the compact clip, since an NPZ container embeds its write time.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib
import json
import sys
import types
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Any

import joblib
import numpy as np

from holosoma_tracker.data import kinematics, motion, release
from holosoma_tracker.data.corpus import (
    NAMESPACE,
    SOURCES_PATH,
    ClipRecord,
    Source,
    clip_id_from_entry,
    load_sources,
    read_clip_list,
    split_clip_id,
)

GROOT_RELEASE_FIELDS = frozenset({"root_trans_offset", "pose_aa", "fps"})
REBUILD_LOG = "rebuild.jsonl"
REBUILD_SUMMARY = "rebuild.json"


@dataclasses.dataclass(frozen=True)
class RebuildInput:
    clip_id: str
    path: Path
    relative: str


@dataclasses.dataclass(frozen=True)
class RebuildJob:
    source: Source
    item: RebuildInput
    output_path: Path
    fmt: str
    source_fps: float
    groot_wbc: Path | None
    model_path: Path | None


# --- retargeted G1 trajectories -------------------------------------------------------------------------------------


def qpos_dataset_fps(root: Path) -> float | None:
    """The frame rate of a G1 retarget dataset directory (``manifest.json`` + ``motions/**.npz``), or None."""
    manifest = root / "manifest.json"
    if not manifest.is_file() or not (root / "motions").is_dir():
        return None
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    if int(payload.get("format_version", 0)) != 2:
        raise RuntimeError(f"{manifest}: unexpected format_version {payload.get('format_version')!r}")
    if tuple(payload["qpos_names"])[7 : motion.QPOS_DIMS] != motion.JOINT_NAMES:
        raise RuntimeError(f"{manifest}: joint order differs from the G1 joint list")
    return 1.0 / float(payload["timestep"])


def qpos_inputs(source: Source, root: Path) -> list[RebuildInput]:
    """The ``**/*.npz`` trajectories under ``root`` (or under ``root/motions`` of a dataset directory), named by their
    relative path (``__``-joined) or file name."""
    if qpos_dataset_fps(root) is not None:
        root = root / "motions"
    items: dict[str, RebuildInput] = {}
    for path in sorted(root.rglob("*.npz")):
        relative = path.relative_to(root).as_posix()
        name = "__".join(path.relative_to(root).parts) if source.rebuild.names == "relpath" else path.name
        clip_id = f"{source.label}{NAMESPACE}{name.removesuffix('.npz')}"
        if clip_id in items:
            raise RuntimeError(f"{root}: {relative} and {items[clip_id].relative} map to the same clip {clip_id!r}")
        items[clip_id] = RebuildInput(clip_id, path, relative)
    if not items:
        raise RuntimeError(
            f"{root}: no retargeted .npz trajectories; run holosoma_retargeting's robot-only retargeting"
        )
    return list(items.values())


def _unit(quaternions: motion.Array) -> motion.Array:
    values = np.asarray(quaternions, dtype=np.float64).copy()
    norms = np.linalg.norm(values, axis=-1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise RuntimeError("zero-norm quaternion")
    values /= norms
    return values


def _sign_continuous(quaternions: motion.Array) -> motion.Array:
    values = np.asarray(quaternions, dtype=np.float64).copy()
    for frame in range(1, values.shape[0]):
        if float(np.dot(values[frame - 1], values[frame])) < 0.0:
            values[frame] *= -1.0
    return values


def _resample(qpos: motion.Array, source_fps: float) -> motion.Array:
    frames = max(2, round(qpos.shape[0] * motion.FPS / source_fps))
    positions = np.linspace(0.0, qpos.shape[0] - 1, frames, dtype=np.float64)
    lower = np.floor(positions).astype(np.int64)
    upper = np.minimum(lower + 1, qpos.shape[0] - 1)
    alpha = (positions - lower)[:, None]

    def linear(values: motion.Array) -> motion.Array:
        return np.asarray((1.0 - alpha) * values[lower] + alpha * values[upper])

    q0 = qpos[lower, 3:7]
    q1 = qpos[upper, 3:7].copy()
    dot = np.sum(q0 * q1, axis=-1, keepdims=True)
    q1 = np.where(dot < 0.0, -q1, q1)
    dot = np.clip(np.abs(dot), 0.0, 1.0)
    theta = np.arccos(dot)
    sin_theta = np.sin(theta)
    denominator = np.where(sin_theta > 1e-8, sin_theta, 1.0)
    rotation = np.sin((1.0 - alpha) * theta) / denominator * q0
    rotation += np.sin(alpha * theta) / denominator * q1
    rotation = np.where(dot > 0.9995, (1.0 - alpha) * q0 + alpha * q1, rotation)
    rotation /= np.linalg.norm(rotation, axis=-1, keepdims=True)
    output = np.empty((frames, qpos.shape[1]), dtype=np.float64)
    output[:, :3] = linear(qpos[:, :3])
    output[:, 3:7] = rotation
    output[:, 7:] = linear(qpos[:, 7:])
    return output


def _gradient(values: motion.Array, dt: float) -> motion.Array:
    return np.asarray(np.gradient(values, dt, axis=0, edge_order=2 if values.shape[0] > 2 else 1))


def _rotation_vector(start: motion.Array, end: motion.Array) -> motion.Array:
    conjugate = np.asarray(start, dtype=np.float64).copy()
    conjugate[..., 1:] *= -1.0
    delta = _unit(kinematics.quaternion_multiply(np.asarray(end, dtype=np.float64), conjugate))
    delta = np.where(delta[..., :1] < 0.0, -delta, delta)
    vector = delta[..., 1:]
    norm = np.linalg.norm(vector, axis=-1, keepdims=True)
    angle = 2.0 * np.arctan2(norm, np.clip(delta[..., :1], 0.0, 1.0))
    return np.asarray(vector * np.where(norm > 1e-10, angle / np.maximum(norm, 1e-10), 2.0))


def _central_angular_velocity(quaternions: motion.Array, dt: float) -> motion.Array:
    values = _unit(quaternions)
    result = np.zeros((*values.shape[:-1], 3))
    if values.shape[0] == 1:
        return result
    result[0] = _rotation_vector(values[0], values[1]) / dt
    result[-1] = _rotation_vector(values[-2], values[-1]) / dt
    if values.shape[0] > 2:
        result[1:-1] = _rotation_vector(values[:-2], values[2:]) / (2.0 * dt)
    return result


def qpos_training_arrays(
    qpos_source: motion.Array, *, source_fps: float, qpos_slice: int, model: kinematics.G1Kinematics, name: str
) -> dict[str, motion.Array]:
    """The training clip made from one G1 ``qpos`` trajectory."""
    qpos = np.asarray(qpos_source, dtype=np.float64)
    if qpos_slice:
        qpos = qpos[:, :qpos_slice]
    if qpos.ndim != 2 or qpos.shape[0] < 2 or qpos.shape[1] != motion.QPOS_DIMS or not np.isfinite(qpos).all():
        raise RuntimeError(
            f"{name}: qpos must be finite with shape (frames >= 2, {motion.QPOS_DIMS}), got {qpos.shape}"
        )
    qpos = qpos.copy()
    qpos[:, 3:7] = _sign_continuous(_unit(qpos[:, 3:7]))
    if not np.isclose(source_fps, motion.FPS):
        qpos = _resample(qpos, source_fps)
    body_pos, body_quat = model.forward(qpos)
    dt = 1.0 / motion.FPS
    joint_vel = np.concatenate(
        (_gradient(qpos[:, :3], dt), _central_angular_velocity(qpos[:, 3:7], dt), _gradient(qpos[:, 7:], dt)), axis=1
    )
    return {
        "fps": np.asarray(motion.FPS, dtype=np.float32),
        "joint_pos": qpos.astype(np.float32),
        "joint_vel": joint_vel.astype(np.float32),
        "body_pos_w": body_pos.astype(np.float32),
        "body_quat_w": body_quat.astype(np.float32),
        "body_lin_vel_w": _gradient(body_pos, dt).astype(np.float32),
        "body_ang_vel_w": _central_angular_velocity(body_quat, dt).astype(np.float32),
        "joint_names": np.asarray(motion.JOINT_NAMES),
        "body_names": np.asarray(motion.BODY_NAMES),
    }


def _qpos_clip(job: RebuildJob) -> dict[str, motion.Array]:
    with np.load(job.item.path, allow_pickle=False) as archive:
        if "qpos" not in archive.files or ("fps" not in archive.files and not job.source_fps):
            raise RuntimeError(f"{job.item.relative}: expected qpos and fps arrays, got {archive.files}")
        qpos = np.asarray(archive["qpos"])
        source_fps = float(np.asarray(archive["fps"])) if "fps" in archive.files else job.source_fps
    return qpos_training_arrays(
        qpos,
        source_fps=source_fps,
        qpos_slice=job.source.rebuild.qpos_slice,
        model=release.cached_kinematics(job.model_path),
        name=job.item.clip_id,
    )


# --- GR00T-WholeBodyControl release -------------------------------------------------------------------------------


def groot_release_inputs(source: Source, root: Path) -> list[RebuildInput]:
    items: dict[str, RebuildInput] = {}
    for path in sorted(root.rglob("*.pkl")):
        name = path.name.replace(" ", "_").removesuffix(".pkl")
        clip_id = f"{source.label}{NAMESPACE}{name}"
        relative = path.relative_to(root).as_posix()
        if clip_id in items:
            raise RuntimeError(f"{root}: {relative} and {items[clip_id].relative} map to the same clip {clip_id!r}")
        items[clip_id] = RebuildInput(clip_id, path, relative)
    if not items:
        raise RuntimeError(f"{root}: no .pkl files")
    return list(items.values())


def check_checkout(source: Source, checkout: Path) -> None:
    """Every pinned file of the release checkout must match its sha256."""
    for relative, expected in source.rebuild.files.items():
        path = checkout.joinpath(*PurePosixPath(relative).parts)
        if not path.is_file() or motion.sha256_file(path) != expected:
            raise RuntimeError(
                f"{path} is missing or differs from {source.rebuild.repository} at {source.rebuild.revision}"
            )


class GrootReleaseForwardKinematics:
    """The SONIC release's ``Humanoid_Batch.fk_batch``, loaded from a checkout without its mesh-only setup."""

    def __init__(self, source: Source, checkout: Path) -> None:
        import torch

        check_checkout(source, checkout)
        self._torch = torch
        mjcf = checkout.joinpath(*PurePosixPath(source.rebuild.mjcf).parts).resolve()
        if str(checkout) not in sys.path:
            sys.path.insert(0, str(checkout))
        # Humanoid_Batch imports Open3D only to load meshes for height correction, which the release does not use.
        sys.modules.setdefault("open3d", types.ModuleType("open3d"))
        humanoid_batch: Any = importlib.import_module("gear_sonic.utils.motion_lib.torch_humanoid_batch").Humanoid_Batch

        def skip_mesh_load(*_args: Any, **_kwargs: Any) -> None:
            return None

        humanoid_batch.load_mesh = skip_mesh_load
        config = types.SimpleNamespace(
            asset=types.SimpleNamespace(assetRoot=str(mjcf.parent), assetFileName=mjcf.name), extend_config=[]
        )
        self._humanoid = humanoid_batch(config, device=torch.device("cpu"))
        if tuple(self._humanoid.body_names) != motion.BODY_NAMES:
            raise RuntimeError(f"{mjcf}: body order differs from the corpus body list")

    def training_arrays(self, path: Path, *, name: str) -> dict[str, motion.Array]:
        torch = self._torch
        value = joblib.load(path)
        if not isinstance(value, dict):
            raise RuntimeError(f"{name}: expected a dictionary in {path.name}")
        candidates = (
            [value] if value.keys() >= GROOT_RELEASE_FIELDS else [v for v in value.values() if isinstance(v, dict)]
        )
        candidates = [candidate for candidate in candidates if candidate.keys() >= GROOT_RELEASE_FIELDS]
        if len(candidates) != 1:
            raise RuntimeError(f"{name}: expected one motion with {sorted(GROOT_RELEASE_FIELDS)} in {path.name}")
        source = candidates[0]
        pose_aa = np.asarray(source["pose_aa"])
        translation = np.asarray(source["root_trans_offset"])
        if (
            pose_aa.ndim != 3
            or pose_aa.shape[1:] != (len(motion.BODY_NAMES), 3)
            or translation.shape != (pose_aa.shape[0], 3)
        ):
            raise RuntimeError(f"{name}: unexpected pose_aa {pose_aa.shape} / root_trans_offset {translation.shape}")
        pose = torch.as_tensor(pose_aa, dtype=torch.float32).unsqueeze(0)
        root = torch.as_tensor(translation, dtype=torch.float32).unsqueeze(0)
        with torch.inference_mode():
            result = self._humanoid.fk_batch(
                pose,
                root,
                return_full=True,
                fps=float(source["fps"]),
                target_fps=motion.FPS,
                interpolate_data=True,
                use_parallel_fk=False,
            )

        def numpy32(tensor: Any) -> motion.Array:
            return np.asarray(tensor.detach().cpu().numpy().astype(np.float32, copy=False))

        body_pos = numpy32(result.global_translation[0])
        body_quat = numpy32(result.global_rotation[0])[:, :, [3, 0, 1, 2]]
        body_lin_vel = numpy32(result.global_velocity[0])
        body_ang_vel = numpy32(result.global_angular_velocity[0])
        joint_pos = numpy32(result.dof_pos[0])
        joint_vel = numpy32(result.dof_vels[0])
        return {
            "fps": np.asarray(motion.FPS, dtype=np.int64),
            "joint_pos": np.concatenate((body_pos[:, 0], body_quat[:, 0], joint_pos), axis=1),
            "joint_vel": np.concatenate((body_lin_vel[:, 0], body_ang_vel[:, 0], joint_vel), axis=1),
            "body_pos_w": body_pos,
            "body_quat_w": body_quat,
            "body_lin_vel_w": body_lin_vel,
            "body_ang_vel_w": body_ang_vel,
            "joint_names": np.asarray(motion.JOINT_NAMES, dtype=np.str_),
            "body_names": np.asarray(motion.BODY_NAMES, dtype=np.str_),
        }


_GROOT_RELEASE: dict[str, GrootReleaseForwardKinematics] = {}


def _groot_release_clip(job: RebuildJob) -> dict[str, motion.Array]:
    if job.groot_wbc is None:
        raise RuntimeError(f"{job.source.label}: --groot-wbc is required")
    key = str(job.groot_wbc)
    if key not in _GROOT_RELEASE:
        import torch

        torch.set_num_threads(1)
        _GROOT_RELEASE[key] = GrootReleaseForwardKinematics(job.source, job.groot_wbc)
    return _GROOT_RELEASE[key].training_arrays(job.item.path, name=job.item.clip_id)


# --- Holosoma retargeting ---------------------------------------------------------------------------------------------


def retargeted_inputs(source: Source, root: Path) -> list[RebuildInput]:
    """The admitted clips of a ``holosoma_retargeting`` output directory: ``<clip>.npz`` directly under ``root``."""
    items = [
        RebuildInput(f"{source.label}{NAMESPACE}{path.stem}", path, path.name) for path in sorted(root.glob("*.npz"))
    ]
    if not items:
        raise RuntimeError(f"{root}: no retargeted .npz clips; run the holosoma_retargeting pipeline first")
    return items


def _retargeted_clip(job: RebuildJob) -> dict[str, motion.Array]:
    with np.load(job.item.path, allow_pickle=False) as archive:
        if tuple(archive.files) != motion.DENSE_KEYS:
            raise RuntimeError(f"{job.item.relative}: keys {tuple(archive.files)}, expected {motion.DENSE_KEYS}")
        return {name: np.asarray(archive[name]) for name in archive.files}


# --- driver ----------------------------------------------------------------------------------------------------------


def listed_clips(path: Path) -> set[str]:
    """Clip ids in the first tab-separated column of a table (``.npz`` optional, ``#`` comments allowed)."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return {clip_id_from_entry(line.split("\t", 1)[0]) for line in lines if line.strip() and not line.startswith("#")}


def _rebuild_one(job: RebuildJob) -> dict[str, Any]:
    if job.source.rebuild.method == "robot-qpos":
        arrays = _qpos_clip(job)
    elif job.source.rebuild.method == "holosoma-retargeting":
        arrays = _retargeted_clip(job)
    else:
        arrays = _groot_release_clip(job)
    frames = motion.validate_dense(arrays, name=job.item.clip_id)
    compact, position_error, rotation_error = release.release_bytes(
        arrays, release.BuildSettings("compact", job.model_path), name=job.item.clip_id
    )
    data = compact if job.fmt == "compact" else motion.npz_bytes(arrays)
    motion.write_atomic(job.output_path, data)
    return {
        "clip_id": job.item.clip_id,
        "input": job.item.relative,
        "input_sha256": motion.sha256_file(job.item.path),
        "frames": frames,
        "path": f"{job.source.label}/{job.output_path.name}",
        "training_content_sha256": release.training_content_sha256(arrays),
        "compact_sha256": hashlib.sha256(compact).hexdigest(),
        "joint_pos_signature": motion.joint_pos_signature(arrays["joint_pos"]),
        "max_position_error_m": position_error,
        "max_rotation_error_rad": rotation_error,
    }


def compare(row: dict[str, Any], record: ClipRecord, release_format: str) -> str:
    """``match`` (hashes equal), ``within tolerance`` (signature only), ``differs: ...`` or ``not compared``."""
    if row["frames"] != record.frames:
        return "differs: frames"
    exact = []
    if record.training_content_sha256 is not None:
        exact.append(row["training_content_sha256"] == record.training_content_sha256)
    if release_format == "compact":
        exact.append(row["compact_sha256"] == record.sha256)
    if exact and all(exact):
        return "match"
    if record.joint_pos_signature is not None:
        gap = max(abs(a - b) for a, b in zip(row["joint_pos_signature"], record.joint_pos_signature, strict=False))
        return "within tolerance" if gap <= motion.SIGNATURE_TOLERANCE else "differs: joint_pos_signature"
    return "differs: hashes" if exact else "not compared"


def rebuild(
    *,
    source: str,
    input_dir: Path,
    output: Path,
    fmt: str = "dense",
    release_dir: Path | None = None,
    only: list[str] | None = None,
    groot_wbc: Path | None = None,
    workers: int = 1,
    model_path: Path | None = None,
) -> dict[str, Any]:
    """Regenerate one source's clips under ``<output>/<source>/`` and compare them with a release's catalog."""
    sources = load_sources()
    if source not in sources:
        raise RuntimeError(f"Unknown source {source!r}; expected one of {sorted(sources)}")
    spec = sources[source]
    if spec.rebuild.method == "unavailable":
        raise RuntimeError(f"{source}: no automated rebuild; DATASET_CARD.md describes how these clips were made")
    if fmt not in motion.FORMATS:
        raise RuntimeError(f"Unknown format {fmt!r}; expected one of {motion.FORMATS}")
    if spec.rebuild.method == "robot-qpos":
        items = qpos_inputs(spec, input_dir)
        dataset_fps = qpos_dataset_fps(input_dir)
        if dataset_fps is not None and not np.isclose(dataset_fps, spec.source_fps):
            raise RuntimeError(f"{input_dir}: {dataset_fps:g} Hz, but {source} is a {spec.source_fps} Hz source")
    elif spec.rebuild.method == "holosoma-retargeting":
        items = retargeted_inputs(spec, input_dir)
    else:
        if groot_wbc is None:
            raise RuntimeError(f"{source}: pass --groot-wbc, a checkout of {spec.rebuild.repository}")
        check_checkout(spec, groot_wbc)
        items = groot_release_inputs(spec, input_dir)
    source_fps = float(spec.source_fps)

    records: dict[str, ClipRecord] = {}
    release_format = ""
    if release_dir is not None:
        summary, catalog = release.read_release(release_dir)
        release_format = str(summary["format"])
        records = {record.clip_id: record for record in catalog if record.source == source}
    selected = set(only) if only is not None else (set(records) if records else None)
    found = {item.clip_id for item in items}
    if selected is not None:
        items = [item for item in items if item.clip_id in selected]
    jobs = [
        RebuildJob(
            spec,
            item,
            output / source / f"{split_clip_id(item.clip_id)[1]}.npz",
            fmt,
            source_fps,
            groot_wbc,
            model_path,
        )
        for item in items
    ]
    rows = sorted(release.map_jobs(_rebuild_one, jobs, workers), key=lambda row: str(row["clip_id"]))
    listed: set[str] = set()
    if spec.rebuild.known_differences:
        listed = listed_clips(SOURCES_PATH.parent / spec.rebuild.known_differences)
    outcome: Counter[str] = Counter()
    mismatched: list[str] = []
    for row in rows:
        record = records.get(row["clip_id"])
        row["catalog"] = "not compared" if record is None else compare(row, record, release_format)
        if str(row["catalog"]).startswith("differs") and row["clip_id"] in listed:
            row["catalog"] = "listed difference"
        if str(row["catalog"]).startswith("differs"):
            mismatched.append(str(row["clip_id"]))
        outcome[str(row["catalog"]).split(":")[0]] += 1
    output.mkdir(parents=True, exist_ok=True)
    (output / REBUILD_LOG).write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), "utf-8")
    absent = set(records) - found
    unavailable = set()
    if spec.rebuild.fallback_clips:
        unavailable = absent & set(read_clip_list(SOURCES_PATH.parent / spec.rebuild.fallback_clips))
    rejected: set[str] = set()
    if spec.rebuild.known_rejections:
        rejected = (absent - unavailable) & listed_clips(SOURCES_PATH.parent / spec.rebuild.known_rejections)
    missing = sorted(absent - unavailable - rejected)
    result = {
        "source": source,
        "method": spec.rebuild.method,
        "upstream": {"repository": spec.rebuild.repository, "revision": spec.rebuild.revision},
        "format": fmt,
        "inputs_found": len(found),
        "rebuilt": len(rows),
        "frames": sum(int(row["frames"]) for row in rows),
        "catalog": dict(sorted(outcome.items())),
        "missing_inputs": missing[:20],
        "missing_input_count": len(missing),
        "fallback_not_rebuilt_count": len(unavailable),
        "rejected_not_rebuilt_count": len(rejected),
        "mismatched": mismatched[:20],
    }
    (output / REBUILD_SUMMARY).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if mismatched:
        raise RuntimeError(f"{len(mismatched)} rebuilt clips differ from the catalog; see {output / REBUILD_LOG}")
    return result
