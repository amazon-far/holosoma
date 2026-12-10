"""Build, verify and expand a release directory of the training corpus.

Layout of a release::

    release.json         format, totals per source, and the hashes the release was built and checked against
    catalog.jsonl        one row per clip: id, source, frames, fps, sha256 of the released file and of the
                         training file it was made from, license id, the training file's content hash and
                         joint_pos signature (what ``rebuild`` checks against)
    sources.json         upstream, retargeting, rebuild recipe, license and attribution per source
    DATASET_CARD.md
    <source>/<clip>.npz  compact or dense clips (absent from a ``--hashes-only`` release)

A compact build checks every clip against MuJoCo forward kinematics before writing it, so a release only contains
clips that ``expand`` reproduces within the build tolerances; the catalog records each clip's largest error.
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import hashlib
import io
import json
import shutil
from collections import Counter
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, TypeVar

import numpy as np

from holosoma_tracker.data import kinematics, motion
from holosoma_tracker.data.corpus import (
    CATALOG_NAME,
    PACKAGE_DIR,
    RELEASE_NAME,
    RELEASE_SCHEMA,
    SOURCES_PATH,
    SOURCES_SCHEMA,
    Artifact,
    ClipRecord,
    clip_file_name,
    load_sources,
    read_catalog,
    read_clip_list,
    split_clip_id,
    write_catalog,
)

CARD_NAME = "DATASET_CARD.md"
PARTIAL_NAME = "catalog.partial.jsonl"
DEFAULT_MAX_POSITION_ERROR_M = 1e-4
DEFAULT_MAX_ROTATION_ERROR_RAD = 1e-4

_Task = TypeVar("_Task")
_Result = TypeVar("_Result")


@dataclasses.dataclass(frozen=True)
class BuildSettings:
    fmt: str
    model_path: Path | None
    max_position_error_m: float = DEFAULT_MAX_POSITION_ERROR_M
    max_rotation_error_rad: float = DEFAULT_MAX_ROTATION_ERROR_RAD
    hashes_only: bool = False


@dataclasses.dataclass(frozen=True)
class BuildTask:
    clip_id: str
    source_path: Path
    output_path: Path
    relative_path: str
    training: Artifact
    license: str


_KINEMATICS: dict[str, kinematics.G1Kinematics] = {}


def cached_kinematics(model_path: Path | None) -> kinematics.G1Kinematics:
    key = str(model_path)
    if key not in _KINEMATICS:
        _KINEMATICS[key] = kinematics.G1Kinematics(model_path)
    return _KINEMATICS[key]


def map_jobs(function: Callable[[_Task], _Result], tasks: list[_Task], workers: int) -> Iterator[_Result]:
    if workers <= 1:
        yield from map(function, tasks)
        return
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        yield from pool.map(function, tasks, chunksize=8)


def rotation_error(left: motion.Array, right: motion.Array) -> motion.Array:
    """Angle between two rotations given as wxyz quaternions of either sign."""
    dots = np.abs(np.sum(left * right, axis=-1))
    dots /= np.linalg.norm(left, axis=-1) * np.linalg.norm(right, axis=-1)
    return np.asarray(2.0 * np.arccos(np.clip(dots, 0.0, 1.0)))


def compact_from_training(
    arrays: dict[str, motion.Array], model: kinematics.G1Kinematics
) -> tuple[dict[str, motion.Array], float, float]:
    """Compact arrays of a training clip, with the largest position (m) and rotation (rad) error of re-expansion."""
    positions, quaternions = model.forward(arrays["joint_pos"])
    stored_positions = arrays["body_pos_w"].astype(np.float64)
    stored_quaternions = arrays["body_quat_w"].astype(np.float64)
    position_error = float(np.max(np.linalg.norm(positions - stored_positions, axis=-1)))
    flips = np.sum(quaternions * stored_quaternions, axis=-1) < 0.0
    expanded = kinematics.body_quaternions(quaternions, flips).astype(np.float32).astype(np.float64)
    rotation = float(np.max(rotation_error(expanded, stored_quaternions)))
    return motion.compact_arrays(arrays["joint_pos"], flips), position_error, rotation


def release_bytes(
    arrays: dict[str, motion.Array], settings: BuildSettings, *, name: str, original: bytes | None = None
) -> tuple[bytes, float | None, float | None]:
    """Bytes of the released clip for one training clip, with the re-expansion errors of a compact clip.

    A dense clip is the training file itself (``original``) unless it carries keys beyond the schema.
    """
    if settings.fmt == "compact":
        compact, position_error, rotation = compact_from_training(arrays, cached_kinematics(settings.model_path))
        if position_error > settings.max_position_error_m or rotation > settings.max_rotation_error_rad:
            raise RuntimeError(
                f"{name}: forward kinematics differs from the stored bodies by {position_error:.3g} m and "
                f"{rotation:.3g} rad (limits {settings.max_position_error_m:g} m, "
                f"{settings.max_rotation_error_rad:g} rad)"
            )
        return motion.npz_bytes(compact), position_error, rotation
    if original is not None and set(arrays) == set(motion.DENSE_KEYS):
        return original, None, None
    return motion.npz_bytes({key: arrays[key] for key in motion.DENSE_KEYS}), None, None


def training_content_sha256(arrays: dict[str, motion.Array]) -> str:
    """Content hash of a training clip over the schema's keys."""
    return motion.content_sha256({key: arrays[key] for key in motion.DENSE_KEYS})


def _build_one(job: tuple[BuildTask, BuildSettings]) -> ClipRecord:
    task, settings = job
    blob = task.source_path.read_bytes()
    digest = hashlib.sha256(blob).hexdigest()
    if len(blob) != task.training.size or digest != task.training.sha256:
        raise RuntimeError(f"{task.clip_id}: {task.source_path} does not match the training checksum manifest")
    with np.load(io.BytesIO(blob), allow_pickle=False) as archive:
        arrays = {name: np.asarray(archive[name]) for name in archive.files}
    frames = motion.validate_dense(arrays, name=task.clip_id, extra_keys=True)
    data, position_error, rotation = release_bytes(arrays, settings, name=task.clip_id, original=blob)
    if not settings.hashes_only:
        motion.write_atomic(task.output_path, data)
    return ClipRecord(
        clip_id=task.clip_id,
        source=split_clip_id(task.clip_id)[0],
        path=task.relative_path,
        frames=frames,
        fps=motion.FPS,
        sha256=hashlib.sha256(data).hexdigest(),
        bytes=len(data),
        training_sha256=task.training.sha256,
        training_bytes=task.training.size,
        license=task.license,
        max_position_error_m=position_error,
        max_rotation_error_rad=rotation,
        training_content_sha256=training_content_sha256(arrays),
        joint_pos_signature=motion.joint_pos_signature(arrays["joint_pos"]),
    )


def _finished(output: Path, *, hashes_only: bool) -> dict[str, ClipRecord]:
    """Rows of an earlier or interrupted build in ``output`` whose files are intact (or that have none)."""
    records: dict[str, ClipRecord] = {}
    for listing in (output / CATALOG_NAME, output / PARTIAL_NAME):
        if not listing.is_file():
            continue
        for number, line in enumerate(listing.read_text(encoding="utf-8").splitlines(), start=1):
            try:
                record = ClipRecord.from_json(line, where=f"{listing}:{number}")
            except RuntimeError:
                continue  # a row cut short by an interrupted build
            path = output / record.path
            if hashes_only or (
                path.is_file() and path.stat().st_size == record.bytes and motion.sha256_file(path) == record.sha256
            ):
                records[record.clip_id] = record
    return records


def source_totals(records: list[ClipRecord]) -> dict[str, dict[str, Any]]:
    totals: dict[str, dict[str, Any]] = {}
    for record in records:
        entry = totals.setdefault(record.source, {"clips": 0, "frames": 0, "bytes": 0, "license": record.license})
        entry["clips"] += 1
        entry["frames"] += record.frames
        entry["bytes"] += record.bytes
    for entry in totals.values():
        entry["hours"] = round(entry["frames"] / motion.FPS / 3600.0, 4)
    return dict(sorted(totals.items()))


def model_label(model_path: Path | None) -> str:
    return f"holosoma/{kinematics.MODEL_RELATIVE_PATH}" if model_path is None else model_path.name


def build(
    *,
    catalog: Path,
    artifacts: dict[str, Artifact],
    source_dirs: dict[str, Path],
    output: Path,
    fmt: str,
    only: list[str] | None = None,
    resume: bool = False,
    hashes_only: bool = False,
    workers: int = 1,
    model_path: Path | None = None,
    max_position_error_m: float = DEFAULT_MAX_POSITION_ERROR_M,
    max_rotation_error_rad: float = DEFAULT_MAX_ROTATION_ERROR_RAD,
) -> dict[str, Any]:
    """Write a release directory from a training catalog, its checksum manifest and local copies of the clips.

    ``hashes_only`` writes the catalog and its hashes but no clip files.
    """
    if fmt not in motion.FORMATS:
        raise RuntimeError(f"Unknown format {fmt!r}; expected one of {motion.FORMATS}")
    catalog_ids = read_clip_list(catalog)
    clip_ids = catalog_ids
    if only is not None:
        missing = sorted(set(only) - set(catalog_ids))
        if missing:
            raise RuntimeError(f"--only lists {len(missing)} clips that are not in the catalog; first={missing[:3]}")
        selected = set(only)
        clip_ids = [clip_id for clip_id in catalog_ids if clip_id in selected]
    labels = sorted({split_clip_id(clip_id)[0] for clip_id in clip_ids})
    sources = load_sources()
    unknown = [label for label in labels if label not in sources]
    if unknown:
        raise RuntimeError(f"Sources {unknown} have no entry in {SOURCES_PATH.name}")
    names = {clip_id: clip_file_name(clip_id) for clip_id in clip_ids}
    if len(set(names.values())) != len(names):
        raise RuntimeError("Training file names must be unique across sources")
    missing_artifacts = sorted(set(names.values()) - set(artifacts))
    if missing_artifacts:
        raise RuntimeError(f"{len(missing_artifacts)} clips have no checksum entry; first={missing_artifacts[:3]}")

    output.mkdir(parents=True, exist_ok=True)
    if not resume and any(output.iterdir()):
        raise RuntimeError(f"{output} is not empty; pass --resume to continue or extend an earlier build")
    previous = output / RELEASE_NAME
    if resume and previous.is_file():
        earlier = json.loads(previous.read_text(encoding="utf-8"))
        if earlier.get("format") != fmt or earlier.get("clip_files", True) == hashes_only:
            raise RuntimeError(f"{output} holds a release of another format or kind")
    known = set(catalog_ids)
    records = {
        clip_id: record
        for clip_id, record in (_finished(output, hashes_only=hashes_only) if resume else {}).items()
        if clip_id in known
        and artifacts.get(clip_file_name(clip_id)) == Artifact(record.training_sha256, record.training_bytes)
    }
    todo = [clip_id for clip_id in clip_ids if clip_id not in records]
    missing_dirs = sorted({split_clip_id(clip_id)[0] for clip_id in todo} - set(source_dirs))
    if missing_dirs:
        raise RuntimeError(f"No --source-dir for {missing_dirs}")
    settings = BuildSettings(fmt, model_path, max_position_error_m, max_rotation_error_rad, hashes_only)
    tasks = []
    for clip_id in todo:
        label = split_clip_id(clip_id)[0]
        relative = f"{label}/{names[clip_id]}"
        task = BuildTask(
            clip_id,
            source_dirs[label] / names[clip_id],
            output / relative,
            relative,
            artifacts[names[clip_id]],
            sources[label].license,
        )
        tasks.append((task, settings))
    with (output / PARTIAL_NAME).open("a", encoding="utf-8") as partial:
        for record in map_jobs(_build_one, tasks, workers):
            records[record.clip_id] = record
            partial.write(f"{record.to_json()}\n")
            partial.flush()

    ordered = [records[clip_id] for clip_id in sorted(records)]
    write_catalog(output / CATALOG_NAME, ordered)
    payload = json.loads(SOURCES_PATH.read_text(encoding="utf-8"))
    included_labels = sorted({record.source for record in ordered})
    included = {"schema": SOURCES_SCHEMA, "sources": {label: payload["sources"][label] for label in included_labels}}
    (output / SOURCES_PATH.name).write_text(json.dumps(included, indent=2) + "\n", encoding="utf-8")
    shutil.copyfile(PACKAGE_DIR / CARD_NAME, output / CARD_NAME)
    summary = {
        "schema": RELEASE_SCHEMA,
        "format": fmt,
        "clip_files": not hashes_only,
        "fps": motion.FPS,
        "clips": len(ordered),
        "frames": sum(record.frames for record in ordered),
        "bytes": sum(record.bytes for record in ordered),
        "sources": source_totals(ordered),
        "joint_names": list(motion.JOINT_NAMES),
        "body_names": list(motion.BODY_NAMES),
        "catalog_sha256": motion.sha256_file(output / CATALOG_NAME),
        "training_catalog_sha256": motion.sha256_file(catalog),
    }
    if fmt == "compact":
        summary["kinematics"] = {
            "model": model_label(model_path),
            "fingerprint": cached_kinematics(model_path).fingerprint,
            "max_position_error_m": max((record.max_position_error_m or 0.0) for record in ordered),
            "max_rotation_error_rad": max((record.max_rotation_error_rad or 0.0) for record in ordered),
        }
        summary["velocity_convention"] = kinematics.VELOCITY_CONVENTION
    (output / RELEASE_NAME).write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (output / PARTIAL_NAME).unlink()
    return summary


def read_release(release: Path) -> tuple[dict[str, Any], list[ClipRecord]]:
    summary: dict[str, Any] = json.loads((release / RELEASE_NAME).read_text(encoding="utf-8"))
    if summary.get("schema") != RELEASE_SCHEMA or summary.get("format") not in motion.FORMATS:
        raise RuntimeError(f"{release / RELEASE_NAME}: not a {RELEASE_SCHEMA} release")
    catalog = release / CATALOG_NAME
    if motion.sha256_file(catalog) != summary["catalog_sha256"]:
        raise RuntimeError(f"{catalog}: sha256 differs from {RELEASE_NAME}")
    return summary, read_catalog(catalog)


def _verify_one(job: tuple[Path, ClipRecord, str]) -> str | None:
    path, record, fmt = job
    try:
        if path.stat().st_size != record.bytes or motion.sha256_file(path) != record.sha256:
            return f"{record.clip_id}: size or sha256 differs from the catalog"
        arrays = motion.load_npz(path)
        frames = motion.validate(arrays, fmt, name=record.clip_id)
        if frames != record.frames:
            return f"{record.clip_id}: {frames} frames, catalog says {record.frames}"
    except (OSError, ValueError, RuntimeError) as error:
        return f"{record.clip_id}: {error}"
    return None


def verify(release: Path, *, workers: int = 1, model_path: Path | None = None) -> dict[str, Any]:
    """Check hashes, shapes and totals of a release directory; raises with every problem found."""
    summary, records = read_release(release)
    problems: list[str] = []
    expected = {record.path for record in records} if summary.get("clip_files", True) else set()
    present = {path.relative_to(release).as_posix() for path in release.glob("*/*.npz")}
    problems += [f"{path}: listed in the catalog but missing" for path in sorted(expected - present)]
    problems += [f"{path}: not in the catalog" for path in sorted(present - expected)]
    jobs = [(release / record.path, record, str(summary["format"])) for record in records if record.path in present]
    problems += [problem for problem in map_jobs(_verify_one, jobs, workers) if problem is not None]
    for key, value in (
        ("clips", len(records)),
        ("frames", sum(record.frames for record in records)),
        ("bytes", sum(record.bytes for record in records)),
        ("sources", source_totals(records)),
    ):
        if summary[key] != value:
            problems.append(f"{RELEASE_NAME}: {key} differs from the catalog")
    included = json.loads((release / SOURCES_PATH.name).read_text(encoding="utf-8"))["sources"]
    if sorted(included) != sorted(summary["sources"]):
        problems.append(f"{SOURCES_PATH.name}: sources differ from the catalog")
    if (
        summary["format"] == "compact"
        and cached_kinematics(model_path).fingerprint != summary["kinematics"]["fingerprint"]
    ):
        problems.append("The G1 model's kinematic fingerprint differs from the one the release was built with")
    if problems:
        shown = "\n  ".join(problems[:50])
        raise RuntimeError(f"{len(problems)} problems in {release}:\n  {shown}")
    return {"clips": len(records), "frames": summary["frames"], "format": summary["format"], "problems": 0}


def _expand_one(job: tuple[Path, ClipRecord, Path, Path | None]) -> int:
    path, record, output_path, model_path = job
    if motion.sha256_file(path) != record.sha256:
        raise RuntimeError(f"{record.clip_id}: sha256 differs from the catalog")
    dense = kinematics.expand(motion.load_npz(path), cached_kinematics(model_path), name=record.clip_id)
    motion.write_npz(output_path, dense)
    return record.frames


def expand_release(
    release: Path,
    output: Path,
    *,
    clip_ids: list[str] | None = None,
    sources: set[str] | None = None,
    skip_existing: bool = False,
    workers: int = 1,
    model_path: Path | None = None,
) -> dict[str, Any]:
    """Write ``<output>/<clip_id>.npz`` Holosoma motions for the selected clips of a compact release."""
    summary, records = read_release(release)
    if summary["format"] != "compact":
        raise RuntimeError(f"{release} is a {summary['format']} release; its clips are already Holosoma motions")
    if not summary.get("clip_files", True):
        raise RuntimeError(f"{release} carries hashes only; rebuild the clips from their sources first")
    if cached_kinematics(model_path).fingerprint != summary["kinematics"]["fingerprint"]:
        raise RuntimeError("The G1 model's kinematic fingerprint differs from the one the release was built with")
    by_id = {record.clip_id: record for record in records}
    if clip_ids is not None:
        missing = sorted(set(clip_ids) - set(by_id))
        if missing:
            raise RuntimeError(f"{len(missing)} requested clips are not in the release; first={missing[:3]}")
        selected = [by_id[clip_id] for clip_id in sorted(set(clip_ids))]
    else:
        selected = records
    if sources is not None:
        selected = [record for record in selected if record.source in sources]
    output.mkdir(parents=True, exist_ok=True)
    jobs = []
    skipped = 0
    for record in selected:
        target = output / f"{record.clip_id}.npz"
        if skip_existing and target.is_file():
            skipped += 1
            continue
        jobs.append((release / record.path, record, target, model_path))
    frames = sum(map_jobs(_expand_one, jobs, workers))
    result = {
        "release_catalog_sha256": summary["catalog_sha256"],
        "velocity_convention": kinematics.VELOCITY_CONVENTION,
        "clips": len(selected),
        "expanded": len(jobs),
        "skipped_existing": skipped,
        "frames_expanded": frames,
        "sources": dict(sorted(Counter(record.source for record in selected).items())),
    }
    (output / "expand.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result
