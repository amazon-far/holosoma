"""Catalogs of the training corpus and of a release directory, and the per-source license table."""

from __future__ import annotations

import dataclasses
import json
import re
from pathlib import Path
from typing import Any

PACKAGE_DIR = Path(__file__).resolve().parent
SOURCES_PATH = PACKAGE_DIR / "sources.json"
SOURCES_SCHEMA = "holosoma-tracker-corpus-sources-v1"
RELEASE_SCHEMA = "holosoma-tracker-corpus-v1"
CATALOG_NAME = "catalog.jsonl"
RELEASE_NAME = "release.json"
NAMESPACE = "--"
SOURCE_PATTERN = re.compile(r"^[a-z][a-z0-9_]*$")
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
REBUILD_METHODS = ("groot-wbc-release", "holosoma-retargeting", "robot-qpos")


@dataclasses.dataclass(frozen=True)
class Rebuild:
    """How ``holosoma-tracker-data rebuild`` regenerates a source's training files from its public release."""

    method: str
    repository: str
    revision: str
    qpos_slice: int = 0
    names: str = "basename"
    mjcf: str = ""
    files: dict[str, str] = dataclasses.field(default_factory=dict)
    fallback_clips: str = ""
    """Clip list in this package of the source's clips that came from an optional fallback retargeter (HiPHI: SoMA);
    a rebuild without that retargeter counts the ones it lacks as ``fallback_not_rebuilt_count``, not as missing."""
    known_differences: str = ""
    """Table in this package (clip id in the first tab-separated column, ``#`` comments allowed) of the source's clips
    that the released pipeline is known to rebuild differently from the corpus; ``rebuild`` reports them as ``listed
    difference`` and fails only on other differences."""
    known_rejections: str = ""
    """Table in this package, in the same format, of the source's clips that the released pipeline rejects on rebuild
    although training admitted them; a rebuild counts the ones it lacks as ``rejected_not_rebuilt_count``, not as
    missing."""


@dataclasses.dataclass(frozen=True)
class Source:
    label: str
    title: str
    upstream: str
    retargeting: str
    source_fps: int
    license: str
    license_url: str
    attribution: str
    rebuild: Rebuild


@dataclasses.dataclass(frozen=True)
class Artifact:
    sha256: str
    size: int


@dataclasses.dataclass(frozen=True)
class ClipRecord:
    """One row of ``catalog.jsonl``."""

    clip_id: str
    source: str
    path: str
    frames: int
    fps: int
    sha256: str
    bytes: int
    training_sha256: str
    training_bytes: int
    license: str
    max_position_error_m: float | None = None
    max_rotation_error_rad: float | None = None
    training_content_sha256: str | None = None
    joint_pos_signature: list[float] | None = None

    def to_json(self) -> str:
        return json.dumps(dataclasses.asdict(self), sort_keys=True)

    @classmethod
    def from_json(cls, line: str, *, where: str) -> ClipRecord:
        try:
            values: dict[str, Any] = json.loads(line)
            record = cls(**values)
        except (TypeError, ValueError) as error:
            raise RuntimeError(f"{where}: invalid catalog row: {error}") from error
        source, _ = split_clip_id(record.clip_id)
        if source != record.source or record.path != f"{source}/{clip_file_name(record.clip_id)}":
            raise RuntimeError(f"{where}: clip {record.clip_id!r} has source {record.source!r} path {record.path!r}")
        for digest in (record.sha256, record.training_sha256, record.training_content_sha256 or "0" * 64):
            if not SHA256_PATTERN.fullmatch(digest):
                raise RuntimeError(f"{where}: invalid sha256 {digest!r}")
        if record.frames < 2 or record.bytes <= 0 or record.training_bytes <= 0:
            raise RuntimeError(f"{where}: invalid frame or byte count")
        return record


def load_sources(path: Path = SOURCES_PATH) -> dict[str, Source]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != SOURCES_SCHEMA:
        raise RuntimeError(f"{path}: schema {payload.get('schema')!r}, expected {SOURCES_SCHEMA!r}")
    sources: dict[str, Source] = {}
    for label, values in payload["sources"].items():
        fields = dict(values)
        source = Source(label=label, rebuild=Rebuild(**fields.pop("rebuild")), **fields)
        if not SOURCE_PATTERN.fullmatch(label) or source.rebuild.method not in REBUILD_METHODS:
            raise RuntimeError(f"{path}: invalid source {label!r}")
        sources[label] = source
    return sources


def split_clip_id(clip_id: str) -> tuple[str, str]:
    """``<source>--<clip>`` -> (source, clip); the clip part keeps everything after the first separator."""
    source, separator, clip = clip_id.partition(NAMESPACE)
    if not separator or not SOURCE_PATTERN.fullmatch(source) or not clip or "/" in clip_id or "\\" in clip_id:
        raise RuntimeError(f"Invalid clip id {clip_id!r}; expected <source>{NAMESPACE}<clip>")
    return source, clip


def clip_file_name(clip_id: str) -> str:
    """File name of a clip inside its source directory: the original training file name."""
    return f"{split_clip_id(clip_id)[1]}.npz"


def clip_id_from_entry(entry: str) -> str:
    """Accepts ``<source>--<clip>`` or ``<source>--<clip>.npz`` (a training catalog row)."""
    clip_id = entry.strip().removesuffix(".npz")
    split_clip_id(clip_id)
    return clip_id


def read_clip_list(path: Path) -> list[str]:
    """Clip ids of a catalog, clip list or table: the first tab-separated field of each line, ``.npz`` optional, ``#``
    comments allowed."""
    clip_ids = [
        clip_id_from_entry(line.split("\t", 1)[0])
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if len(clip_ids) != len(set(clip_ids)):
        raise RuntimeError(f"{path}: duplicate clip ids")
    return clip_ids


def read_artifacts(path: Path) -> dict[str, Artifact]:
    """Training checksum manifest: ``sha256<TAB>bytes<TAB>file name`` per line, keyed by file name."""
    artifacts: dict[str, Artifact] = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        fields = line.split("\t")
        if len(fields) != 3 or not SHA256_PATTERN.fullmatch(fields[0]) or not fields[1].isdigit():
            raise RuntimeError(f"{path}:{number}: expected sha256, bytes and a file name separated by tabs")
        if fields[2] in artifacts:
            raise RuntimeError(f"{path}:{number}: duplicate file {fields[2]!r}")
        artifacts[fields[2]] = Artifact(fields[0], int(fields[1]))
    return artifacts


def read_catalog(path: Path) -> list[ClipRecord]:
    records = [
        ClipRecord.from_json(line, where=f"{path}:{number}")
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1)
        if line.strip()
    ]
    clip_ids = [record.clip_id for record in records]
    if clip_ids != sorted(set(clip_ids)):
        raise RuntimeError(f"{path}: clip ids must be unique and sorted")
    return records


def write_catalog(path: Path, records: list[ClipRecord]) -> None:
    path.write_text("".join(f"{record.to_json()}\n" for record in sorted(records, key=lambda r: r.clip_id)), "utf-8")
