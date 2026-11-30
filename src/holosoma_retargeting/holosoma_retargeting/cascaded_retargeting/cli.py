"""Retarget BVH motion packages to Holosoma G1 motion clips with the cascaded retargeting pipeline.

    holosoma-retarget-cascaded --input <packages> --output g1_clips --workers 32 \
        --soma-retargeter <soma-retargeter checkout>

``--input`` is one package (``<motion_id>/motion_actor.bvh`` + ``metadata.json``) or any directory above packages.
Every clip gets ``qc/<motion_id>.json``; clips that pass every gate are written as ``<motion_id>.npz`` (the Holosoma
``MotionLoader`` schema, 30 bodies, 50 Hz). ``retarget.jsonl`` lists one row per clip and ``retarget.json`` the
totals and the settings used. The defaults are the settings the Holosoma-Local corpus was made with. Packages whose
clip fails a gate are dropped. ``--soma-retargeter`` (or ``HOLOSOMA_SOMA_RETARGETER``) is a checkout of NVIDIA
soma-retargeter at the pinned commit (``setup_soma.sh``), whose G1 IK map, scales and zero pose the GMR solve reads.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import multiprocessing
import os
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import tyro

from holosoma_retargeting.cascaded_retargeting import bvh_source, pipeline, soma_assets
from holosoma_retargeting.cascaded_retargeting.config import PipelineConfig, default_scene_xml
from holosoma_retargeting.cascaded_retargeting.motion import npz_bytes

QC_DIR = "qc"
REJECTED_DIR = "rejected"
LOG_NAME = "retarget.jsonl"
SUMMARY_NAME = "retarget.json"


@dataclasses.dataclass(frozen=True)
class Args:
    input: Path
    """A package directory, or a directory containing packages."""

    output: Path
    """Output directory."""

    scene_xml: Path | None = None
    """G1 MuJoCo scene with group-3 collision geoms and a ground plane named ``floor``; default: the corpus retargeting
    model (``assets/scenes/scene_g1_29dof_corpus.xml``)."""

    workers: int = 1
    """Worker processes; 0 = one per CPU."""

    write_rejected: bool = False
    """Also write clips that fail a gate, under ``rejected/``."""

    skip_existing: bool = False
    """Skip packages that already have a QC record in ``output`` (resume an interrupted run)."""

    soma_retargeter: Path | None = None
    """Checkout of NVIDIA soma-retargeter at the pinned commit (``setup_soma.sh``); default:
    ``HOLOSOMA_SOMA_RETARGETER``."""

    pipeline: PipelineConfig = dataclasses.field(default_factory=PipelineConfig)


_EVALUATOR: pipeline.Evaluator | None = None


def _initialize(scene_xml: str, config: PipelineConfig) -> None:
    global _EVALUATOR  # noqa: PLW0603 - one evaluator per worker process
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    _EVALUATOR = pipeline.Evaluator(Path(scene_xml), config)


def _write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        stream.write(data)
        temporary = Path(stream.name)
    temporary.replace(path)


def _run(job: tuple[str, str, str, PipelineConfig, bool]) -> dict[str, Any]:
    directory, output, scene_xml, config, write_rejected = job
    if _EVALUATOR is None:
        _initialize(scene_xml, config)
    assert _EVALUATOR is not None
    result = pipeline.process_package(Path(directory), _EVALUATOR)
    record = result.record
    motion_id = str(record["motion_id"])
    row = {
        "motion_id": motion_id,
        "status": record["status"],
        "admitted": bool(record["quality_pass"]),
        "reasons": sorted(record["structural_failure_reasons"]) + sorted(record["quality_failure_reasons"]),
        "frames": record.get("frames"),
        "source_sha256": record.get("source_sha256"),
        "elapsed_seconds": record["elapsed_seconds"],
    }
    if result.arrays is not None and (record["quality_pass"] or write_rejected):
        data = npz_bytes(result.arrays)
        relative = f"{motion_id}.npz" if record["quality_pass"] else f"{REJECTED_DIR}/{motion_id}.npz"
        _write_atomic(Path(output) / relative, data)
        row["path"] = relative
        row["sha256"] = hashlib.sha256(data).hexdigest()
        record["output"] = {"path": relative, "sha256": row["sha256"], "bytes": len(data)}
    _write_atomic(
        Path(output) / QC_DIR / f"{motion_id}.json",
        (json.dumps(record, indent=1, sort_keys=True, default=_json) + "\n").encode(),
    )
    return row


def _json(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"not JSON serializable: {type(value).__name__}")


def run(args: Args) -> dict[str, Any]:
    scene_xml = (args.scene_xml or default_scene_xml()).resolve()
    packages = bvh_source.find_packages(args.input)
    if not packages:
        raise SystemExit(f"{args.input}: no packages ({bvh_source.BVH_NAME} + {bvh_source.METADATA_NAME})")
    if len({package.name for package in packages}) != len(packages):
        raise SystemExit(f"{args.input}: duplicate motion ids")
    if args.soma_retargeter is not None:
        os.environ[soma_assets.CHECKOUT_ENV] = str(args.soma_retargeter.resolve())
        soma_assets.configure(args.soma_retargeter.resolve())
    soma_assets.tables()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.skip_existing:
        for path in sorted((args.output / QC_DIR).glob("*.json")):
            schema = json.loads(path.read_text(encoding="utf-8")).get("schema")
            if schema != pipeline.QC_SCHEMA:
                raise SystemExit(
                    f"{path}: QC schema {schema!r} is not supported; this version writes {pipeline.QC_SCHEMA!r}. "
                    "Re-run the pipeline to regenerate these outputs."
                )
    todo = [
        package
        for package in packages
        if not (args.skip_existing and (args.output / QC_DIR / f"{package.name}.json").is_file())
    ]
    jobs = [(str(package), str(args.output), str(scene_xml), args.pipeline, args.write_rejected) for package in todo]
    workers = max(1, os.cpu_count() or 1) if args.workers <= 0 else args.workers
    log = args.output / LOG_NAME

    def with_previous(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        previous = []
        if args.skip_existing and log.is_file():
            done = {row["motion_id"] for row in rows}
            previous = [
                row
                for row in map(json.loads, log.read_text(encoding="utf-8").splitlines())
                if row["motion_id"] not in done
            ]
        return {str(row["motion_id"]): row for row in previous + rows}

    if workers == 1:
        by_id = with_previous([_run(job) for job in jobs])
    else:
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=context, initializer=_initialize, initargs=(str(scene_xml), args.pipeline)
        ) as pool:
            by_id = with_previous(list(pool.map(_run, jobs, chunksize=1)))
    rows = sorted(by_id.values(), key=lambda row: str(row["motion_id"]))
    _write_atomic(log, "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows).encode())
    summary = {
        "packages": len(packages),
        "processed": len(rows),
        "admitted": sum(bool(row["admitted"]) for row in rows),
        "status": dict(sorted(Counter(str(row["status"]) for row in rows).items())),
        "reasons": dict(sorted(Counter(reason for row in rows for reason in row["reasons"]).items())),
        "scene_xml": scene_xml.name,
        "settings": dataclasses.asdict(args.pipeline),
        "soma_retargeter": soma_assets.COMMIT,
    }
    _write_atomic(args.output / SUMMARY_NAME, (json.dumps(summary, indent=2, sort_keys=True) + "\n").encode())
    return summary


def main() -> None:
    summary = run(tyro.cli(Args, description=__doc__.split("\n\n")[0]))
    print(json.dumps({key: value for key, value in summary.items() if key != "settings"}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
