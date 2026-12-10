"""``holosoma-tracker-data``: build, verify, expand and rebuild the released training corpus.

    # release directory from the training catalog, its checksum manifest and local copies of each source
    holosoma-tracker-data build --catalog catalog.txt --artifacts motions.sha256.tsv \
        --source-dir bones=clips/bones --source-dir hiphi=clips/hiphi ... --output release --format compact
    holosoma-tracker-data verify release
    # Holosoma motion NPZs for training, one <source>--<clip>.npz per clip
    holosoma-tracker-data expand release motions --workers 16
    # regenerate one source's training clips from its public release and compare them with a catalog
    holosoma-tracker-data rebuild --source amass --input retargeted/amass --output rebuilt
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Sequence
from pathlib import Path

from holosoma_tracker.data import motion, rebuild, release
from holosoma_tracker.data.corpus import read_artifacts, read_clip_list


def _source_dirs(values: list[str]) -> dict[str, Path]:
    directories: dict[str, Path] = {}
    for value in values:
        label, separator, directory = value.partition("=")
        if not separator or not label or not directory or label in directories:
            raise SystemExit(f"--source-dir must be a unique <source>=<directory>, got {value!r}")
        directories[label] = Path(directory)
    return directories


def _labels(value: str | None) -> set[str] | None:
    return None if value is None else {label.strip() for label in value.split(",") if label.strip()}


def _workers(value: int) -> int:
    return max(1, os.cpu_count() or 1) if value <= 0 else value


def _build(args: argparse.Namespace) -> dict[str, object]:
    return release.build(
        catalog=args.catalog,
        artifacts=read_artifacts(args.artifacts),
        source_dirs=_source_dirs(args.source_dir),
        output=args.output,
        fmt=args.format,
        only=None if args.only is None else read_clip_list(args.only),
        resume=args.resume,
        hashes_only=args.hashes_only,
        workers=_workers(args.workers),
        model_path=args.model,
        max_position_error_m=args.max_position_error,
        max_rotation_error_rad=args.max_rotation_error,
    )


def _verify(args: argparse.Namespace) -> dict[str, object]:
    return release.verify(args.release, workers=_workers(args.workers), model_path=args.model)


def _expand(args: argparse.Namespace) -> dict[str, object]:
    return release.expand_release(
        args.release,
        args.output,
        clip_ids=None if args.only is None else read_clip_list(args.only),
        sources=_labels(args.sources),
        skip_existing=args.skip_existing,
        workers=_workers(args.workers),
        model_path=args.model,
    )


def _rebuild(args: argparse.Namespace) -> dict[str, object]:
    return rebuild.rebuild(
        source=args.source,
        input_dir=args.input,
        output=args.output,
        fmt=args.format,
        release_dir=args.release,
        only=None if args.only is None else read_clip_list(args.only),
        groot_wbc=args.groot_wbc,
        workers=_workers(args.workers),
        model_path=args.model,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="holosoma-tracker-data", description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)

    build = commands.add_parser("build", help="write a release directory from local copies of the training clips")
    build.add_argument(
        "--catalog", type=Path, required=True, help="training catalog, one <source>--<clip>.npz per line"
    )
    build.add_argument(
        "--artifacts", type=Path, required=True, help="sha256<TAB>bytes<TAB><clip>.npz per training file"
    )
    build.add_argument("--source-dir", action="append", default=[], metavar="SOURCE=DIR", help="repeat per source")
    build.add_argument("--output", type=Path, required=True)
    build.add_argument("--format", choices=motion.FORMATS, default="compact")
    build.add_argument("--only", type=Path, help="build only the clips of this list")
    build.add_argument("--resume", action="store_true", help="continue an interrupted build in --output")
    build.add_argument("--hashes-only", action="store_true", help="write the catalog and hashes but no clip files")
    build.add_argument("--max-position-error", type=float, default=release.DEFAULT_MAX_POSITION_ERROR_M, help="m")
    build.add_argument("--max-rotation-error", type=float, default=release.DEFAULT_MAX_ROTATION_ERROR_RAD, help="rad")
    build.set_defaults(handler=_build)

    verify = commands.add_parser("verify", help="check hashes, shapes and totals of a release directory")
    verify.add_argument("release", type=Path)
    verify.set_defaults(handler=_verify)

    expand = commands.add_parser("expand", help="compact release -> Holosoma motion NPZs")
    expand.add_argument("release", type=Path)
    expand.add_argument("output", type=Path)
    expand.add_argument("--only", type=Path, help="expand only the clips of this list")
    expand.add_argument("--sources", help="comma-separated sources to expand")
    expand.add_argument("--skip-existing", action="store_true")
    expand.set_defaults(handler=_expand)

    remake = commands.add_parser("rebuild", help="regenerate a source's training clips from its public release")
    remake.add_argument("--source", required=True, help="corpus source, e.g. amass or bones")
    remake.add_argument(
        "--input",
        type=Path,
        required=True,
        help="local copy of the source's public release (hiphi: the output of the cascaded retargeting pipeline)",
    )
    remake.add_argument("--output", type=Path, required=True)
    remake.add_argument("--format", choices=motion.FORMATS, default="dense", help="write training files or compact")
    remake.add_argument("--release", type=Path, help="release directory whose catalog the clips are compared with")
    remake.add_argument("--only", type=Path, help="rebuild only the clips of this list")
    remake.add_argument("--groot-wbc", type=Path, help="GR00T-WholeBodyControl checkout (Bones-seed only)")
    remake.set_defaults(handler=_rebuild)

    for command in (build, verify, expand, remake):
        command.add_argument("--workers", type=int, default=1, help="processes; 0 = one per CPU")
        command.add_argument("--model", type=Path, help="G1 MJCF (default: Holosoma's g1_29dof.xml)")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    try:
        result = args.handler(args)
    except RuntimeError as error:
        raise SystemExit(f"holosoma-tracker-data {args.command}: {error}") from error
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
