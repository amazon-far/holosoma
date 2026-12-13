"""Download the MotionDecode splits, verify them and install them into the harness tree.

Every split is a Hugging Face dataset repository pinned in ``suites.json`` (repository, revision, clip list and every
clip's sha256). ``--download`` fetches each split at its pinned revision into ``<data>/<split>`` with
``huggingface_hub.snapshot_download`` (files already present are kept, so an interrupted download resumes; ``HF_TOKEN``
and ``HF_ENDPOINT`` apply) and checks the pinned files against their sha256.
Run with the harness's own Python, which has ``huggingface_hub`` (``setup_harness.sh`` does this):

    <harness>/.venv/bin/python fetch.py --harness <harness> --data <data> --download
    <harness>/.venv/bin/python fetch.py --harness <harness> --data <data>   # splits already downloaded

A split passes when its ``motion-list.txt`` lists exactly the pinned clips in the pinned order and every clip matches
its sha256 in ``suites.json``; the split is then installed (hard links where possible) into
``<harness>/datasets/motiondecode/<split>``. The harness's ``scripts/tracking_experiment/manifests/motiondecode.json``
must name the pinned revision and clip count. The datasets name their reference FK model at a moving revision
(``@main``); the installed manifest is rewritten to the pinned revision that the published numbers resolved
(``reference_fk`` in ``suites.json``), so later uploads to that model repository cannot change the reference body
positions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

SUITES_PATH = Path(__file__).with_name("suites.json")
HARNESS_MANIFEST = "scripts/tracking_experiment/manifests/motiondecode.json"
MOTION_LIST = "motion-list.txt"


def load_suites(path: Path = SUITES_PATH) -> dict[str, Any]:
    suites = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(suites, dict) or suites.get("schema_version") != 1:
        raise ValueError(f"{path}: unexpected MotionDecode suite pins")
    return suites


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_split(repository: str, revision: str, dest: Path, pinned: Mapping[str, str]) -> None:
    """Download ``repository`` at ``revision`` into ``dest`` (without ``.gitattributes``); the files in ``pinned`` must
    be there and match their sha256."""
    from huggingface_hub import snapshot_download

    snapshot_download(
        repository, repo_type="dataset", revision=revision, local_dir=dest, ignore_patterns=[".gitattributes"]
    )
    for path, want in pinned.items():
        if not (dest / path).is_file():
            raise ValueError(f"{repository}@{revision}: pinned file {path} is missing")
        if sha256_file(dest / path) != want:
            raise ValueError(f"{repository}@{revision}: {path}: sha256 differs from the pinned file")


def split_pins(split: Mapping[str, Any]) -> dict[str, str]:
    """The sha256 pins of a MotionDecode split: its clip list and every clip."""
    return {MOTION_LIST: split["motion_list_sha256"], **{c["path"]: c["sha256"] for c in split["clips"]}}


def download(suites: Mapping[str, Any], data: Path) -> None:
    """Download the pinned MotionDecode splits into ``data/<split>``."""
    for name, split in suites["splits"].items():
        download_split(split["repository"], split["revision"], data / name, split_pins(split))
        print(f"[OK] downloaded {name} at {split['revision'][:12]}")


def verify_clips(root: Path, clips: Sequence[dict[str, str]], listing: Sequence[str]) -> int:
    """Check that ``listing`` names exactly ``clips`` in order and that every clip file matches its sha256."""
    want = [clip["path"] for clip in clips]
    if list(listing) != want:
        raise ValueError(f"{root}: the clip list differs from the pinned list ({len(listing)} vs {len(want)} clips)")
    for clip in clips:
        path = root / clip["path"]
        if not path.is_file():
            raise ValueError(f"{path}: missing")
        if sha256_file(path) != clip["sha256"]:
            raise ValueError(f"{path}: sha256 differs from the pinned clip")
    return len(want)


def read_listing(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def pin_reference_fk(split_root: Path, reference_fk: dict[str, str]) -> None:
    """Rewrite the split manifest's FK model from the moving revision to the pinned one."""
    manifest_path = split_root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["mjcf"] == reference_fk["pinned"]:
        return
    if manifest["mjcf"] != reference_fk["published"]:
        raise ValueError(f"{manifest_path}: FK model {manifest['mjcf']!r} is neither the published nor the pinned one")
    manifest["mjcf"] = reference_fk["pinned"]
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def install_tree(source: Path, target: Path) -> None:
    """Install the files of a downloaded split (hard links where possible; ``manifest.json`` is copied, as it is
    rewritten in place). Download caches are skipped."""
    for path in sorted(source.rglob("*")):
        rel = path.relative_to(source)
        if path.is_dir() or rel.parts[0] in (".cache", ".git", ".huggingface"):
            continue
        dest = target / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() or dest.is_symlink():
            dest.unlink()
        if path.name == "manifest.json":
            shutil.copy2(path, dest)
            continue
        try:
            os.link(path, dest)
        except OSError:
            shutil.copy2(path, dest)


def fetch_motiondecode(harness: Path, suites: dict[str, Any], *, data: Path) -> dict[str, int]:
    """Verify every MotionDecode split in ``data/<split>`` and install it into the harness."""
    published = json.loads((harness / HARNESS_MANIFEST).read_text(encoding="utf-8"))
    counts = {}
    for name, split in suites["splits"].items():
        entry = published[name]
        if entry["revision"] != split["revision"] or int(entry["count"]) != split["count"]:
            raise ValueError(f"{HARNESS_MANIFEST}: {name} is not the pinned revision/count")
        root = harness / "datasets" / "motiondecode" / name
        source = data / name
        if not (source / MOTION_LIST).is_file():
            raise ValueError(f"{source}: no {MOTION_LIST}; download the {name} split at {split['revision']}")
        if sha256_file(source / MOTION_LIST) != split["motion_list_sha256"]:
            raise ValueError(f"{source / MOTION_LIST}: sha256 differs from the pinned list")
        counts[name] = verify_clips(source, split["clips"], read_listing(source / MOTION_LIST))
        install_tree(source, root)
        pin_reference_fk(root, suites["reference_fk"])
    return counts


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--harness", type=Path, required=True, help="the patched sim2real tree")
    parser.add_argument("--data", type=Path, required=True, help="the directory of the splits, one per subdirectory")
    parser.add_argument("--download", action="store_true", help="first download the pinned splits into --data")
    args = parser.parse_args(argv)
    suites = load_suites()
    harness = args.harness.resolve()
    data = args.data.resolve()
    if args.download:
        download(suites, data)
    for name, count in fetch_motiondecode(harness, suites, data=data).items():
        print(f"[OK] MotionDecode {name}: {count} clips, sha256 verified")


if __name__ == "__main__":
    main()
