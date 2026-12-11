"""Download the MotionDecode splits, verify them and install them into the harness tree.

Every split is a Hugging Face dataset repository pinned in ``suites.json`` (repository, revision, clip list and every
clip's sha256). ``--download`` fetches each split at its pinned revision into ``<data>/<split>`` with the standard
library: the repository's file list, then every file, the pinned ones checked against their sha256; HTTP 429 / 5xx
and connection errors are retried with exponential backoff (``HF_TOKEN`` is sent when set, ``HF_ENDPOINT`` overrides
the Hub URL), and files already present are kept, so an interrupted download resumes.
Run with the harness's own Python (``setup_harness.sh`` does this):

    <harness>/.venv/bin/python fetch.py --harness <harness> --data <data> --download
    <harness>/.venv/bin/python fetch.py --harness <harness> --data <data>   # splits already downloaded
    <harness>/.venv/bin/python fetch.py --harness <harness> --verify-only

- MotionDecode: a split passes when its ``motion-list.txt`` lists exactly the pinned clips in the pinned order and every
  clip matches its sha256 in ``suites.json``; the split is then installed (hard links where possible) into
  ``<harness>/datasets/motiondecode/<split>``. The harness's ``scripts/tracking_experiment/manifests/motiondecode.json``
  must name the pinned revision and clip count. The datasets name their reference FK model at a moving revision
  (``@main``); the installed manifest is rewritten to the pinned revision that the published numbers resolved
  (``reference_fk`` in ``suites.json``), so later uploads to that model repository cannot change the reference body
  positions.
- ``--verify-only``: check the installed splits again, without ``--data``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

SUITES_PATH = Path(__file__).with_name("suites.json")
HARNESS_MANIFEST = "scripts/tracking_experiment/manifests/motiondecode.json"
MOTION_LIST = "motion-list.txt"
HUB = "https://huggingface.co"
RETRY_STATUS = frozenset({429, 500, 502, 503, 504})
MAX_WAIT_S = 120.0
SKIP_FILES = frozenset({".gitattributes"})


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


def _retry_after(value: str | None) -> float | None:
    try:
        return float(value) if value is not None else None
    except ValueError:  # an HTTP date: fall back to the backoff
        return None


def hub_get(url: str, *, attempts: int = 8, backoff_s: float = 2.0, timeout_s: float = 120.0) -> bytes:
    """GET ``url`` from the Hub; HTTP 429 / 5xx and connection errors are retried with exponential backoff (or the
    server's Retry-After), up to ``attempts`` tries."""
    if not url.startswith(("https://", "http://")):
        raise ValueError(f"{url}: not an http(s) URL")
    headers = {"User-Agent": "holosoma-tracker-eval-kit"}
    if os.environ.get("HF_TOKEN"):
        headers["Authorization"] = f"Bearer {os.environ['HF_TOKEN']}"
    delay = backoff_s
    for attempt in range(1, attempts + 1):
        try:
            request = urllib.request.Request(url, headers=headers)  # noqa: S310 - http(s) only, checked above
            with urllib.request.urlopen(request, timeout=timeout_s) as response:  # noqa: S310
                return bytes(response.read())
        except urllib.error.HTTPError as error:
            if error.code not in RETRY_STATUS or attempt == attempts:
                raise
            after = _retry_after(error.headers.get("Retry-After") if error.headers else None)
            wait = delay if after is None else after
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == attempts:
                raise
            wait = delay
        time.sleep(min(wait, MAX_WAIT_S))
        delay = min(2.0 * delay, MAX_WAIT_S)
    raise AssertionError("unreachable")


def dataset_files(repository: str, revision: str) -> list[str]:
    """The files of a Hub dataset repository at ``revision`` (without .gitattributes)."""
    hub = os.environ.get("HF_ENDPOINT", HUB).rstrip("/")
    entries = json.loads(hub_get(f"{hub}/api/datasets/{repository}/tree/{revision}?recursive=true"))
    return sorted(e["path"] for e in entries if e.get("type") == "file" and e["path"] not in SKIP_FILES)


def download_split(
    repository: str, revision: str, dest: Path, pinned: Mapping[str, str], *, workers: int = 4
) -> tuple[int, int]:
    """Download every file of ``repository`` at ``revision`` into ``dest`` (the files ``hf download`` writes); the
    files in ``pinned`` must match their sha256. Returns (files fetched, files kept from an earlier download)."""
    files = dataset_files(repository, revision)
    missing = sorted(set(pinned) - set(files))
    if missing:
        raise ValueError(f"{repository}@{revision}: {len(missing)} pinned files are missing (first: {missing[0]})")
    hub = os.environ.get("HF_ENDPOINT", HUB).rstrip("/")

    def get(path: str) -> bool:
        target = dest / path
        want = pinned.get(path)
        if target.is_file() and (want is None or sha256_file(target) == want):
            return False
        data = hub_get(f"{hub}/datasets/{repository}/resolve/{revision}/{urllib.parse.quote(path)}")
        if want is not None and hashlib.sha256(data).hexdigest() != want:
            raise ValueError(f"{repository}@{revision}: {path}: sha256 differs from the pinned file")
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_name(target.name + ".part")
        part.write_bytes(data)
        part.replace(target)
        return True

    with ThreadPoolExecutor(max_workers=workers) as pool:
        fetched = sum(pool.map(get, files))
    return fetched, len(files) - fetched


def split_pins(split: Mapping[str, Any]) -> dict[str, str]:
    """The sha256 pins of a MotionDecode split: its clip list and every clip."""
    return {MOTION_LIST: split["motion_list_sha256"], **{c["path"]: c["sha256"] for c in split["clips"]}}


def download(suites: Mapping[str, Any], data: Path) -> None:
    """Download the pinned MotionDecode splits into ``data/<split>``."""
    for name, split in suites["splits"].items():
        fetched, kept = download_split(split["repository"], split["revision"], data / name, split_pins(split))
        print(f"[OK] downloaded {name} at {split['revision'][:12]}: {fetched} files fetched, {kept} already present")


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


def fetch_motiondecode(harness: Path, suites: dict[str, Any], *, data: Path | None) -> dict[str, int]:
    """Verify (and, with ``data``, first install from ``data/<split>``) every MotionDecode split."""
    published = json.loads((harness / HARNESS_MANIFEST).read_text(encoding="utf-8"))
    counts = {}
    for name, split in suites["splits"].items():
        entry = published[name]
        if entry["revision"] != split["revision"] or int(entry["count"]) != split["count"]:
            raise ValueError(f"{HARNESS_MANIFEST}: {name} is not the pinned revision/count")
        root = harness / "datasets" / "motiondecode" / name
        if data is not None:
            source = data / name
            if not (source / MOTION_LIST).is_file():
                raise ValueError(f"{source}: no {MOTION_LIST}; download the {name} split at {split['revision']}")
            if sha256_file(source / MOTION_LIST) != split["motion_list_sha256"]:
                raise ValueError(f"{source / MOTION_LIST}: sha256 differs from the pinned list")
            verify_clips(source, split["clips"], read_listing(source / MOTION_LIST))
            install_tree(source, root)
        if sha256_file(root / MOTION_LIST) != split["motion_list_sha256"]:
            raise ValueError(f"{root / MOTION_LIST}: sha256 differs from the pinned list")
        counts[name] = verify_clips(root, split["clips"], read_listing(root / MOTION_LIST))
        pin_reference_fk(root, suites["reference_fk"])
    return counts


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--harness", type=Path, required=True, help="the patched sim2real tree")
    parser.add_argument("--data", type=Path, help="the directory holding the splits, one per subdirectory")
    parser.add_argument("--download", action="store_true", help="first download the pinned splits into --data")
    parser.add_argument("--verify-only", action="store_true", help="check the installed splits, without --data")
    args = parser.parse_args(argv)
    if args.verify_only == (args.data is not None):
        parser.error("give either --data <dir> or --verify-only")
    if args.download and args.data is None:
        parser.error("--download needs --data <dir>")
    suites = load_suites()
    harness = args.harness.resolve()
    data = args.data.resolve() if args.data is not None else None
    if data is not None and args.download:
        download(suites, data)
    for name, count in fetch_motiondecode(harness, suites, data=data).items():
        print(f"[OK] MotionDecode {name}: {count} clips, sha256 verified")


if __name__ == "__main__":
    main()
