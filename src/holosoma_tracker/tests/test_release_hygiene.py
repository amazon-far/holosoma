"""The package's files carry no internal names, paths, run codes or notes.

The scan reads every text file of the package (this directory's parent) whole, with the patterns of ``_hygiene.py``.
The evaluation kit and the corpus files keep their own scans for their domain names (dataset repositories, corpus
labels).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from _hygiene import forbidden_hits

import holosoma_tracker

ROOT = Path(holosoma_tracker.__file__).resolve().parents[1]
"""``src/holosoma_tracker``: the package, its tests and its documents."""
TEXT_SUFFIXES = {
    "",
    ".cfg",
    ".ini",
    ".json",
    ".md",
    ".py",
    ".sh",
    ".toml",
    ".tsv",
    ".txt",
    ".urdf",
    ".xml",
    ".yaml",
    ".yml",
}
ALLOWED = {
    # Another scan's own pattern source.
    (
        "src/holosoma_tracker/tests/test_data_release.py",
        "46dc943e3424a2254a109373bb5e9e7d016a71c4ad9f38d63991107e091bee56",
    ),
    # The evaluation datasets' repositories, named only in the kit's suite pins, which its downloader reads.
    (
        "src/holosoma_tracker/holosoma_tracker/eval/motiondecode/suites.json",
        "7d9f67b436b333bb332622c182d9761771c06be7716e38e78aaca02e8affaea6",
    ),
    # A co-author of the technical report in the README's citation.
    (
        "src/holosoma_tracker/README.md",
        "ca96a002df6879ebd460ed6a53ca4473b476a3aa20a27439420335a92cb39a41",
    ),
}
"""``(file, sha256 of the match)`` pairs that are not leaks; naming a match by its sha256 keeps it out of this file."""


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def package_files() -> dict[str, str]:
    """``{path relative to src/: text}`` of every text file of the package."""
    files = {}
    for path in sorted(ROOT.rglob("*")):
        if path.is_file() and path.suffix in TEXT_SUFFIXES and "__pycache__" not in path.parts:
            try:
                files[path.relative_to(ROOT.parents[1]).as_posix()] = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
    return files


def test_the_scan_detects_a_planted_name() -> None:
    assert forbidden_hits("trained by run D" + "87 on " + "s3" + "://far-bucket")
    assert forbidden_hits("removed (" + "US" + "ER 11-23)")
    assert not forbidden_hits("Holosoma-Local and Holosoma-Global on MotionDecode, logged to W&B (WANDB_BASE_URL)")


def test_package_files_carry_no_internal_references() -> None:
    files = package_files()
    assert "src/holosoma_tracker/pyproject.toml" in files, "the scan found none of the package's files"
    hits = {
        name: sorted({hit for hit in forbidden_hits(text) if (name, _sha256(hit)) not in ALLOWED})
        for name, text in files.items()
    }
    hits = {name: found for name, found in hits.items() if found}
    assert not hits, "\n".join(f"{name}: {found}" for name, found in sorted(hits.items()))
