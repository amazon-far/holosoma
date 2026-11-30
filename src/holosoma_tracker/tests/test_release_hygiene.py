"""Everything the release adds over public Holosoma carries no internal names, paths, run codes or notes.

The scan reads the lines the release adds: ``git diff`` against the public base commit, from the working tree, plus
untracked files; a file new in the release is read whole. The patterns are those of ``_hygiene.py``. The evaluation
kit and the corpus files keep their own scans for their domain names (dataset repositories, corpus labels). Skipped
outside a git checkout that has the base commit.
"""

from __future__ import annotations

import hashlib
import shutil
import subprocess
from pathlib import Path

import pytest
from _hygiene import forbidden_hits

import holosoma_tracker

REPO = Path(holosoma_tracker.__file__).resolve().parents[3]
RELEASE_BASE = "c9882fce"
"""The public Holosoma commit the release is built on."""
TEXT_SUFFIXES = {
    "", ".cfg", ".cmake", ".cpp", ".h", ".hpp", ".html", ".ini", ".json", ".lock", ".md", ".py", ".sh", ".toml",
    ".tsv", ".txt", ".urdf", ".xml", ".yaml", ".yml",
}  # fmt: skip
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
    # An upstream author's copyright line in a third-party license notice.
    (
        "THIRD_PARTY_LICENSES",
        "cddd67830982a78cc83998c15c13e49e1cb6bea286c4507cb5510d9c6aba4ec3",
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


def _git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, check=False)


def _has_base() -> bool:
    return shutil.which("git") is not None and _git("cat-file", "-e", f"{RELEASE_BASE}^{{commit}}").returncode == 0


def release_additions() -> dict[str, str]:
    """``{path: added text}`` of every text file the release adds or changes (working tree against the base)."""
    added: dict[str, list[str]] = {}
    path: str | None = None
    for line in _git("diff", "-U0", "--no-color", "--no-ext-diff", RELEASE_BASE).stdout.splitlines():
        if line.startswith("+++ "):
            path = line[6:] if line.startswith("+++ b/") else None
        elif line.startswith("+") and path is not None and Path(path).suffix in TEXT_SUFFIXES:
            added.setdefault(path, []).append(line[1:])
    for untracked in _git("ls-files", "--others", "--exclude-standard").stdout.splitlines():
        file = REPO / untracked
        if file.suffix in TEXT_SUFFIXES and file.is_file():
            try:
                added[untracked] = file.read_text(encoding="utf-8").splitlines()
            except UnicodeDecodeError:
                continue
    return {name: "\n".join(lines) for name, lines in added.items()}


def test_the_scan_detects_a_planted_name() -> None:
    assert forbidden_hits("trained by run D" + "87 on " + "s3" + "://far-bucket")
    assert forbidden_hits("removed (" + "US" + "ER 11-23)")
    assert not forbidden_hits("Holosoma-Local and Holosoma-Global on MotionDecode, logged to W&B (WANDB_BASE_URL)")


@pytest.mark.skipif(not _has_base(), reason=f"not a git checkout containing the base commit {RELEASE_BASE}")
def test_release_additions_carry_no_internal_references() -> None:
    additions = release_additions()
    assert "src/holosoma_tracker/pyproject.toml" in additions, "the scan found none of the release's files"
    hits = {
        name: sorted({hit for hit in forbidden_hits(text) if (name, _sha256(hit)) not in ALLOWED})
        for name, text in additions.items()
    }
    hits = {name: found for name, found in hits.items() if found}
    assert not hits, "\n".join(f"{name}: {found}" for name, found in sorted(hits.items()))
