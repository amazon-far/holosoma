"""The evaluation kit carries no internal names, paths or run codes.

Single-word names are matched by the sha256 of each lower-case token (and of each pair of adjacent tokens), so this
file does not spell them out either.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

import holosoma_tracker

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _hygiene

PACKAGE_DIR = Path(holosoma_tracker.__file__).resolve().parent
EVAL_DIR = PACKAGE_DIR / "eval"
TESTS_DIR = Path(__file__).resolve().parent
FILES = sorted(
    [
        *(path for path in EVAL_DIR.rglob("*") if path.is_file() and "__pycache__" not in path.parts),
        *TESTS_DIR.glob("test_eval_*.py"),
    ]
)
# The release-wide forbidden tokens (tests/_hygiene.py), plus the experiment-tracker name the kit must not mention.
EXPERIMENT_TRACKER_SHA256 = "87ab62ff5103f0f9c5fa1e1b45885f1a03bcedbb5551f83c0f017bcdd220caa3"
FORBIDDEN_TOKEN_SHA256 = _hygiene.FORBIDDEN_TOKEN_SHA256 | {EXPERIMENT_TRACKER_SHA256}
# Internal run codes (a letter code and a number), object-store URIs and local home directories.
# Stricter than the release-wide patterns: any object-store URI and any home directory.
EVAL_PATTERN = re.compile(r"\bD\d{2,3}\b|\bGE\d{2}\b|" + "s3" + ":/" + "/|/" + "Users/|/" + "home/")
# The evaluation datasets' repositories are pinned once, in the "repository" fields of motiondecode/suites.json (the
# download reads them there): the one place their names may appear. The kit's docs name none. The scans read the
# names from the pins, so no test spells them out.
DATASET_NAMES_FILE = EVAL_DIR / "motiondecode" / "suites.json"
DATASET_REPOSITORIES = sorted(
    split["repository"] for split in json.loads(DATASET_NAMES_FILE.read_text(encoding="utf-8"))["splits"].values()
)


def forbidden_hits(text: str) -> list[str]:
    """Forbidden patterns and the tokens (or token pairs) whose sha256 is in the forbidden set."""
    return EVAL_PATTERN.findall(text) + _hygiene.forbidden_hits(text, FORBIDDEN_TOKEN_SHA256)


def test_the_scan_covers_the_kit() -> None:
    names = {path.name for path in FILES}
    assert {"README.md", "sim2real_7fb055e_edits.json", "humantracker_79d637da.patch", "suites.json"} <= names


def test_the_scan_detects_a_planted_name() -> None:
    assert forbidden_hits("trained by run D" + "87 on " + "s3" + "://bucket")
    assert all(forbidden_hits(f"the {name} split") for name in DATASET_REPOSITORIES)
    assert not forbidden_hits("Holosoma-Local and SONIC v1.1 on MotionDecode and HumanTracker")


@pytest.mark.parametrize("path", FILES, ids=[str(path.relative_to(PACKAGE_DIR.parent)) for path in FILES])
def test_eval_files_carry_no_internal_references(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    if path == DATASET_NAMES_FILE:
        for name in DATASET_REPOSITORIES:
            text = text.replace(f'"repository": "{name}"', "")
    assert not forbidden_hits(text), path


def test_the_dataset_repositories_are_named_only_in_the_suite_pins() -> None:
    text = DATASET_NAMES_FILE.read_text(encoding="utf-8")
    assert len(set(DATASET_REPOSITORIES)) == 4
    for name in DATASET_REPOSITORIES:
        assert text.count(name) == 1 and f'"repository": "{name}"' in text, name
    others = [path for path in FILES if path != DATASET_NAMES_FILE]
    assert not any(name in path.read_text(encoding="utf-8") for path in others for name in DATASET_REPOSITORIES)
