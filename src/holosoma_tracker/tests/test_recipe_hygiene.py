from __future__ import annotations

import re
from pathlib import Path

import pytest

import holosoma_tracker

PACKAGE_DIR = Path(holosoma_tracker.__file__).resolve().parent
RECIPE_PARTS = ("agents", "command", "config_values", "envs", "networks", "robots", "simulator", "terms")
FILES = sorted(
    [
        *(path for part in RECIPE_PARTS for path in (PACKAGE_DIR / part).rglob("*") if path.is_file()),
        PACKAGE_DIR / "distributed.py",
        PACKAGE_DIR / "hooks.py",
        *(Path(__file__).resolve().parent / "fixtures").glob("holosoma_local_*.json"),
    ]
)
FILES = [path for path in FILES if "__pycache__" not in path.parts]
# Object-store URIs, experiment-tracker hosts, internal run codes and the external baseline's internal names.
FORBIDDEN = re.compile(r"s3://|wandb\.io|\bD\d{2,3}\b|\bGE\d{2}\b|(?i:sonic)|/data/|/root/")


@pytest.mark.parametrize("path", FILES, ids=[str(path.relative_to(PACKAGE_DIR.parent)) for path in FILES])
def test_recipe_files_carry_no_internal_references(path: Path) -> None:
    assert not FORBIDDEN.findall(path.read_text(encoding="utf-8")), path
