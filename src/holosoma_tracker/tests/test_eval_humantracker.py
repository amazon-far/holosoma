"""HumanTracker kit: pins, the backends patch, the aggregator and the expected rows (no simulator)."""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

import pytest

import holosoma_tracker
from holosoma_tracker.eval.humantracker import aggregate

KIT = Path(holosoma_tracker.__file__).resolve().parent / "eval" / "humantracker"
PATCH = KIT / "humantracker_79d637da.patch"
README = KIT.parent / "README.md"
SHA256 = re.compile(r"[0-9a-f]{64}")


def _json(name: str) -> dict[str, Any]:
    return json.loads((KIT / name).read_text(encoding="utf-8"))


def test_contract_pins() -> None:
    contract = _json("contract.json")
    bench = contract["benchmark"]
    assert hashlib.sha256(PATCH.read_bytes()).hexdigest() == bench["harness_patch_sha256"]
    pins = (bench["scene_mjcf_sha256"], bench["robot_mjcf_sha256"], bench["reward_model_sha256"])
    assert all(SHA256.fullmatch(value) for value in (*pins, contract["test_split"]["test_json_sha256"]))


def test_patch_registers_the_backends() -> None:
    patch = PATCH.read_text(encoding="utf-8")
    files = re.findall(r"^diff --git a/(\S+) b/", patch, flags=re.MULTILINE)
    assert {
        "src/humantracker/eval/backends/__init__.py",
        "src/humantracker/eval/backends/holosoma_local.py",
        "src/humantracker/eval/backends/holosoma_global.py",
        "src/humantracker/eval/backends/holosoma_rollout.py",
        "run_holosoma_benchmark.py",
    } <= set(files)
    # the contract reader ships once, as holosoma_contract.py in this directory; setup_humantracker.sh copies it in
    assert "src/humantracker/eval/backends/holosoma_contract.py" not in files
    for name in ("holosoma_local", "holosoma_global"):
        assert f'+    "{name}": "humantracker.eval.backends.{name}",' in patch


def _row(category: str, *, ok: bool, mae: float | None, frames: int = 10, score: float = 0.5) -> dict[str, Any]:
    return {
        "category": category,
        "length_ratio": 1.0 if ok else 0.4,
        "joint_pos_mae": mae,
        "total_frames": frames,
        "score": score,
        "score_frames": frames,
        "nonfinite_frame": None,
    }


def test_aggregate_follows_the_harness_rules() -> None:
    rows = [
        _row("Daily", ok=True, mae=0.1, frames=10, score=0.6),
        _row("Daily", ok=False, mae=0.3, frames=30, score=0.2),
        _row("Ground", ok=True, mae=None),  # invalid: counts in the total only
    ]
    result = aggregate.board(rows)
    daily = result["Daily"]
    assert daily["success_count"] == 1
    assert math.isclose(daily["succ_pct"], 50.0)
    assert math.isclose(daily["mpjpe_rad"], (0.1 * 10 + 0.3 * 30) / 40)
    assert math.isclose(daily["humanscore"], 100 * (0.6 * 10 + 0.2 * 30) / 40)
    assert result["Ground"] == {"total": 1, "valid": 0}
    overall = result["Overall"]
    assert overall["total"] == 3
    assert overall["valid"] == 2
    assert math.isclose(overall["succ_pct"], 100 / 3)


def test_aggregate_refuses_a_partial_run(tmp_path: Path) -> None:
    path = tmp_path / "run.json"
    path.write_text(json.dumps({"per_trajectory": [_row("Daily", ok=True, mae=0.1)]}), encoding="utf-8")
    with pytest.raises(ValueError, match="expected 2500"):
        aggregate.load_rows(path, 2500)


def test_readme_table_prints_the_expected_rows() -> None:
    section = README.read_text(encoding="utf-8").split("\n### HumanTracker (2,500-clip test split)\n", 1)[1]
    lines = [line for line in section.split("\n#", 1)[0].splitlines() if line.startswith("| `")]
    table = {cells[1].strip().strip("`"): cells[3:-1] for cells in (line.split("|") for line in lines)}
    expected = _json("expected.json")["rows"]
    assert set(table) == set(expected)
    for label, cells in table.items():
        assert len(cells) == len(aggregate.GROUPS), label
        for group, cell in zip(aggregate.GROUPS, cells, strict=True):
            for text, key in zip(cell.split("/"), aggregate.CELLS, strict=True):
                value = expected[label]["groups"][group][key]
                decimals = len(text.strip().partition(".")[2])
                assert abs(float(text) - value) <= 0.5 * 10.0**-decimals + 1e-9, (label, group, key)


def test_published_rows_pass_their_checks() -> None:
    """The kit's row of SONIC v1.1 (the validity control) reproduces the benchmark's published row."""
    expected = _json("expected.json")
    contract = _json("contract.json")
    checks = contract["published_checks"]
    for label in checks:
        measured = expected["rows"][label]["groups"]
        passed, notes = aggregate.check_published(measured, contract, label)
        assert passed, (label, notes)
        verdict, _ = aggregate.compare(measured, measured, expected)
        assert verdict == "exact"
