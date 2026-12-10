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
from holosoma_tracker.eval.humantracker import aggregate, holosoma_contract
from holosoma_tracker.eval.motiondecode import stage_policies

KIT = Path(holosoma_tracker.__file__).resolve().parent / "eval" / "humantracker"
PATCH = KIT / "humantracker_79d637da.patch"
README = KIT.parent / "README.md"
SHA256 = re.compile(r"[0-9a-f]{64}")


def _json(name: str) -> dict[str, Any]:
    return json.loads((KIT / name).read_text(encoding="utf-8"))


def _added_file(patch: str, path: str) -> str:
    """The content of a file the patch creates."""
    start = patch.index(f"diff --git a/{path} b/{path}\nnew file mode")
    end = patch.find("\ndiff --git ", start + 1)
    body = patch[start : len(patch) if end < 0 else end + 1]
    hunk = body[body.index("\n@@ ") + 1 :]
    lines = hunk.split("\n")[1:]
    return "".join(line[1:] + "\n" for line in lines if line.startswith("+"))


def test_contract_pins() -> None:
    contract = _json("contract.json")
    bench = contract["benchmark"]
    assert bench["harness_commit"].startswith("79d637da")
    assert hashlib.sha256(PATCH.read_bytes()).hexdigest() == bench["harness_patch_sha256"]
    assert bench["invocation"][:2] == ["--termination_metric", "whole_body"]
    split = contract["test_split"]
    assert split["test_json_sha256"].startswith("fdfb77ef")
    assert split["count"] == sum(split["per_category"].values()) == 2500
    for value in (bench["scene_mjcf_sha256"], bench["robot_mjcf_sha256"], bench["reward_model_sha256"]):
        assert SHA256.fullmatch(value)
    assert set(contract["sonic"]["policies"]) == {"release", "v1_1"}
    extras = contract["holosoma"]["holosoma_global_mocap"]["extras"]
    assert extras == ["--root_source=global", "--tracking_mode=dense_29dof"]


def test_released_checkpoints_match_the_motiondecode_pins() -> None:
    holosoma = _json("contract.json")["holosoma"]
    assert {name: spec["sha256"] for name, spec in holosoma.items()} == stage_policies.RELEASED
    assert all(spec["onnx"] == f"{name}.onnx" for name, spec in holosoma.items())
    for name, policy in stage_policies.SHARED_POLICY.items():
        assert holosoma[name]["tracker"] == holosoma[policy]["tracker"] == "holosoma_local"
        assert holosoma[name]["extras"] == holosoma[policy]["extras"] == []
    assert set(holosoma) <= set(_json("expected.json")["rows"])


def test_patch_registers_the_backends_and_embeds_the_contract_reader() -> None:
    patch = PATCH.read_text(encoding="utf-8")
    files = re.findall(r"^diff --git a/(\S+) b/", patch, flags=re.MULTILINE)
    assert {
        "src/humantracker/eval/backends/__init__.py",
        "src/humantracker/eval/backends/holosoma_contract.py",
        "src/humantracker/eval/backends/holosoma_local.py",
        "src/humantracker/eval/backends/holosoma_global.py",
        "run_holosoma_benchmark.py",
    } <= set(files)
    for name in ("holosoma_local", "holosoma_global"):
        assert f'+    "{name}": "humantracker.eval.backends.{name}",' in patch
    embedded = _added_file(patch, "src/humantracker/eval/backends/holosoma_contract.py")
    assert embedded == (KIT / "holosoma_contract.py").read_text(encoding="utf-8")
    local = _added_file(patch, "src/humantracker/eval/backends/holosoma_local.py")
    assert "holosoma_contract.policy_inputs(inputs)" in local
    assert "holosoma_contract.feed(obs, self.has_time_step)" in local
    global_backend = _added_file(patch, "src/humantracker/eval/backends/holosoma_global.py")
    assert 'MODE_VISIBLE = {\n    "dense_29dof": (),\n}' in global_backend
    assert "1502: dict(" in global_backend
    # the backend checks the variant the reader derives from the export against its layout table
    assert global_backend.count(f'variant="{holosoma_contract.GLOBAL_VARIANT}"') == 2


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


def test_expected_rows_are_consistent() -> None:
    expected = _json("expected.json")
    contract = _json("contract.json")
    per_category = contract["test_split"]["per_category"]
    for label, row in expected["rows"].items():
        groups = row["groups"]
        assert set(groups) == set(aggregate.GROUPS), label
        for name, cell in groups.items():
            assert cell["total"] == (2500 if name == "Overall" else per_category[name]), (label, name)
            assert math.isclose(100 * cell["success_count"] / cell["total"], cell["succ_pct"], rel_tol=1e-12)
        assert sum(groups[c]["success_count"] for c in aggregate.CATEGORIES) == groups["Overall"]["success_count"]
    assert round(expected["rows"]["holosoma_local"]["groups"]["Overall"]["succ_pct"], 1) == 90.3
    assert expected["rows"]["holosoma_local"]["groups"]["Overall"]["success_count"] == 2257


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
    assert set(checks) == {"sonic_v1_1"}
    assert contract["harness_validity_control"]["policy"] in checks
    assert {spec["published_row"] for spec in checks.values()} <= set(contract["published_rows"])
    tolerances = {name: spec["tolerance"]["succ_pct"] for name, spec in checks.items()}
    assert tolerances == {"sonic_v1_1": 0.3}
    for label in checks:
        measured = expected["rows"][label]["groups"]
        passed, notes = aggregate.check_published(measured, contract, label)
        assert passed, (label, notes)
        verdict, _ = aggregate.compare(measured, measured, expected)
        assert verdict == "exact"
