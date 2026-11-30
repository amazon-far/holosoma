"""HumanTracker board: per-family and overall rows on the full 2,500-clip test split, checked against the report.

    python -m holosoma_tracker.eval.humantracker.aggregate <results dir> [--check] [--json out.json]

Reads the harness's per-trajectory result JSONs (``<label>.json`` from ``run_holosoma_benchmark.py``) and
re-aggregates them with the harness's own summary rules, per motion family (Daily, HighlyDynamic, Interaction, Ground)
and overall: Succ = valid clips whose rollout reaches the clip's end (``length_ratio >= 1``) / all clips, MPJPE = joint
position error weighted by clip frames over valid clips, HumanScore = 100 x score weighted by scored frames. A clip is
valid when its ``joint_pos_mae`` is finite and its simulation stayed finite (the harness writes a non-finite error as
``null``); an invalid clip counts in the total, and so against Succ, but not in MPJPE or HumanScore.

A label listed in ``expected.json`` is compared with the report's row (``exact`` to ``exact_rel_tol``, ``table`` to the
printed precision). A label listed in ``published_checks`` of ``contract.json`` is also compared with the benchmark's
published row for it, per family within that check's tolerance (``sonic_v1_1``, the harness validity control).
``--check`` exits non-zero unless every compared row passes.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

KIT_DIR = Path(__file__).resolve().parent
CONTRACT_PATH = KIT_DIR / "contract.json"
EXPECTED_PATH = KIT_DIR / "expected.json"
CATEGORIES = ("Daily", "HighlyDynamic", "Interaction", "Ground")
GROUPS = (*CATEGORIES, "Overall")
CELLS = ("succ_pct", "mpjpe_rad", "humanscore")

Row = dict[str, Any]
Summary = dict[str, Any]


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def valid_rows(rows: Sequence[Row]) -> list[Row]:
    return [row for row in rows if _finite(row.get("joint_pos_mae")) and row.get("nonfinite_frame") is None]


def summarize(rows: Sequence[Row]) -> Summary:
    """Succ (%), MPJPE (rad) and HumanScore (0-100) over ``rows``; only the counts when no clip is valid."""
    valid = valid_rows(rows)
    if not rows or not valid:
        return {"total": len(rows), "valid": len(valid)}
    success = sum(1 for row in valid if _finite(row.get("length_ratio")) and row["length_ratio"] >= 1.0)
    frames = sum(int(row["total_frames"]) for row in valid)
    scored = [row for row in valid if _finite(row.get("score")) and row.get("score_frames")]
    score_frames = sum(int(row["score_frames"]) for row in scored)
    humanscore = None
    if scored:
        humanscore = 100.0 * sum(float(row["score"]) * int(row["score_frames"]) for row in scored) / score_frames
    return {
        "total": len(rows),
        "valid": len(valid),
        "success_count": success,
        "succ_pct": 100.0 * success / len(rows),
        "mpjpe_rad": sum(float(row["joint_pos_mae"]) * int(row["total_frames"]) for row in valid) / frames,
        "humanscore": humanscore,
    }


def board(rows: Sequence[Row]) -> dict[str, Summary]:
    out = {category: summarize([row for row in rows if row["category"] == category]) for category in CATEGORIES}
    out["Overall"] = summarize(rows)
    return out


def load_rows(path: Path, expected: int) -> list[Row]:
    """The per-trajectory rows of one result JSON; the run must cover the whole split."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get("per_trajectory") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        raise ValueError(f"{path}: no per_trajectory list")
    if len(rows) != expected:
        raise ValueError(f"{path}: {len(rows)} trajectories, expected {expected}")
    return rows


def _close(got: float, want: float, rel: float) -> bool:
    return math.isclose(got, want, rel_tol=rel, abs_tol=rel)


def compare(
    measured: Mapping[str, Summary], expected: Mapping[str, Summary], spec: Mapping[str, Any]
) -> tuple[str, list[str]]:
    """``(verdict, differences)`` against an expected row; verdict is ``exact``, ``table`` or ``differs``."""
    precision, rel = spec["table_precision"], float(spec["exact_rel_tol"])
    exact, table, notes = True, True, []
    for group, want in expected.items():
        got = measured.get(group, {})
        for key in CELLS:
            if got.get(key) is None:
                return "differs", [f"{group}: no {key}"]
            exact &= _close(got[key], want[key], rel)
            if abs(got[key] - want[key]) > float(precision[key]) + 1e-12:
                table = False
                notes.append(f"{group} {key}: {got[key]:.4f} vs {want[key]:.4f}")
    return ("exact" if exact else "table" if table else "differs"), notes


def check_published(measured: Mapping[str, Summary], contract: Mapping[str, Any], label: str) -> tuple[bool, list[str]]:
    """``label`` against the benchmark's published per-family row (``published_checks`` of ``contract.json``)."""
    check = contract["published_checks"][label]
    published = contract["published_rows"][check["published_row"]]
    columns = contract["published_rows_columns"]
    ok, notes = True, []
    for group, values in published.items():
        for key, want in zip(columns, values, strict=True):
            got = measured[group][key]
            if abs(got - want) > float(check["tolerance"][key]) + 1e-12:
                ok = False
                notes.append(f"{group} {key}: {got:.3f} vs published {want}")
    return ok, notes


def _cells(summary: Summary) -> str:
    if summary.get("succ_pct") is None:
        return "--"
    hs = summary.get("humanscore")
    return f"{summary['succ_pct']:5.1f} {summary['mpjpe_rad']:.3f} {'--' if hs is None else f'{hs:5.1f}'}"


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path, help="directory holding <label>.json result files")
    parser.add_argument("--labels", nargs="*", help="labels to aggregate (default: every <label>.json)")
    parser.add_argument("--expected", type=Path, default=EXPECTED_PATH)
    parser.add_argument("--contract", type=Path, default=CONTRACT_PATH)
    parser.add_argument("--json", type=Path, help="write the measured board here")
    parser.add_argument("--check", action="store_true", help="exit non-zero unless every compared row matches")
    args = parser.parse_args(argv)
    contract = json.loads(args.contract.read_text(encoding="utf-8"))
    spec = json.loads(args.expected.read_text(encoding="utf-8"))
    count = int(contract["test_split"]["count"])
    labels = args.labels or sorted(
        path.stem for path in args.results.glob("*.json") if not path.stem.endswith("_SUCCESS")
    )
    print(f"{'label':24s} | " + " | ".join(f"{g} succ MPJPE HS" for g in GROUPS) + " | vs report")
    measured_all, ok = {}, True
    for label in labels:
        measured = board(load_rows(args.results / f"{label}.json", count))
        measured_all[label] = measured
        verdict = "not in expected.json"
        if label in spec["rows"]:
            verdict, notes = compare(measured, spec["rows"][label]["groups"], spec)
            ok &= verdict in ("exact", "table")
            if notes:
                verdict += " (" + "; ".join(notes[:4]) + ")"
        if label in contract["published_checks"]:
            passed, notes = check_published(measured, contract, label)
            ok &= passed
            row = contract["published_checks"][label]["published_row"]
            verdict += f"; published {row} " + ("reproduced" if passed else "NOT reproduced: " + "; ".join(notes))
        print(f"{label:24s} | " + " | ".join(_cells(measured[g]) for g in GROUPS) + f" | {verdict}")
    if args.json is not None:
        args.json.write_text(json.dumps(measured_all, indent=1) + "\n", encoding="utf-8")
    if args.check and not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
