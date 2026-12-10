"""MotionDecode board: clip means of the per-clip scores, MD-168, and the comparison with the published rows.

    python -m holosoma_tracker.eval.motiondecode.score <results dir> [--check] [--json out.json]

``<results dir>`` holds ``md_<split>/md_metrics_mdonly.csv`` for each split, as ``run_md.sh`` writes them (the harness
scorer with ``WBT_MD_ORI_TERMINATION=0``: failure = pelvis-height error above 0.30 m). Rows are grouped by the policy
label (the ``trajectories/<label>/`` component of each clip's path). Per split, every value is the unweighted mean over
its clips: body and wrist position error (mm), success (% of clips that never fail), and, on Locomotion only, the
endpoint root error (m). MD-168 is the clip-weighted mean over Locomotion-80, Manipulation-48 and Dance-40.

A label listed in ``expected.json`` is compared with the published row: ``exact`` when every value matches to
``exact_rel_tol``, ``table`` when every value matches to the printed precision of the report's table. ``--check``
exits non-zero unless every compared row is ``exact`` or ``table``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

EXPECTED_PATH = Path(__file__).with_name("expected.json")
SPLITS = ("md_locomotion", "md_manipulation", "md_ground", "md_dance")
MD168_SPLITS = ("md_locomotion", "md_manipulation", "md_dance")
CSV_NAME = "md_metrics_mdonly.csv"
CELLS = ("body_mm", "wrist_mm", "root_m", "succ_pct")

Stats = dict[str, float]


def _number(value: str) -> float:
    text = str(value).strip()
    if text in ("True", "False"):
        return float(text == "True")
    return float(text)


def policy_label(path: str) -> str:
    """The policy label of a trajectory path (``.../trajectories/<label>/seed_0/<clip>.npz``)."""
    _, separator, rest = path.partition("/trajectories/")
    if not separator:
        raise ValueError(f"not a harness trajectory path: {path}")
    return rest.split("/", 1)[0]


def read_split(path: Path) -> dict[str, list[dict[str, str]]]:
    """Per-clip rows of one split's CSV, grouped by policy label."""
    grouped: dict[str, list[dict[str, str]]] = {}
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            grouped.setdefault(policy_label(row["path"]), []).append(row)
    return grouped


def split_stats(rows: Sequence[Mapping[str, str]]) -> Stats:
    """Clip means of one policy on one split."""
    n = len(rows)
    if n == 0:
        raise ValueError("no clips")

    def mean(key: str) -> float:
        return math.fsum(_number(row[key]) for row in rows) / n

    return {
        "n": float(n),
        "body_mm": 1000.0 * mean("local_body_tracking_error"),
        "wrist_mm": 1000.0 * mean("wrist_tracking_error"),
        "root_m": mean("root_final_error_norm"),
        "succ_pct": 100.0 * (1.0 - mean("terminated")),
        "body_ori_rad": mean("local_body_orientation_error"),
        "wrist_ori_rad": mean("wrist_orientation_error"),
        "return": mean("normalized_tracking_return"),
        "progress_pct": 100.0 * mean("progress"),
    }


def md168(splits: Mapping[str, Stats]) -> Stats | None:
    """Clip-weighted mean over Locomotion-80, Manipulation-48 and Dance-40, or None when a split is missing."""
    if not all(name in splits for name in MD168_SPLITS):
        return None
    total = sum(splits[name]["n"] for name in MD168_SPLITS)
    out = {"n": total}
    for key in ("body_mm", "wrist_mm", "succ_pct", "body_ori_rad", "wrist_ori_rad", "return", "progress_pct"):
        out[key] = math.fsum(splits[name][key] * splits[name]["n"] for name in MD168_SPLITS) / total
    return out


def board(results: Path) -> dict[str, dict[str, Any]]:
    """``{label: {"suites": {split: stats}, "md168": stats}}`` for every label found under ``results``."""
    out: dict[str, dict[str, Any]] = {}
    for split in SPLITS:
        path = results / split / CSV_NAME
        if not path.is_file():
            continue
        for label, rows in read_split(path).items():
            out.setdefault(label, {"suites": {}})["suites"][split] = split_stats(rows)
    for entry in out.values():
        entry["md168"] = md168(entry["suites"])
    return out


def _close(got: float, want: float, rel: float) -> bool:
    return math.isclose(got, want, rel_tol=rel, abs_tol=rel)


def compare(measured: Mapping[str, Any], expected: Mapping[str, Any], spec: Mapping[str, Any]) -> tuple[str, list[str]]:
    """``(verdict, differences)``; verdict is ``exact``, ``table``, ``differs`` or ``incomplete``."""
    precision = spec["table_precision"]
    rel = float(spec["exact_rel_tol"])
    exact, table, notes = True, True, []
    for split, want in expected["suites"].items():
        got = measured["suites"].get(split)
        if got is None or int(got["n"]) != int(want["n"]):
            return "incomplete", [f"{split}: {0 if got is None else int(got['n'])} of {want['n']} clips"]
        for key in CELLS:
            if key not in want:
                continue
            tol = float(precision.get(split, {}).get(key, precision[key]))
            exact &= _close(got[key], want[key], rel)
            if abs(got[key] - want[key]) > tol + 1e-12:
                table = False
                notes.append(f"{split} {key}: {got[key]:.4f} vs {want[key]:.4f}")
    return ("exact" if exact else "table" if table else "differs"), notes


def _cell(stats: Mapping[str, float] | None, keys: Sequence[str]) -> str:
    if stats is None:
        return "--"
    parts = []
    for key in keys:
        value = stats[key]
        parts.append(f"{value:.3f}" if key == "root_m" else f"{value:.2f}" if key.endswith("_mm") else f"{value:.1f}")
    return " / ".join(parts)


def report(measured: Mapping[str, Any], spec: Mapping[str, Any]) -> tuple[list[str], bool]:
    lines, ok = [], True
    for label in sorted(measured):
        entry = measured[label]
        suites = entry["suites"]
        cells = [
            _cell(suites.get("md_locomotion"), ("body_mm", "wrist_mm", "root_m", "succ_pct")),
            _cell(suites.get("md_manipulation"), ("body_mm", "wrist_mm", "succ_pct")),
            _cell(suites.get("md_ground"), ("body_mm", "wrist_mm", "succ_pct")),
            _cell(suites.get("md_dance"), ("body_mm", "wrist_mm", "succ_pct")),
            _cell(entry["md168"], ("body_mm", "wrist_mm", "succ_pct")),
        ]
        verdict = "not in expected.json"
        if label in spec["rows"]:
            verdict, notes = compare(entry, spec["rows"][label], spec)
            ok &= verdict in ("exact", "table")
            if notes:
                verdict += " (" + "; ".join(notes[:4]) + ")"
        lines.append(f"{label:24s} | " + " | ".join(cells) + f" | {verdict}")
    return lines, ok


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path, help="directory with md_<split>/md_metrics_mdonly.csv")
    parser.add_argument("--expected", type=Path, default=EXPECTED_PATH)
    parser.add_argument("--json", type=Path, help="write the measured board here")
    parser.add_argument("--check", action="store_true", help="exit non-zero unless every compared row matches")
    args = parser.parse_args(argv)
    spec = json.loads(args.expected.read_text(encoding="utf-8"))
    measured = board(args.results)
    print(
        "label                    | Loco body / wrist / root / succ | Manip body / wrist / succ | "
        "Ground body / wrist / succ | Dance body / wrist / succ | MD-168 body / wrist / succ | vs published"
    )
    lines, ok = report(measured, spec)
    print("\n".join(lines))
    control = measured.get("sonic_release")
    if control is not None:
        pins = spec["controls"]["sonic_release_md_body_mm"]
        drift = {s: control["suites"][s]["body_mm"] - v for s, v in pins.items() if s in control["suites"]}
        print("SONIC release control (body mm vs pin): " + ", ".join(f"{s} {d:+.2e}" for s, d in drift.items()))
    if args.json is not None:
        args.json.write_text(json.dumps(measured, indent=1) + "\n", encoding="utf-8")
    if args.check and not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
