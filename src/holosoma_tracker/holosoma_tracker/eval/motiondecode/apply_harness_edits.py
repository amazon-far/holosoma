"""Apply our changes to a checkout of the MotionDecode harness (``sim2real_7fb055e_edits.json``).

The edits file carries only our own text. Each edit of an upstream file replaces a range of lines, given by number, with
our lines; a new file is our text in full. Every target file is checked by sha256 before and after, so the edits apply
only to the pinned base and reproduce exactly the patched harness.

    python3 apply_harness_edits.py <edits.json> <harness root>            apply (or report "already applied")
    python3 apply_harness_edits.py <edits.json> <harness root> --check    exit 0 only if already applied

Exit status: 0 when the tree ends up patched (with --check: is patched), 1 otherwise.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

FORMAT = "holosoma-line-edits-v1"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _split(data: bytes) -> tuple[list[str], bool]:
    text = data.decode("utf-8")
    lines = text.split("\n")
    if lines[-1] == "":
        return lines[:-1], True
    return lines, False


def _join(lines: list[str], final_newline: bool) -> bytes:
    return ("\n".join(lines) + ("\n" if final_newline and lines else "")).encode("utf-8")


def edited(spec: dict[str, Any], base: bytes | None) -> bytes:
    """The file ``spec`` produces from ``base`` (``None`` for a new file)."""
    if spec.get("new"):
        return _join(list(spec["lines"]), spec.get("final_newline", True))
    assert base is not None
    lines, final_newline = _split(base)
    for op in sorted(spec["ops"], key=lambda o: o["at"], reverse=True):
        start = op["at"] - 1
        if not 0 <= start <= len(lines) or start + op["delete"] > len(lines):
            raise ValueError(f"edit at line {op['at']} (delete {op['delete']}) is outside a {len(lines)}-line file")
        lines[start : start + op["delete"]] = list(op["insert"])
    return _join(lines, spec.get("final_newline", final_newline))


def state(edits: dict[str, Any], root: Path) -> dict[str, str]:
    """Per file: "base", "patched", or "mismatch"."""
    out = {}
    for rel, spec in edits["files"].items():
        path = root / rel
        if not path.exists():
            out[rel] = "base" if spec.get("new") else "mismatch"
            continue
        got = _sha256(path.read_bytes())
        if got == spec["sha256_after"]:
            out[rel] = "patched"
        elif not spec.get("new") and got == spec["sha256_before"]:
            out[rel] = "base"
        else:
            out[rel] = "mismatch"
    return out


def apply(edits: dict[str, Any], root: Path) -> None:
    for rel, spec in edits["files"].items():
        path = root / rel
        data = edited(spec, None if spec.get("new") else path.read_bytes())
        if _sha256(data) != spec["sha256_after"]:
            raise ValueError(f"{rel}: the edited file does not match its pinned sha256")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("edits", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--check", action="store_true", help="exit 0 only if the edits are already applied")
    args = parser.parse_args(argv)
    edits = json.loads(args.edits.read_text(encoding="utf-8"))
    if edits.get("format") != FORMAT:
        print(f"[FAIL] {args.edits}: format {edits.get('format')!r}, expected {FORMAT!r}", file=sys.stderr)
        return 1
    states = state(edits, args.root)
    if args.check:
        return 0 if set(states.values()) == {"patched"} else 1
    mismatched = sorted(rel for rel, s in states.items() if s == "mismatch")
    kinds = set(states.values())
    if mismatched or len(kinds) > 1:
        for rel in mismatched or sorted(states):
            print(f"[FAIL] {rel}: {states[rel]}", file=sys.stderr)
        print("[FAIL] the harness tree is neither the pinned base nor the patched harness", file=sys.stderr)
        return 1
    if kinds == {"patched"}:
        print("    already applied")
        return 0
    apply(edits, args.root)
    print(f"    applied {len(states)} files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
