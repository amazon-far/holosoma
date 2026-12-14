"""The verdict rule of the kit's scorers (``motiondecode/score.py`` and ``humantracker/aggregate.py``).

A measured row is ``exact`` when every value matches the expected one to a relative ``exact_rel_tol`` (absolute near
zero), ``table`` when every value matches to its printed precision, and ``differs`` otherwise. It needs only the
standard library, so both scorers also run as plain scripts.
"""

from __future__ import annotations

import math
from collections.abc import Iterable


def close(got: float, want: float, rel: float) -> bool:
    return math.isclose(got, want, rel_tol=rel, abs_tol=rel)


def compare_cells(cells: Iterable[tuple[str, float, float, float]], rel: float) -> tuple[str, list[str]]:
    """``(verdict, differences)`` over ``(name, measured, expected, printed precision)`` cells."""
    exact, table, notes = True, True, []
    for name, got, want, precision in cells:
        exact &= close(got, want, rel)
        if abs(got - want) > precision + 1e-12:
            table = False
            notes.append(f"{name}: {got:.4f} vs {want:.4f}")
    return ("exact" if exact else "table" if table else "differs"), notes


def verdict_text(result: tuple[str, list[str]] | None) -> tuple[str, bool]:
    """The report text of a ``compare`` result (``None``: the row is not in expected.json) and whether it passes."""
    if result is None:
        return "not in expected.json", True
    verdict, notes = result
    return verdict + (" (" + "; ".join(notes[:4]) + ")" if notes else ""), verdict in ("exact", "table")
