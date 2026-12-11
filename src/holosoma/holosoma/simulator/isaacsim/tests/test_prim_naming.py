"""Unit tests for prim-path -> collision-free body name derivation (no pxr, no isaaclab).

``distinguishing_names`` pins the contract every multi-body USD scene file relies on:

- a FLAT file (all bodies siblings under one root) reduces to bare leaf names, as in the shipped
  multibody.usda;
- bodies that share a leaf under different parents stay distinct by keeping the distinguishing
  hierarchy tail joined with ``_``;
- a genuine post-join collision fails loud rather than silently shadowing a body.
"""

from __future__ import annotations

import pytest

from holosoma.simulator.isaacsim.prim_naming import distinguishing_names

# Pure string logic (no pxr/isaaclab); runs in the no_sim CPU job, not the isaacsim job.
pytestmark = pytest.mark.no_sim


@pytest.mark.parametrize(
    ("paths", "expected"),
    [
        # Siblings under one root, as in multibody.usda: the root is trimmed, the leaves remain.
        pytest.param(
            ["/multibody/free_box", "/multibody/static_post"],
            {"/multibody/free_box": "free_box", "/multibody/static_post": "static_post"},
            id="flat",
        ),
        # The common-prefix cap leaves >=1 trailing segment, so a lone body keeps its leaf.
        pytest.param(["/world/foo/box"], {"/world/foo/box": "box"}, id="single-body"),
        # Same leaf under different parents: the distinguishing parent is kept.
        pytest.param(
            ["/world/foo/A/box", "/world/foo/B/box"],
            {"/world/foo/A/box": "A_box", "/world/foo/B/box": "B_box"},
            id="colliding-leaves",
        ),
        # Trimming stops at the first differing segment; shared segments after it are kept.
        pytest.param(
            ["/r/A/x/box", "/r/B/x/box"],
            {"/r/A/x/box": "A_x_box", "/r/B/x/box": "B_x_box"},
            id="only-common-prefix",
        ),
    ],
)
def test_distinguishing_names(paths: list[str], expected: dict[str, str]) -> None:
    assert distinguishing_names(paths) == expected


def test_mixed_depths_leave_each_a_leaf() -> None:
    # A path that is a prefix of another must still keep a trailing segment for itself; the cap
    # (min length - 1) guarantees it.
    names = distinguishing_names(["/r/a", "/r/a/b"])
    assert names["/r/a"] and names["/r/a/b"]
    assert names["/r/a"] != names["/r/a/b"]


def test_post_join_collision_fails_loud() -> None:
    # Pathological names where the '_' join is ambiguous: after trimming the common '/root', the
    # tails [a, b_c] and [a_b, c] both join to 'a_b_c'. Surface loudly rather than silently
    # shadow one body.
    with pytest.raises(ValueError, match="(?i)collide|reduce"):
        distinguishing_names(["/root/a/b_c", "/root/a_b/c"])
