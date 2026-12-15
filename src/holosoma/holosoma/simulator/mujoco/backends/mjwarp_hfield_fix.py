"""Disable MJWarp's heightfield witness correction, which returns metre-deep contacts on large fields.

For a convex geom against a heightfield prism, mujoco_warp's ``_inflate`` and ``_epa_witness``
(``mujoco_warp/_src/collision_gjk.py``) discard the GJK/EPA distance and re-measure it vertically
onto the prism top. Two defects make that re-measure unsafe:

- It computes affine coordinates from products of absolute float32 heightfield-frame coordinates.
  The witness point therefore drifts with distance from the heightfield centre, by metres at the
  ~80 m that holosoma's default 160 x 240 m rough field reaches.
- It passes a position to ``support()`` as if it were a direction, which costs capsules and boxes
  0.1-0.2 m of depth even at the centre.

The solver turns one such contact into a non-finite ``qacc``. MuJoCo C has no such branch; skipping
it keeps the GJK/EPA result and matches MuJoCo C. Both functions read ``geomtype1`` only for this
heightfield test, so the wrappers pass ``-1`` instead of ``GeomType.HFIELD`` and nothing else
changes. This workaround is upstream issue https://github.com/google-deepmind/mujoco_warp/issues/2120.

Remove this module once mujoco_warp ships the heightfield collision refactor that deletes these
branches. Any mujoco_warp version not in ``_CHECKED_VERSIONS`` raises, so a bump forces a re-check.
"""

from __future__ import annotations

import mujoco_warp
import warp as wp
from loguru import logger
from mujoco_warp._src import collision_gjk

# Versions whose collision_gjk.py was read: same signatures, geomtype1 used only by the hfield test.
# 3.10 is the legacy pin (MUJOCO_LEGACY_WARP_COMMIT), 4.1 the current one (scripts/versions.sh).
_CHECKED_VERSIONS = ("3.10.", "4.1.")

_inflate = collision_gjk._inflate
_epa_witness = collision_gjk._epa_witness


@wp.func
def _inflate_without_hfield_witness(
    result: collision_gjk.GJKResult,
    geom1: collision_gjk.Geom,
    geom2: collision_gjk.Geom,
    geomtype1: int,
    geomtype2: int,
    margin1: float,
    margin2: float,
) -> tuple[float, wp.vec3, wp.vec3]:
    return _inflate(result, geom1, geom2, (-1), geomtype2, margin1, margin2)  # type: ignore[no-any-return]


@wp.func
def _epa_witness_without_hfield_witness(
    pt: collision_gjk.Polytope,
    geom1: collision_gjk.Geom,
    geom2: collision_gjk.Geom,
    geomtype1: int,
    geomtype2: int,
    face_idx: int,
) -> tuple[wp.vec3, wp.vec3, float]:
    return _epa_witness(pt, geom1, geom2, (-1), geomtype2, face_idx)  # type: ignore[no-any-return]


def install(version: str | None = None) -> None:
    """Swap the wrappers in; idempotent.

    Warp resolves ``@wp.func`` callees when it first loads a kernel's module, so a heightfield
    collision kernel already launched in this process keeps the stock functions. Call this before
    the first MJWarp step on a heightfield; ``WarpBackend`` calls it before ``put_model``.
    """
    version = mujoco_warp.__version__ if version is None else version
    if not version.startswith(_CHECKED_VERSIONS):
        raise RuntimeError(
            f"mujoco_warp {version}: the heightfield witness workaround (mujoco_warp#2120) was checked only "
            f"against {', '.join(v + 'x' for v in _CHECKED_VERSIONS)}; re-check collision_gjk._inflate and "
            "_epa_witness, then update or remove holosoma/simulator/mujoco/backends/mjwarp_hfield_fix.py"
        )
    if collision_gjk._inflate is _inflate_without_hfield_witness:
        return
    collision_gjk._inflate = _inflate_without_hfield_witness
    collision_gjk._epa_witness = _epa_witness_without_hfield_witness
    logger.info(f"mujoco_warp {version}: heightfield witness correction disabled (mujoco_warp#2120)")


def installed() -> bool:
    return (
        collision_gjk._inflate is _inflate_without_hfield_witness
        and collision_gjk._epa_witness is _epa_witness_without_hfield_witness
    )
