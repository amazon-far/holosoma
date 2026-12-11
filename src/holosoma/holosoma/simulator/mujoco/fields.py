"""Field preparation utilities for MuJoCo per-environment operations.

This module provides decorators and utilities for declaring and preparing MuJoCo
fields that need per-environment expansion (e.g., body_mass, geom_friction).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

from loguru import logger

from holosoma.config_types.simulator import MujocoBackend
from holosoma.simulator.shared.field_decorators import MUJOCO_FIELD_ATTR

if TYPE_CHECKING:
    from holosoma.simulator.mujoco.backends.warp_backend import WarpBackend
    from holosoma.simulator.mujoco.mujoco import MuJoCo


def collect_required_fields(*managers: Any) -> list[str]:
    """Collect the MuJoCo field names required by the managers' configured setup terms.

    Parameters
    ----------
    *managers : Any
        Manager instances to scan; each needs a ``_setup_funcs`` mapping. ``None`` is skipped.

    Returns
    -------
    list[str]
        Unique field names from functions decorated with ``@mujoco_required_field``.
    """
    fields = set()

    for manager in managers:
        if manager is None:
            continue

        if hasattr(manager, "_setup_funcs"):
            for func in manager._setup_funcs.values():
                if hasattr(func, MUJOCO_FIELD_ATTR):
                    fields.add(getattr(func, MUJOCO_FIELD_ATTR))

    return list(fields)


def prepare_manager_fields(simulator: MuJoCo, **managers: Any) -> None:
    """Prepare every field the given managers' configured terms require.

    Parameters
    ----------
    simulator : MuJoCo
        The MuJoCo simulator instance.
    **managers : Any
        Manager instances to scan, e.g. ``randomization_manager=...``.
    """
    fields = collect_required_fields(*managers.values())
    if fields:
        logger.info(f"Discovered {len(fields)} required fields from managers: {fields}")
        prepare_fields(simulator, fields)
    else:
        logger.info("Discovered ZERO MuJoCo fields required by managers")


def prepare_fields(simulator: MuJoCo, field_names: list[str]) -> None:
    """Check that the requested model fields are expanded per environment on the Warp backend.

    The Warp step graph is captured with the fields expanded in ``WarpBackend.__init__``; a field
    expanded later would be written to an array the graph never reads. No-op on ClassicBackend,
    with one environment, or for an empty list.

    Parameters
    ----------
    simulator : MuJoCo
        The MuJoCo simulator instance.
    field_names : list[str]
        MuJoCo model field names, e.g. ``body_mass`` or ``geom_friction``.

    Raises
    ------
    ValueError
        If a field was not expanded before graph capture.
    """
    if not field_names:
        return

    if simulator.simulator_config.mujoco_backend != MujocoBackend.WARP or simulator.num_envs <= 1:
        return

    backend = cast("WarpBackend", simulator.backend)
    expanded: set[str] = getattr(backend.mjw_model, "_expanded_fields", set())
    missing = sorted(set(field_names) - expanded)
    if missing:
        raise ValueError(
            f"MuJoCo Warp fields {missing} are not expanded per environment, so writes to them would not "
            "reach the captured step graph. Add them to _PER_WORLD_FIELDS in "
            "holosoma/simulator/mujoco/backends/warp_backend.py. "
            f"Expanded fields: {sorted(expanded)}"
        )
