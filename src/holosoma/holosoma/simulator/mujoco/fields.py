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
    """Expand MuJoCo model fields per environment on the Warp backend.

    No-op on ClassicBackend or for an empty list.

    Parameters
    ----------
    simulator : MuJoCo
        The MuJoCo simulator instance.
    field_names : list[str]
        MuJoCo model field names, e.g. ``body_mass`` or ``geom_friction``.
    """
    if not field_names:
        return

    if simulator.simulator_config.mujoco_backend != MujocoBackend.WARP:
        return

    backend = cast("WarpBackend", simulator.backend)

    logger.info(f"Preparing {len(field_names)} fields for per-environment operations")

    from holosoma.simulator.mujoco.backends.randomization import expand_model_fields

    expand_model_fields(backend.mjw_model, nworld=simulator.num_envs, fields_to_expand=field_names)
    backend.warp_model_bridge.clear_cache()

    logger.info("Field expansion complete")
