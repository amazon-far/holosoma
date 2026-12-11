"""Apply a USD physics API before modifying its properties.

IsaacLab's ``schemas.modify_*_properties`` silently does nothing when the API is absent from the prim
subtree (e.g. office props that author only ``CollisionAPI``); :func:`ensure_api_and_modify` applies it first.
"""

from __future__ import annotations

from typing import Any, Callable

import isaacsim.core.utils.stage as stage_utils
import omni.log
from pxr import Usd


def has_api_in_subtree(prim_path: str, api_class: type[Any], stage: Usd.Stage | None = None) -> bool:
    """Whether ``api_class`` is applied to the prim at ``prim_path`` or any of its descendants.

    ``stage`` defaults to the current stage. An invalid ``prim_path`` returns False.
    """
    stage = stage or stage_utils.get_current_stage()
    root_prim = stage.GetPrimAtPath(prim_path)
    if not root_prim.IsValid():
        return False
    return any(prim.HasAPI(api_class) for prim in Usd.PrimRange(root_prim))


def ensure_api_and_modify(
    prim_path: str,
    cfg: Any,
    api_class: type[Any],
    modify_func: Callable[[str, Any, Usd.Stage], bool],
    stage: Usd.Stage | None = None,
) -> bool:
    """Ensure a USD API exists before modifying its properties.

    This function checks if the specified API exists anywhere in the prim subtree.
    If not found, it applies the API to the root prim first, then calls the modify function.
    This ensures that property modification functions always have the required APIs available.

    Parameters
    ----------
    prim_path : str
        Path to the prim to modify.
    cfg : Any
        Configuration object containing the properties to set.
    api_class : Type
        The USD API class to ensure exists (e.g., UsdPhysics.RigidBodyAPI).
    modify_func : Callable[[str, Any, Usd.Stage], bool]
        The function to call to modify properties (e.g., schemas.modify_rigid_body_properties).
    stage : Usd.Stage, optional
        USD stage to use. Defaults to current stage if not provided.

    Returns
    -------
    bool
        True if properties were successfully modified, False otherwise.
    """
    stage = stage or stage_utils.get_current_stage()

    if not has_api_in_subtree(prim_path, api_class, stage):
        prim = stage.GetPrimAtPath(prim_path)
        if prim and prim.IsValid():
            api_class.Apply(prim)
            omni.log.info(f"Applied {api_class.__name__} to prim '{prim_path}' before setting properties")
        else:
            omni.log.error(f"Invalid prim at path '{prim_path}', cannot apply {api_class.__name__}")
            return False
    else:
        omni.log.verbose(f"{api_class.__name__} already exists in subtree of {prim_path}")

    return modify_func(prim_path, cfg, stage)
