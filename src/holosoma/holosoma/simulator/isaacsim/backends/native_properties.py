"""Lab 3 schema overrides after normal spawning and before scene replication."""

from __future__ import annotations

import copy
from functools import partial, update_wrapper
from typing import Any

from dataclasses import asdict
from holosoma.config_types.scene import PhysicsConfig


def physics_settings(physics: PhysicsConfig | None, backend: Any) -> dict[str, list[Any]]:
    """Translate object/robot ``PhysicsConfig`` into Lab 3 schema fragment lists.

    The spawn wrapper applies these before cloning. Common mass/material/PhysX
    settings use the ordinary spawner; these fragments add Newton contact and
    mesh controls without changing unspecified asset properties.
    """
    if physics is None or not backend.uses_newton:
        return {}
    from isaaclab.sim.spawners.materials import UsdPhysicsRigidBodyMaterialCfg

    result: dict[str, list[Any]] = {}
    from isaaclab_newton.sim.schemas import (
        MujocoCollisionCfg,
        NewtonCollisionCfg,
        NewtonMeshCollisionCfg,
        NewtonSDFCollisionCfg,
    )
    from isaaclab_newton.sim.spawners.materials import NewtonMaterialCfg

    mj = physics.mujoco
    if mj is not None:
        unsupported = {name for name in ("contype", "conaffinity") if getattr(mj, name) is not None} | set(mj.extra)
        if unsupported:
            raise ValueError("physics.mujoco: Newton USD importer does not expose: " + ", ".join(sorted(unsupported)))
        collision = {
            name: tuple(value) if isinstance(value, list) else value
            for name in ("condim", "priority", "solimp", "solmix", "solref")
            if (value := getattr(mj, name)) is not None
        }
        if collision:
            result.setdefault("collision_props", []).append(MujocoCollisionCfg(**collision))
        if mj.margin is not None or mj.gap is not None:
            result.setdefault("collision_props", []).append(
                NewtonCollisionCfg(contact_margin=mj.margin, contact_gap=mj.gap)
            )
        if mj.friction is not None:
            sliding, torsional, rolling = mj.friction
            result.setdefault("physics_material", []).extend(
                [
                    UsdPhysicsRigidBodyMaterialCfg(static_friction=sliding, dynamic_friction=sliding),
                    NewtonMaterialCfg(torsional_friction=torsional, rolling_friction=rolling),
                ]
            )
    if physics.newton is not None:
        values = {name: value for name, value in asdict(physics.newton).items() if value is not None}
        contacts = {name: value for name, value in values.items() if name.startswith("contact_")}
        if contacts:
            result.setdefault("physics_material", []).append(NewtonMaterialCfg(**contacts))
        if "max_hull_vertices" in values:
            result["mesh_collision_props"] = [NewtonMeshCollisionCfg(max_hull_vertices=values["max_hull_vertices"])]
        sdf = {name: value for name, value in values.items() if name.startswith(("sdf_", "hydroelastic_"))}
        if sdf:
            result.setdefault("mesh_collision_props", []).append(NewtonSDFCollisionCfg(**sdf))
    return result


def author_robot_physics(anchor: str, asset: Any, backend: Any, *, stage: Any, material_defaults: Any) -> None:
    """Author robot-wide Newton contact properties before environment cloning."""
    settings = physics_settings(asset.link_physics, backend)
    author_properties(anchor, settings, stage=stage, material_defaults=material_defaults)


def wrap_spawn(cfg: Any, settings: dict[str, list[Any]], *, backend: Any, material_defaults: Any = None) -> Any:
    """Author Newton collider fragments after the asset spawns."""
    if not any(settings.values()):
        return cfg
    cfg.func = update_wrapper(
        partial(_spawn, original=cfg.func, settings=settings, backend=backend, material_defaults=material_defaults),
        _spawn,
    )
    return cfg


def _spawn(
    prim_path: str,
    cfg: Any,
    *args: Any,
    original: Any,
    settings: dict[str, list[Any]],
    backend: Any,
    material_defaults: Any,
    **kwargs: Any,
) -> Any:
    # The converter includes cfg.func in its cache key.
    spawn_cfg = copy.copy(cfg)
    spawn_cfg.func = original
    prim = original(prim_path, spawn_cfg, *args, **kwargs)
    author_properties(
        str(prim.GetPath()),
        settings,
        stage=backend.stage_utils.get_current_stage(),
        material_defaults=material_defaults,
    )
    return prim


def author_properties(
    anchor: str,
    settings: dict[str, list[Any]],
    *,
    stage: Any,
    material_defaults: Any = None,
) -> None:
    """Apply collision, mesh and material fragments to an asset's colliders."""
    if not any(settings.values()):
        return
    from isaaclab.sim import schemas
    from pxr import Usd, UsdGeom, UsdPhysics

    root = stage.GetPrimAtPath(anchor)
    instances = set()
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            ancestor = prim
            while ancestor and ancestor.GetPath().HasPrefix(root.GetPath()):
                if ancestor.IsInstance():
                    instances.add(str(ancestor.GetPath()))
                ancestor = ancestor.GetParent()
    for path in sorted(instances):
        stage.GetPrimAtPath(path).SetInstanceable(False)
    colliders = [prim for prim in Usd.PrimRange(root) if prim.HasAPI(UsdPhysics.CollisionAPI)]
    if not colliders:
        raise ValueError(f"Newton physics properties require colliders under {anchor!r}.")
    for family, writer, targets in (
        ("collision_props", schemas.apply_collision_properties, colliders),
        (
            "mesh_collision_props",
            schemas.apply_mesh_collision_properties,
            [p for p in colliders if p.IsA(UsdGeom.Mesh)],
        ),
    ):
        fragments = settings.get(family)
        if not fragments:
            continue
        if not targets:
            raise ValueError(f"physics.{family}: no editable targets under {anchor!r}.")
        for prim in targets:
            if not writer(str(prim.GetPath()), fragments, stage=stage):
                raise ValueError(f"physics.{family}: could not author {str(prim.GetPath())!r}.")
    if fragments := settings.get("physics_material"):
        _bind_materials(anchor, colliders, fragments, stage=stage, defaults=material_defaults)


def _bind_materials(anchor: str, colliders: list[Any], fragments: list[Any], *, stage: Any, defaults: Any) -> None:
    from isaaclab.sim.spawners.materials import spawn_physics_material
    from isaaclab.sim.utils import bind_physics_material
    from pxr import UsdShade

    for index, prim in enumerate(colliders):
        material_path = f"{anchor}/holosoma_native_material_{index}"
        bound, _relationship = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial(materialPurpose="physics")
        material = UsdShade.Material.Define(stage, material_path)
        if bound and str(bound.GetPath()) != material_path:
            material.GetPrim().GetReferences().AddInternalReference(bound.GetPath())
        if not bound and defaults is not None:
            spawn_physics_material(material_path, defaults, stage=stage)
        spawn_physics_material(material_path, fragments, stage=stage)
        bind_physics_material(str(prim.GetPath()), material_path, stage=stage)
