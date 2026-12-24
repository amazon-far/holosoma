# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.

"""Author and clone kinematic scene heightfields in USD."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
from pxr import Gf, Usd, UsdGeom, UsdPhysics, Vt

from holosoma.config_types.scene import HeightfieldConfig, PhysicsConfig
from holosoma.simulator.shared.heightfield import centered_heightfield_vertices, heightfield_mesh, sample_heightfield

if TYPE_CHECKING:
    from isaaclab.assets import RigidObject
    from trimesh import Trimesh


def _set_mesh_points(mesh: UsdGeom.Mesh, vertices: npt.NDArray[np.float32] | npt.NDArray[np.float64]) -> None:
    points = Vt.Vec3fArray.FromNumpy(np.asarray(vertices, dtype=np.float32))
    mesh.GetPointsAttr().Set(points)
    mesh.GetExtentAttr().Set(UsdGeom.PointBased.ComputeExtent(points))


def author_heightfield_mesh(
    stage: Usd.Stage,
    root_path: str,
    mesh_data: Trimesh,
    position: Sequence[float],
) -> str:
    """Author a rigid object's source prim and collider before cloning the environment."""
    root = UsdGeom.Xform.Define(stage, root_path)
    root.AddTranslateOp().Set(Gf.Vec3d(*position))
    root.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(1.0))
    mesh_path = f"{root_path}/mesh"
    mesh = UsdGeom.Mesh.Define(stage, mesh_path)
    _set_mesh_points(mesh, mesh_data.vertices)
    mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray(len(mesh_data.faces), 3))
    mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(np.asarray(mesh_data.faces, dtype=np.int32).flatten()))
    mesh.GetSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim()).CreateCollisionEnabledAttr(True)
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr(UsdPhysics.Tokens.none)
    return mesh_path


def build_heightfield(name: str, config: HeightfieldConfig, training_seed: int) -> RigidObject:
    import isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObject, RigidObjectCfg

    from holosoma.simulator.isaacsim.converters import (
        physics_to_collision_props,
        physics_to_mass_props,
        physics_to_rigid_body_props,
    )
    from holosoma.simulator.isaacsim.object_spawner import physics_material_cfg

    root_path = f"/World/envs/env_0/{name}"
    stage = sim_utils.get_current_stage()
    tile = heightfield_mesh(sample_heightfield(config, name, training_seed, 0), config.slope_threshold)
    mesh_path = author_heightfield_mesh(stage, root_path, tile, config.position)
    physics = config.physics
    if not config.visible:
        UsdGeom.Imageable(stage.GetPrimAtPath(root_path)).MakeInvisible()
    sim_utils.define_collision_properties(mesh_path, physics_to_collision_props(physics))
    sim_utils.define_rigid_body_properties(root_path, physics_to_rigid_body_props(physics, fixed=True))
    mass = physics_to_mass_props(physics)
    if mass is not None:
        sim_utils.define_mass_properties(root_path, mass)
    material = physics_material_cfg(physics or PhysicsConfig())
    if material is not None:
        material_path = f"{root_path}/physicsMaterial"
        material.func(material_path, material)
        sim_utils.bind_physics_material(mesh_path, material_path)
    sim_utils.activate_contact_sensors(root_path)
    return RigidObject(
        RigidObjectCfg(
            prim_path=f"/World/envs/env_.*/{name}",
            spawn=None,
            init_state=RigidObjectCfg.InitialStateCfg(pos=config.position, rot=(1.0, 0.0, 0.0, 0.0)),
        )
    )


def set_heightfield_variant(
    stage: Usd.Stage, env_path: str, name: str, config: HeightfieldConfig, training_seed: int, env_id: int
) -> None:
    """Override only vertex positions and bounds on an inherited environment clone."""
    field = sample_heightfield(config, name, training_seed, env_id)
    vertices = centered_heightfield_vertices(field, config.slope_threshold)
    mesh = UsdGeom.Mesh.Get(stage, f"{env_path}/{name}/mesh")
    if not mesh:
        raise ValueError(f"Heightfield actor {name!r} has no cloned mesh in {env_path}.")
    _set_mesh_points(mesh, vertices)
