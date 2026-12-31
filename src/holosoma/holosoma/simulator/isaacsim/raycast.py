# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.

"""On-demand rays against the loaded Isaac Sim scene."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
import trimesh
import warp as wp
from isaaclab.sensors import RayCaster
from isaaclab.utils.mesh import PRIMITIVE_MESH_TYPES, create_trimesh_from_geom_mesh, create_trimesh_from_geom_shape
from pxr import Gf, UsdGeom, UsdPhysics

from holosoma.config_types.sensor import RaycastTargetsConfig
from holosoma.simulator.base_simulator.base_simulator import validate_ray_query
from holosoma.simulator.isaacsim.prim_utils import (
    get_current_stage,
    is_rigid_body_enabled,
    resolve_robot_link_rigid_body_prim_expression,
)
from holosoma.simulator.isaacsim.raycast_targets import (
    TERRAIN_PRIM_PATH,
    _is_path_at_or_below,
    enabled_collision_prims,
    matching_geometry_paths,
)
from holosoma.simulator.isaacsim.sensor_setup import _robot_mesh_prim_paths, _visual_mesh_prim_paths
from holosoma.simulator.shared.raycast_depth_camera import RaycastSceneMeshes
from holosoma.utils.warp_utils import convert_to_wp_mesh, mesh_ray_distances

if TYPE_CHECKING:
    from holosoma.simulator.isaacsim.isaacsim import IsaacSim

_ENV_ZERO = "/World/envs/env_0"
_ENV_EXPR = "/World/envs/env_.*"
_ENV_PATH = re.compile(r"^/World/envs/env_(\d+)(?=/|$)")


@dataclass
class _RayMeshes:
    """One mesh per rigid owner, expressed in that owner's local frame."""

    mesh_ids: Any
    owners: list[tuple[slice, int, Any]]
    env_slots: list[int]
    positions: torch.Tensor
    orientations: torch.Tensor
    env_origins: torch.Tensor

    def prepare_meshes(self) -> RaycastSceneMeshes:
        return RaycastSceneMeshes(
            self.mesh_ids,
            wp.from_torch(self.positions, dtype=wp.vec3),
            wp.from_torch(self.orientations, dtype=wp.quat),
            self.positions.shape[1],
        )

    def update_mesh_poses(self) -> None:
        for rows, column, view in self.owners:
            pose = view.get_transforms()
            self.positions[rows, column] = pose[:, :3]
            self.orientations[rows, column] = pose[:, 3:7]
        if self.env_slots:
            self.positions[:, self.env_slots] = self.env_origins.unsqueeze(1)


class SceneRaycaster:
    """Share cached mesh geometry and body views across direct and mounted rays."""

    def __init__(self) -> None:
        self._queries: dict[RaycastTargetsConfig | None, _RayMeshes] = {}
        self._meshes: dict[tuple[str, tuple[tuple[str, bool], ...]], Any] = {}
        self._owners: dict[str, Any] = {}

    def view(self, sim: IsaacSim, targets: RaycastTargetsConfig | None) -> _RayMeshes:
        if targets not in self._queries:
            self._queries[targets] = self._prepare_meshes(sim, targets or RaycastTargetsConfig())
        return self._queries[targets]

    def cast(
        self,
        sim: IsaacSim,
        origins: torch.Tensor,
        directions: torch.Tensor,
        *,
        max_distance: float,
        env_ids: torch.Tensor | None,
        targets: RaycastTargetsConfig | None,
    ) -> torch.Tensor:
        num_envs, num_rays = validate_ray_query(sim.num_envs, origins, directions, max_distance, env_ids)
        if not num_envs or not num_rays:
            return torch.empty((num_envs, num_rays), dtype=torch.float32, device=sim.sim_device)
        geometry = self.view(sim, targets)
        geometry.update_mesh_poses()
        if env_ids is None:
            env_ids = torch.arange(sim.num_envs, dtype=torch.int32, device=sim.sim_device)
        return mesh_ray_distances(
            origins, directions, env_ids, geometry.mesh_ids, geometry.positions, geometry.orientations, max_distance
        )

    def _prepare_meshes(self, sim: IsaacSim, targets: RaycastTargetsConfig) -> _RayMeshes:
        from isaacsim.core.simulation_manager import SimulationManager

        stage = get_current_stage()
        path_rows = _target_paths(sim, targets)
        by_owner: dict[str, dict[int, list[tuple[str, bool]]]] = defaultdict(lambda: defaultdict(list))
        for row, paths in enumerate(path_rows):
            for path, collision in paths.items():
                if path == TERRAIN_PRIM_PATH:
                    continue
                prim = stage.GetPrimAtPath(_path_in_environment(path, row))
                owner = _ENV_PATH.sub(_ENV_ZERO, _geometry_owner(prim), count=1)
                by_owner[owner][row].append((path, collision))

        independent = {
            f"{_ENV_ZERO}/{name}" for name, field in sim.scene_config.heightfields.items() if field.per_environment
        }
        varying_owners = set(by_owner) if not sim.scene_config.replicate_physics else set(by_owner) & independent
        per_environment_selection = len(path_rows) > 1
        shape_rows = sim.num_envs if varying_owners or per_environment_selection else 1
        has_terrain = any(TERRAIN_PRIM_PATH in paths for paths in path_rows)
        columns = len(by_owner) + int(has_terrain)
        ids = np.zeros((shape_rows, columns), dtype=np.uint64)
        owners = []
        env_slots = []
        physics_view = SimulationManager.get_physics_sim_view()
        device = sim.sim_device
        for column, (owner, owner_paths) in enumerate(by_owner.items()):
            owner_rows = shape_rows if per_environment_selection or owner in varying_owners else 1
            shared_shapes: dict[tuple[tuple[str, bool], ...], int] = {}
            for row in range(owner_rows):
                selected = owner_paths.get(row if per_environment_selection else 0)
                if not selected:
                    continue
                shape = tuple(sorted(selected))
                shape_row = row if owner in varying_owners else shared_shapes.setdefault(shape, row)
                row_owner = _path_in_environment(owner, shape_row)
                row_paths = tuple((_path_in_environment(path, shape_row), collision) for path, collision in shape)
                key = (row_owner, row_paths)
                if key not in self._meshes:
                    self._meshes[key] = _owner_mesh(stage, row_owner, row_paths, device)
                mesh_id = self._meshes[key].id
                if owner_rows == 1:
                    ids[:, column] = mesh_id
                else:
                    ids[row, column] = mesh_id
            if owner == _ENV_ZERO:
                env_slots.append(column)
            elif owner != "/":
                if owner not in self._owners:
                    view = physics_view.create_rigid_body_view(owner.replace(_ENV_ZERO, "/World/envs/env_*", 1))
                    self._owners[owner] = view
                view = self._owners[owner]
                expected = sim.num_envs if _ENV_PATH.match(owner) else 1
                if view.count == expected:
                    owners.append((slice(None), column, view))
                elif per_environment_selection and expected == sim.num_envs:
                    for row in owner_paths:
                        row_owner = _path_in_environment(owner, row)
                        row_view = physics_view.create_rigid_body_view(row_owner)
                        if row_view.count != 1:
                            raise RuntimeError(f"Ray geometry owner {row_owner} did not resolve to one body.")
                        owners.append((slice(row, row + 1), column, row_view))
                else:
                    raise RuntimeError(f"Ray geometry owner {owner} did not resolve to {expected} bodies.")

        if has_terrain:
            for row in range(shape_rows):
                if TERRAIN_PRIM_PATH in path_rows[row if per_environment_selection else 0]:
                    ids[row, -1] = RayCaster.meshes[TERRAIN_PRIM_PATH].id

        positions = torch.zeros((sim.num_envs, columns, 3), device=device)
        orientations = torch.zeros((sim.num_envs, columns, 4), device=device)
        orientations[..., 3] = 1.0
        return _RayMeshes(
            wp.array(ids, dtype=wp.uint64, device=device),
            owners,
            env_slots,
            positions,
            orientations,
            sim.scene.env_origins,
        )


def _path_in_environment(path: str, index: int) -> str:
    return _ENV_PATH.sub(f"/World/envs/env_{index}", path, count=1)


def _explicit_mesh_paths(
    stage: Any, patterns: Sequence[str], *, has_terrain: bool, require_match: bool
) -> dict[int | None, set[str]]:
    paths: dict[int | None, set[str]] = defaultdict(set)
    mesh_types = {*PRIMITIVE_MESH_TYPES, "Mesh"}
    for pattern in patterns:
        expression = pattern.replace("{ENV_REGEX_NS}", _ENV_EXPR)
        if expression == TERRAIN_PRIM_PATH and has_terrain:
            paths[None].add(TERRAIN_PRIM_PATH)
            continue
        matches = matching_geometry_paths(stage, expression, mesh_types)
        if require_match and not matches:
            raise ValueError(f"Isaac Sim ray target {pattern!r} did not match any supported geometry.")
        for path in matches:
            match = _ENV_PATH.match(path)
            row = None if match is None else int(match[1])
            paths[row].add(_path_in_environment(path, 0))
    return paths


def _target_paths(sim: IsaacSim, targets: RaycastTargetsConfig) -> tuple[dict[str, bool], ...]:
    """Resolve selected paths and whether each uses a collision approximation."""
    stage = get_current_stage()
    collision = targets.geometry == "collision"
    has_terrain = sim.terrain_manager.get_term("locomotion_terrain") is not None
    if "mount" in (targets.include or ()) or "mount" in targets.exclude:
        raise ValueError("The 'mount' ray target requires a mounted sensor.")

    @cache
    def target_root(selector: str) -> str:
        kind, _, name = selector.partition(":")
        if kind == "terrain":
            return TERRAIN_PRIM_PATH
        if kind == "robot":
            return f"{_ENV_ZERO}/Robot"
        if kind == "robot_link":
            return resolve_robot_link_rigid_body_prim_expression(name, stage).replace(_ENV_EXPR, _ENV_ZERO, 1)
        if name not in sim.object_handles:
            raise ValueError(f"Unknown ray target actor '{name}'.")
        return f"{_ENV_ZERO}/{name}"

    body_selectors = ("actor_root:", "robot_link:")

    @cache
    def resolve(selector: str) -> tuple[str, ...]:
        if selector == "all":
            names = ("robot", "terrain", *(f"actor:{name}" for name in sim.object_handles))
            return tuple(path for name in names for path in resolve(name))
        root = target_root(selector)
        if selector == "terrain":
            return (TERRAIN_PRIM_PATH,) if has_terrain else ()
        if selector.startswith(body_selectors):
            kind, _, name = selector.partition(":")
            parent = "robot" if kind == "robot_link" else f"actor:{name}"
            return tuple(path for path in resolve(parent) if _geometry_owner(stage.GetPrimAtPath(path)) == root)
        if collision:
            return tuple(str(prim.GetPath()) for prim in enabled_collision_prims(stage.GetPrimAtPath(root)))
        if selector == "robot":
            return tuple(path.replace(_ENV_EXPR, _ENV_ZERO, 1) for path in _robot_mesh_prim_paths(None))
        return tuple(_visual_mesh_prim_paths(root, root))

    isaacsim = targets.isaacsim
    includes = None if isaacsim is None else isaacsim.include_prim_paths
    named = targets.include if targets.include is not None else (("all",) if includes is None else ())
    shared = {path: collision for selector in named for path in resolve(selector)}

    excluded_bodies = {target_root(name) for name in targets.exclude if name.startswith(body_selectors)}
    excluded_roots = tuple(
        target_root(name) for name in targets.exclude if name != "all" and not name.startswith(body_selectors)
    )
    explicit = _explicit_mesh_paths(stage, includes or (), has_terrain=has_terrain, require_match=True)
    excluded = _explicit_mesh_paths(
        stage, () if isaacsim is None else isaacsim.exclude_prim_paths, has_terrain=has_terrain, require_match=False
    )
    if "all" in targets.exclude:
        return ({},)
    row_count = sim.num_envs if (explicit.keys() | excluded.keys()) - {None} else 1
    rows = []
    for row in range(row_count):
        candidates = dict(shared)
        candidates.update(dict.fromkeys(explicit.get(None, set()) | explicit.get(row, set()), False))
        paths_to_remove = excluded.get(None, set()) | excluded.get(row, set())
        rows.append(
            {
                path: is_collision
                for path, is_collision in sorted(candidates.items())
                if path not in paths_to_remove
                and not any(_is_path_at_or_below(path, root) for root in excluded_roots)
                and (
                    not excluded_bodies
                    or _path_in_environment(_geometry_owner(stage.GetPrimAtPath(_path_in_environment(path, row))), 0)
                    not in excluded_bodies
                )
            }
        )
    return (rows[0],) if all(row == rows[0] for row in rows) else tuple(rows)


def _geometry_owner(prim: Any) -> str:
    path = str(prim.GetPath())
    owner = prim
    while owner.IsValid():
        if is_rigid_body_enabled(owner):
            return str(owner.GetPath())
        owner = owner.GetParent()
    match = _ENV_PATH.match(path)
    return "/" if match is None else match[0]


def _mesh_for_prim(prim: Any, *, collision: bool) -> trimesh.Trimesh:
    if not prim.IsValid():
        raise ValueError("Ray geometry does not exist in one of the environments.")
    if prim.GetTypeName() == "Mesh":
        mesh = cast("trimesh.Trimesh", create_trimesh_from_geom_mesh(prim))
        if collision and prim.HasAPI(UsdPhysics.MeshCollisionAPI):
            approximation = UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get()
            if approximation == "convexHull":
                mesh = mesh.convex_hull
            elif approximation not in (None, "none"):
                raise NotImplementedError(f"Collision rays do not support {approximation!r} on {prim.GetPath()}.")
        return mesh
    if prim.GetTypeName() not in PRIMITIVE_MESH_TYPES:
        raise NotImplementedError(f"Ray geometry {prim.GetPath()} has unsupported type {prim.GetTypeName()!r}.")
    return cast("trimesh.Trimesh", create_trimesh_from_geom_shape(prim))


def _owner_mesh(stage: Any, owner_path: str, paths: Sequence[tuple[str, bool]], device: str) -> Any:
    cache = UsdGeom.XformCache()
    owner_rigid = Gf.Matrix4d(1.0)
    if owner_path != "/":
        owner_transform = Gf.Transform(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(owner_path)))
        owner_rigid.SetRotate(owner_transform.GetRotation())
        owner_rigid.SetTranslateOnly(owner_transform.GetTranslation())
    world_to_owner = owner_rigid.GetInverse()

    meshes = []
    for path, collision in paths:
        prim = stage.GetPrimAtPath(path)
        mesh = _mesh_for_prim(prim, collision=collision)
        prim_to_owner = cache.GetLocalToWorldTransform(prim) * world_to_owner
        mesh.apply_transform(np.asarray(prim_to_owner).T)
        meshes.append(mesh)
    combined = trimesh.util.concatenate(meshes)
    return convert_to_wp_mesh(combined.vertices, combined.faces, device=device)
