# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.

"""Native ray queries against the current MuJoCo scene."""

from __future__ import annotations

from copy import copy
from dataclasses import replace
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import mujoco
import numpy as np
import numpy.typing as npt
import torch

from holosoma.config_types.sensor import RaycastTargetsConfig
from holosoma.simulator.base_simulator.base_simulator import validate_ray_query
from holosoma.simulator.mujoco.backends import WarpBackend
from holosoma.simulator.mujoco.geom_groups import DEFAULT_RENDER_GEOM_GROUPS, map_authored_geom_group_mask
from holosoma.utils.warp_interop import from_torch_vec3

if TYPE_CHECKING:
    from holosoma.simulator.mujoco.mujoco import MuJoCo


SELECTED_GEOM_GROUPS = (True, False, False, False, False, False)


def cast_cpu(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    origin: npt.NDArray[np.float64],
    directions_world: npt.NDArray[np.float64],
    *,
    geom_groups: npt.NDArray[np.uint8],
    include_static: bool,
    body_exclude: int,
    far: float,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int32]]:
    """Cast one origin's rays using MuJoCo's batched ray API."""
    ray_count = directions_world.shape[0]
    distances = np.empty(ray_count, dtype=np.float64)
    geom_ids = np.empty(ray_count, dtype=np.int32)
    mujoco.mj_multiRay(
        model,
        data,
        np.ascontiguousarray(origin, dtype=np.float64),
        np.ascontiguousarray(directions_world.reshape(-1), dtype=np.float64),
        geom_groups,
        include_static,
        body_exclude,
        geom_ids,
        distances,
        None,
        ray_count,
        far,
    )
    return distances, geom_ids


@lru_cache(maxsize=64)
def warp_geom_groups(groups: tuple[bool, ...]) -> Any:
    """Make the six-component geometry mask for the native Warp ray query."""
    import warp as wp

    vec6f = wp.types.vector(length=6, dtype=wp.float32)
    return vec6f(*[float(enabled) for enabled in groups])


def launch_warp_rays(
    backend: WarpBackend,
    origins: Any,
    directions: Any,
    geom_groups: Any,
    excludes: Any,
    distances: Any,
    geom_ids: Any,
    normals: Any,
    *,
    ray_context: Any = None,
    model: Any = None,
    data: Any = None,
) -> None:
    """Launch MuJoCo Warp rays on the caller's stream with preallocated Warp arrays."""
    import mujoco_warp as mjw

    mjw.rays(
        backend.mjw_model if model is None else model,
        backend.mjw_data if data is None else data,
        origins,
        directions,
        geom_groups,
        True,
        excludes,
        distances,
        geom_ids,
        normals,
        rc=ray_context,
    )


def raycast_scene(
    sim: MuJoCo,
    origins: torch.Tensor,
    directions: torch.Tensor,
    *,
    max_distance: float,
    env_ids: torch.Tensor | None,
    targets: RaycastTargetsConfig | None,
) -> torch.Tensor:
    """Return distances for a batch of world-space scene rays."""
    num_envs, num_rays = validate_ray_query(sim.num_envs, origins, directions, max_distance, env_ids)
    if num_envs == 0 or num_rays == 0:
        return torch.empty((num_envs, num_rays), dtype=torch.float32, device=sim.sim_device)
    groups = tuple(group in DEFAULT_RENDER_GEOM_GROUPS for group in range(6))
    if targets is not None and targets.mujoco is not None and targets.mujoco.geom_groups is not None:
        groups = map_authored_geom_group_mask(targets.mujoco.geom_groups)
    model = prepare_ray_model(sim, targets, groups) if targets is not None else None
    if targets is not None:
        groups = SELECTED_GEOM_GROUPS

    sim.backend.ensure_kinematics()
    if isinstance(sim.backend, WarpBackend):
        distances = _cast_warp_batch(
            sim.backend,
            sim.backend.mjw_model if model is None else model,
            origins,
            directions,
            groups,
            env_ids,
            sim.num_envs,
            sim.sim_device,
        )
    else:
        if env_ids is not None and (num_envs != 1 or env_ids.item() != 0):
            raise ValueError("Classic MuJoCo ray queries only support environment 0.")
        distances = _cast_classic_batch(
            sim.root_model if model is None else model,
            sim.backend.get_render_data(),
            origins[0],
            directions[0],
            groups,
            max_distance,
        ).unsqueeze(0)

    distances = distances.to(device=sim.sim_device, dtype=torch.float32)
    return distances.masked_fill((distances < 0) | (distances > max_distance), float("inf"))


def _target_geoms(sim: MuJoCo, target: str) -> tuple[int, ...]:
    model = sim.root_model
    assert model is not None
    kind, _, name = target.partition(":")
    if kind == "terrain":
        geom_name = sim.scene_manager.terrain_geom_name
        return () if geom_name is None else (model.geom(geom_name).id,)
    if kind in ("actor", "actor_root"):
        if name not in sim._object_root_body_ids:
            raise ValueError(f"Unknown ray target actor '{name}'.")
        root = sim._object_root_body_ids[name]
    else:
        body = (
            sim.scene_manager.robot_root_body
            if kind == "robot"
            else sim.scene_manager.resolve_sensor_body_name(kind, name)
        )
        assert body is not None
        root = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body)
        if root < 0 and kind == "robot_link" and name in sim.scene_manager.ray_link_sites:
            root = int(model.site(sim.scene_manager.ray_link_sites[name]).bodyid[0])
        if root <= 0:
            raise ValueError(f"Ray target {target!r} has no separate compiled body.")
    selected = np.zeros(model.nbody, dtype=bool)
    selected[root] = True
    if kind not in ("actor_root", "robot_link"):
        for body_id in range(root + 1, model.nbody):
            selected[body_id] = selected[model.body_parentid[body_id]]
    return tuple(int(geom) for geom in np.flatnonzero(selected[model.geom_bodyid]))


def uses_collision_geometry(targets: RaycastTargetsConfig) -> bool:
    return targets.geometry == "collision" and (targets.mujoco is None or targets.mujoco.geom_groups is None)


def native_lidar_exclusion(targets: RaycastTargetsConfig) -> str | None:
    """Return a native one-body filter, or None for a geometry mask."""
    if targets.include is not None or uses_collision_geometry(targets) or len(targets.exclude) > 1:
        return None
    selector = targets.exclude[0] if targets.exclude else ""
    kind = selector.partition(":")[0]
    return selector if kind in ("", "mount", "robot", "actor_root", "robot_link") else None


def prepare_ray_model(sim: MuJoCo, targets: RaycastTargetsConfig, groups: tuple[bool, ...]) -> Any:
    """Cache a model with a ray-only geometry mask, leaving the physics model intact."""
    targets = targets.for_mujoco()
    key = (targets, groups)
    if key in sim._ray_models:
        return sim._ray_models[key]
    source = sim.root_model
    assert source is not None
    collision = uses_collision_geometry(targets)
    if collision:
        eligible = (source.geom_contype != 0) | (source.geom_conaffinity != 0)
        eligible[source.pair_geom1] = True
        eligible[source.pair_geom2] = True
    else:
        eligible = np.asarray(groups, dtype=bool)[source.geom_group.clip(0, len(groups) - 1)]
    selected = targets.select(lambda: range(source.ngeom), lambda target: _target_geoms(sim, target))
    mask = np.ones(source.ngeom, dtype=np.int32)
    indices = np.asarray(selected, dtype=np.int32)
    mask[indices[eligible[indices]]] = 0

    if isinstance(sim.backend, WarpBackend):
        import warp as wp

        model = sim.backend.mjw_model
        device = sim.backend.mjw_device
        options = {"geom_group": wp.array(mask, dtype=wp.int32, device=device)}
        if collision:
            options["geom_matid"] = wp.full((1, source.ngeom), -1, dtype=wp.int32, device=device)
            options["geom_rgba"] = wp.full((1, source.ngeom), wp.vec4(1.0), dtype=wp.vec4, device=device)
        model = replace(model, **options)
    else:
        model = copy(source)
        model.geom_group[:] = mask
        if collision:
            model.geom_matid[:] = -1
            model.geom_rgba[:] = 1.0
    sim._ray_models[key] = model
    return model


def _classic_ray_inputs(
    origins: torch.Tensor, directions: torch.Tensor
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    origins_np = origins.detach().to(device="cpu", dtype=torch.float64).contiguous().numpy()
    directions_np = directions.detach().to(device="cpu", dtype=torch.float64).contiguous().numpy()
    return origins_np, directions_np


def _cast_classic_batch(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    origins: torch.Tensor,
    directions: torch.Tensor,
    groups: tuple[bool, ...],
    max_distance: float,
) -> torch.Tensor:
    origin_np, direction_np = _classic_ray_inputs(origins, directions)
    mask = np.asarray(groups, dtype=np.uint8)
    if len(origin_np) == 1:
        distances, _ = cast_cpu(
            model,
            data,
            origin_np[0],
            direction_np,
            geom_groups=mask,
            include_static=True,
            body_exclude=-1,
            far=max_distance,
        )
    else:
        distances = np.fromiter(
            (
                mujoco.mj_ray(model, data, origin, direction, mask, True, -1, None)
                for origin, direction in zip(origin_np, direction_np, strict=True)
            ),
            dtype=np.float64,
            count=len(direction_np),
        )
    return torch.from_numpy(distances)


def _cast_warp_batch(
    backend: WarpBackend,
    model: Any,
    origins: torch.Tensor,
    directions: torch.Tensor,
    groups: tuple[bool, ...],
    env_ids: torch.Tensor | None,
    total_envs: int,
    device: str,
) -> torch.Tensor:
    import warp as wp

    origins = origins.to(device=device, dtype=torch.float32).expand(directions.shape).contiguous()
    directions = directions.to(device=device, dtype=torch.float32).contiguous()
    num_worlds, num_rays = directions.shape[:2]
    rows = None if env_ids is None else env_ids.to(device=device)
    distances = torch.empty((num_worlds, num_rays), device=device, dtype=torch.float32)
    geom_ids = torch.empty_like(distances, dtype=torch.int32)
    normals = torch.empty_like(origins)
    excludes = torch.full((num_rays,), -1, device=device, dtype=torch.int32)

    # Order the scene reads with the backend's last and next physics writes.
    consumer = backend.wait_for_torch()
    consumer.wait_stream(backend.torch_stream)
    data = backend.mjw_data
    if rows is not None:
        if num_worlds == total_envs:
            env_order = rows.argsort()
            origins = origins[env_order]
            directions = directions[env_order]
        else:
            model, data = _select_warp_ray_worlds(model, data, rows)
    with wp.ScopedStream(wp.stream_from_torch(consumer)):
        launch_warp_rays(
            backend,
            from_torch_vec3(origins, backend.mjw_device),
            from_torch_vec3(directions, backend.mjw_device),
            warp_geom_groups(groups),
            wp.from_torch(excludes),
            wp.from_torch(distances),
            wp.from_torch(geom_ids),
            from_torch_vec3(normals, backend.mjw_device),
            model=model,
            data=data,
        )
    return distances[rows] if rows is not None and num_worlds == total_envs else distances


def _select_warp_ray_worlds(model: Any, data: Any, env_ids: torch.Tensor) -> tuple[Any, Any]:
    """Copy only the batched arrays the uncached native ray query reads."""
    import warp as wp

    def select(array: Any) -> Any:
        if array.shape[0] == 1:
            return array
        rows = wp.to_torch(array)[env_ids.remainder(array.shape[0])].contiguous()
        return wp.from_torch(rows, dtype=array.dtype)

    model_fields = ("geom_dataid", "geom_matid", "geom_size", "geom_rgba", "mat_rgba")
    model = replace(model, **{name: select(getattr(model, name)) for name in model_fields})

    # The older MuJoCo Warp backend stores rotation matrices in geom_xmat.
    rotations = "geom_xquat" if hasattr(data, "geom_xquat") else "geom_xmat"
    data = replace(
        data, nworld=env_ids.numel(), geom_xpos=select(data.geom_xpos), **{rotations: select(getattr(data, rotations))}
    )
    return model, data
