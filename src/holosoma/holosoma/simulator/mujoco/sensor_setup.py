# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.

"""MuJoCo camera, LiDAR, and contact sensor setup."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any

import mujoco
import numpy as np
import torch

from holosoma.config_types.sensor import DEFAULT_MUJOCO_LIDAR_GEOM_GROUPS, CameraSensorConfig, LidarSensorConfig
from holosoma.simulator.mujoco.backends import WarpBackend
from holosoma.simulator.mujoco.contact_setup import register_contacts
from holosoma.simulator.mujoco.geom_groups import (
    ROBOT_COLLISION_GEOM_GROUP,
    ROBOT_VISUAL_GEOM_GROUP,
    map_authored_geom_group_mask,
)
from holosoma.simulator.mujoco.raycast import (
    SELECTED_GEOM_GROUPS,
    cast_cpu,
    launch_warp_rays,
    native_lidar_exclusion,
    prepare_ray_model,
    uses_collision_geometry,
    warp_geom_groups,
)
from holosoma.simulator.mujoco.scene_manager import (
    CAMERA_MOUNT_SITE_PREFIX,
    LIDAR_FILTER_SITE_PREFIX,
    LIDAR_MOUNT_SITE_PREFIX,
)
from holosoma.simulator.shared.lidar_range import finalize_lidar_returns
from holosoma.simulator.shared.sensor_manager import CameraRecord, LidarRecord, SensorManager
from holosoma.utils.rotations import quat_apply, quat_conjugate, quat_mul, quaternion_to_matrix
from holosoma.utils.warp_interop import from_torch_vec3

if TYPE_CHECKING:
    from holosoma.simulator.mujoco.mujoco import MuJoCo


@dataclass
class _WarpRayWorkspace:
    """Fixed-shape Torch/Warp buffers and replay graph for one LiDAR configuration."""

    torch_stream: torch.cuda.Stream
    origins: torch.Tensor
    directions: torch.Tensor
    distances: torch.Tensor
    geom_ids: torch.Tensor
    normals: torch.Tensor
    excludes: torch.Tensor
    geom_group: Any
    origins_wp: Any
    directions_wp: Any
    distances_wp: Any
    geom_ids_wp: Any
    normals_wp: Any
    excludes_wp: Any
    graph: Any | None = None


def _register_mount_writer(sim: MuJoCo, record: CameraRecord | LidarRecord, native_id: int) -> None:
    """Preserve the configured mount frame even when MuJoCo fuses its body into an ancestor."""
    assert sim.root_model is not None
    mount = record.config.mount
    reference_id = native_id
    if isinstance(record, CameraRecord):
        reference_id = mujoco.mj_name2id(
            sim.root_model, mujoco.mjtObj.mjOBJ_SITE, f"{CAMERA_MOUNT_SITE_PREFIX}{record.name}"
        )
        if reference_id < 0:
            raise RuntimeError(f"Camera '{record.name}' has no compiled mount-frame marker.")
    native_pos = torch.tensor(sim.root_model.site_pos[reference_id], device=sim.sim_device)
    native_quat = torch.tensor(sim.root_model.site_quat[reference_id], device=sim.sim_device)
    config_pos = torch.tensor(mount.position, dtype=native_pos.dtype, device=sim.sim_device)
    config_quat = torch.tensor(mount.orientation, dtype=native_quat.dtype, device=sim.sim_device)
    mount_quat = quat_mul(native_quat, quat_conjugate(config_quat, w_last=False), w_last=False)
    mount_pos = native_pos - quat_apply(mount_quat, config_pos, w_last=False)
    record.write_mount_pose = partial(_write_mount_pose, sim, record, native_id, mount_pos, mount_quat)


def _write_mount_pose(
    sim: MuJoCo,
    record: CameraRecord | LidarRecord,
    native_id: int,
    mount_pos: torch.Tensor,
    mount_quat: torch.Tensor,
    env_ids: torch.Tensor,
    poses: torch.Tensor,
) -> None:
    orientations = poses[:, [6, 3, 4, 5]].to(mount_quat.dtype)
    rotations = mount_quat.expand(len(env_ids), -1)
    positions = mount_pos + quat_apply(rotations, poses[:, :3].to(mount_pos.dtype), w_last=False)
    orientations = quat_mul(rotations, orientations, w_last=False)
    if isinstance(record, CameraRecord) and record.config.mount.target_kind == "world":
        positions = positions + sim.env_origins[env_ids].to(positions)
    sim.backend.set_sensor_mount_pose(record, native_id, env_ids, positions, orientations)


def register_cameras(sim: MuJoCo, manager: SensorManager) -> None:
    """Register cameras and create the backend's renderers for local cameras.

    Widens MuJoCo's global near/far clip range to cover every local camera because MuJoCo
    clipping is global rather than per-camera.
    """
    cameras = {name: config for name, config in sim.sensor_config.items() if isinstance(config, CameraSensorConfig)}
    if cameras:
        assert sim.root_model is not None
        extent = float(sim.root_model.stat.extent)
        if extent > 0 and (local_configs := [camera for camera in cameras.values() if not camera.remote]):
            sim.root_model.vis.map.znear = min(camera.near for camera in local_configs) / extent
            sim.root_model.vis.map.zfar = max(camera.far for camera in local_configs) / extent

        for name, config in cameras.items():
            record = manager.register_camera(name, config)
            native_id = mujoco.mj_name2id(sim.root_model, mujoco.mjtObj.mjOBJ_CAMERA, name)
            if native_id < 0:
                raise RuntimeError(f"Camera '{name}' is missing from the compiled MuJoCo model.")
            if not config.remote:
                _register_mount_writer(sim, record, native_id)
        if local := [record for record in manager.cameras if not record.config.remote]:
            sim.backend.create_renderers(local)


def initialize_camera_mounts(sim: MuJoCo) -> None:
    """Apply compiled mount frames and environment origins through the runtime writer."""
    for camera in sim.sensor_manager.cameras:
        if camera.write_mount_pose is not None:
            sim.sensor_manager.set_mount_pose(camera.name, sim.sensor_manager.get_mount_pose(camera.name))


def register_lidars(sim: MuJoCo, manager: SensorManager) -> None:
    """Register configured LiDARs and resolve their compiled query ids."""
    assert sim.root_model is not None
    for name, lidar in sim.sensor_config.items():
        if not isinstance(lidar, LidarSensorConfig):
            continue
        sensor_record = manager.register_lidar(name, lidar, outputs=("ranges", "points", "geom_ids"))
        site_name = f"{LIDAR_MOUNT_SITE_PREFIX}{name}"
        site_id = mujoco.mj_name2id(sim.root_model, mujoco.mjtObj.mjOBJ_SITE, site_name)
        if site_id < 0:
            raise RuntimeError(f"LiDAR mount site '{site_name}' is missing from the compiled MuJoCo model.")
        sensor_record.backend_cache["mujoco_site_id"] = site_id
        groups = _effective_geom_groups(lidar)
        sensor_record.backend_cache["mujoco_geom_groups"] = groups
        if native_lidar_exclusion(lidar.ray_targets("mujoco")) is not None:
            body_exclude = _resolve_body_exclude(sim, name, lidar, site_id)
        else:
            sensor_record.backend_cache["target_model"] = prepare_ray_model(
                sim, lidar.ray_targets("mujoco").for_mount(lidar.mount), groups
            )
            body_exclude = -1
        sensor_record.backend_cache["mujoco_body_exclude_id"] = body_exclude
        _register_mount_writer(sim, sensor_record, site_id)


def _resolve_body_exclude(sim: MuJoCo, name: str, lidar: LidarSensorConfig, site_id: int) -> int:
    """Resolve the configured native one-body ray filter after model compilation."""
    assert sim.root_model is not None
    selector = native_lidar_exclusion(lidar.ray_targets("mujoco"))
    assert selector is not None
    kind, _, target = selector.partition(":")
    if kind == "mount":
        site_body = int(sim.root_model.site_bodyid[site_id])
        if site_body == 0 and lidar.mount.target_kind != "world":
            raise ValueError(
                f"LiDAR '{name}' mount target '{lidar.mount.target_kind}:{lidar.mount.target}' "
                "compiled into MuJoCo's world body and cannot be selectively filtered."
            )
        return site_body if site_body != 0 else -1
    if kind in ("robot", ""):
        return -1

    filter_site_name = f"{LIDAR_FILTER_SITE_PREFIX}{name}"
    filter_site_id = mujoco.mj_name2id(sim.root_model, mujoco.mjtObj.mjOBJ_SITE, filter_site_name)
    if filter_site_id < 0:
        raise RuntimeError(
            f"LiDAR '{name}' MuJoCo body-filter marker '{filter_site_name}' is missing from the compiled scene."
        )
    filter_body = int(sim.root_model.site_bodyid[filter_site_id])
    if filter_body == 0:
        raise ValueError(
            f"LiDAR '{name}' body filter target '{kind}:{target}' "
            "compiled into MuJoCo's world body and cannot be selectively filtered."
        )
    return filter_body


def _effective_geom_groups(lidar: LidarSensorConfig) -> tuple[bool, ...]:
    """Map authored geom-group intent onto the compiled robot's reserved layers."""
    targets = lidar.ray_targets("mujoco")
    configured = None if targets.mujoco is None else targets.mujoco.geom_groups
    effective = list(map_authored_geom_group_mask(configured or DEFAULT_MUJOCO_LIDAR_GEOM_GROUPS))
    if native_lidar_exclusion(targets) == "robot":
        # Explicit masks may enable groups 3-5, so whole-robot filtering clears both compiled layers.
        effective[ROBOT_VISUAL_GEOM_GROUP] = False
        effective[ROBOT_COLLISION_GEOM_GROUP] = False
    return tuple(effective)


def _lidar_geom_groups(record: LidarRecord) -> tuple[bool, ...]:
    groups = record.backend_cache.get("mujoco_geom_groups")
    return groups if isinstance(groups, tuple) else _effective_geom_groups(record.config)


def _warp_workspace(
    sim: MuJoCo,
    sensor_record: LidarRecord,
    backend: WarpBackend,
    *,
    ray_count: int,
) -> _WarpRayWorkspace:
    """Allocate and retain one fixed-size Warp query workspace for a LiDAR."""
    import warp as wp

    cache_key = "mujoco_warp_rays"
    cached = sensor_record.backend_cache.get(cache_key)
    if cached is not None:
        if not isinstance(cached, _WarpRayWorkspace):
            raise RuntimeError(f"LiDAR '{sensor_record.name}' has an invalid MuJoCo Warp workspace.")
        workspace: _WarpRayWorkspace = cached
        if workspace.directions.shape != (sim.num_envs, ray_count, 3):
            raise RuntimeError(f"LiDAR '{sensor_record.name}' ray shape changed after registration.")
        return workspace

    # Keep Torch buffer writes and the captured Warp ray graph on the same CUDA stream.
    torch_stream = torch.cuda.ExternalStream(wp.get_stream(backend.mjw_device).cuda_stream)
    with torch.cuda.stream(torch_stream), wp.ScopedDevice(backend.mjw_device):
        workspace = _WarpRayWorkspace(
            torch_stream=torch_stream,
            origins=torch.empty((sim.num_envs, ray_count, 3), dtype=torch.float32, device=sim.sim_device),
            directions=torch.empty((sim.num_envs, ray_count, 3), dtype=torch.float32, device=sim.sim_device),
            distances=torch.empty((sim.num_envs, ray_count), dtype=torch.float32, device=sim.sim_device),
            geom_ids=torch.empty((sim.num_envs, ray_count), dtype=torch.int32, device=sim.sim_device),
            normals=torch.empty((sim.num_envs, ray_count, 3), dtype=torch.float32, device=sim.sim_device),
            excludes=torch.full((ray_count,), -1, dtype=torch.int32, device=sim.sim_device),
            geom_group=warp_geom_groups(
                _lidar_geom_groups(sensor_record)
                if "target_model" not in sensor_record.backend_cache
                else SELECTED_GEOM_GROUPS
            ),
            origins_wp=None,
            directions_wp=None,
            distances_wp=None,
            geom_ids_wp=None,
            normals_wp=None,
            excludes_wp=None,
        )
        body_exclude = sensor_record.backend_cache.get("mujoco_body_exclude_id")
        if not isinstance(body_exclude, int):
            raise RuntimeError(f"LiDAR '{sensor_record.name}' has no resolved MuJoCo body exclusion.")
        workspace.excludes.fill_(body_exclude)
        workspace.origins_wp = from_torch_vec3(workspace.origins, backend.mjw_device)
        workspace.directions_wp = from_torch_vec3(workspace.directions, backend.mjw_device)
        workspace.distances_wp = wp.from_torch(workspace.distances)
        workspace.geom_ids_wp = wp.from_torch(workspace.geom_ids)
        workspace.normals_wp = from_torch_vec3(workspace.normals, backend.mjw_device)
        workspace.excludes_wp = wp.from_torch(workspace.excludes)
    sensor_record.backend_cache[cache_key] = workspace
    return workspace


def _render_cpu(sim: MuJoCo, sensor_record: LidarRecord, *, env_ids: torch.Tensor | None = None) -> None:
    assert sim.root_model is not None
    pattern = sensor_record.pattern_at(sim.time())
    directions_local = pattern.directions.to("cpu")
    site_id = sensor_record.backend_cache["mujoco_site_id"]
    if not isinstance(site_id, int):
        raise RuntimeError(f"LiDAR '{sensor_record.name}' has no resolved MuJoCo mount-site id.")
    target_model = sensor_record.backend_cache.get("target_model")
    groups = _lidar_geom_groups(sensor_record) if target_model is None else SELECTED_GEOM_GROUPS
    geom_groups = np.asarray(groups, dtype=np.uint8)
    include_static = True
    body_exclude = sensor_record.backend_cache.get("mujoco_body_exclude_id")
    if not isinstance(body_exclude, int):
        raise RuntimeError(f"LiDAR '{sensor_record.name}' has no resolved MuJoCo body exclusion.")
    distances_by_env = []
    geom_ids_by_env = []
    local_np = directions_local.numpy().astype(np.float64, copy=False)
    for env_id in range(sim.num_envs) if env_ids is None else env_ids.tolist():
        data = sim.backend.get_render_data(world_id=env_id)
        origin = data.site_xpos[site_id].copy()
        if sensor_record.config.mount.target_kind == "world":
            origin += sim.env_origins[env_id].detach().cpu().numpy()
        rotation = data.site_xmat[site_id].reshape(3, 3)
        directions_world = local_np @ rotation.T
        distances, geom_ids = cast_cpu(
            sim.root_model if target_model is None else target_model,
            data,
            origin,
            directions_world,
            geom_groups=geom_groups,
            include_static=include_static,
            body_exclude=body_exclude,
            far=sensor_record.config.far,
        )
        distances_by_env.append(torch.from_numpy(distances))
        geom_ids_by_env.append(torch.from_numpy(geom_ids))
    finalize_lidar_returns(
        sensor_record,
        pattern.directions,
        torch.stack(distances_by_env).to(sim.sim_device),
        geom_ids=torch.stack(geom_ids_by_env).to(sim.sim_device),
        env_ids=env_ids,
    )


def _render_warp(
    sim: MuJoCo,
    sensor_record: LidarRecord,
    backend: WarpBackend,
    ray_context: Any,
    sim_time: float,
    *,
    env_ids: torch.Tensor | None = None,
) -> None:
    import warp as wp

    assert sim.root_model is not None
    pattern = sensor_record.pattern_at(sim_time)
    directions_local = pattern.directions
    ray_count = directions_local.shape[0]
    site_id = sensor_record.backend_cache["mujoco_site_id"]
    if not isinstance(site_id, int):
        raise RuntimeError(f"LiDAR '{sensor_record.name}' has no resolved MuJoCo mount-site id.")
    workspace = _warp_workspace(sim, sensor_record, backend, ray_count=ray_count)
    consumer_stream = torch.cuda.current_stream(sim.sim_device)
    workspace.torch_stream.wait_stream(consumer_stream)
    with torch.cuda.stream(workspace.torch_stream), wp.ScopedDevice(backend.mjw_device):
        site_xpos = wp.to_torch(backend.mjw_data.site_xpos)[:, site_id]
        if hasattr(backend.mjw_data, "site_xquat"):
            site_xmat = quaternion_to_matrix(wp.to_torch(backend.mjw_data.site_xquat)[:, site_id], w_last=False)
        else:
            site_xmat = wp.to_torch(backend.mjw_data.site_xmat)[:, site_id]
        workspace.origins.copy_(site_xpos.unsqueeze(1).expand(-1, ray_count, -1))
        if sensor_record.config.mount.target_kind == "world":
            workspace.origins += sim.env_origins.to(workspace.origins.device, workspace.origins.dtype).unsqueeze(1)
        workspace.directions.copy_(torch.einsum("nij,rj->nri", site_xmat, directions_local))
        if workspace.graph is None:
            with wp.ScopedCapture() as capture:
                launch_warp_rays(
                    backend,
                    workspace.origins_wp,
                    workspace.directions_wp,
                    workspace.geom_group,
                    workspace.excludes_wp,
                    workspace.distances_wp,
                    workspace.geom_ids_wp,
                    workspace.normals_wp,
                    ray_context=ray_context,
                    model=sensor_record.backend_cache.get("target_model"),
                )
            workspace.graph = capture.graph
        wp.capture_launch(workspace.graph)
    consumer_stream.wait_stream(workspace.torch_stream)
    distances, geom_ids = workspace.distances, workspace.geom_ids
    if env_ids is not None:
        rows = env_ids.to(distances.device)
        distances, geom_ids = distances[rows], geom_ids[rows]
    finalize_lidar_returns(sensor_record, directions_local, distances, geom_ids=geom_ids, env_ids=env_ids)


def render_lidars(sim: MuJoCo, due: list[LidarRecord], env_ids: torch.Tensor | None = None) -> None:
    """Scan the ``due`` LiDARs, writing only the ``env_ids`` rows when given."""
    if isinstance(sim.backend, WarpBackend):
        if not due:
            return
        # Build one BVH that covers all configured scans. The ray kernel applies each
        # scan's stricter mask to the candidate geoms in that shared BVH.
        enabled_geom_groups = {
            group
            for record in sim.sensor_manager.lidars
            for group, enabled in enumerate(_lidar_geom_groups(record))
            if enabled
        }
        if any(
            record.config.targets is not None and uses_collision_geometry(record.config.targets)
            for record in sim.sensor_manager.lidars
        ):
            model = sim.root_model
            assert model is not None
            enabled_geom_groups.update(int(group) for group in np.unique(model.geom_group))
        ray_context = sim.backend.prepare_lidar_ray_context(sorted(enabled_geom_groups) or [0, 1, 2])
        sim_time = sim.time()
        for sensor_record in due:
            _render_warp(sim, sensor_record, sim.backend, ray_context, sim_time, env_ids=env_ids)
        return
    for sensor_record in due:
        _render_cpu(sim, sensor_record, env_ids=env_ids)


def create_sensors(sim: MuJoCo) -> None:
    """Register native sensors with the simulator's shared manager."""
    manager = sim.sensor_manager
    manager.num_envs = sim.num_envs
    register_cameras(sim, manager)
    register_lidars(sim, manager)
    register_contacts(sim)


def render_sensors(sim: MuJoCo, env_ids: torch.Tensor | None = None, num_renders: int | None = None) -> None:
    """Capture all camera and LiDAR sensors due this control step; remote cameras are filled by their renderer.

    With ``num_renders``, every sensor is captured instead, once: MuJoCo renders the same image each
    time. Only the ``env_ids`` rows are written when given; ``num_renders=0`` or an empty ``env_ids``
    renders nothing."""
    if not sim.sensor_config or num_renders == 0 or (env_ids is not None and env_ids.numel() == 0):
        return
    # A step leaves body kinematics one step behind; sensors read them.
    sim.backend.ensure_kinematics()
    if isinstance(sim.backend, WarpBackend):
        # Geometry may have moved since the last BVH refit (a physics step, or a state write).
        sim.backend.begin_sensor_render()
    manager = sim.sensor_manager
    # A forced render takes every sensor; only the per-step render advances update cadence.
    cameras = manager.cameras if num_renders is not None else manager.collect_due()
    lidars = manager.lidars if num_renders is not None else manager.collect_lidars_due()
    if local := [record for record in cameras if not record.config.remote]:
        sim.backend.render_cameras(local, env_ids)
    render_lidars(sim, lidars, env_ids)
