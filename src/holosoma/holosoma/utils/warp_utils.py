"""Warp utility methods.

From: https://github.com/escontra/gauss_gym/blob/main/gauss_gym/utils/warp_utils.py
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
import warp as wp

from holosoma.utils.warp_interop import from_torch_vec3

wp.init()


def _order_before_torch(device: Any) -> None:
    """Make torch's current stream see the Warp work just launched on ``device``.

    Warp's own streams are blocking streams, which the CUDA legacy default stream (torch's default)
    is implicitly ordered with in both directions. Any other pair of streams is synchronized.
    """
    if not device.is_cuda:
        return
    torch_stream = torch.cuda.current_stream(wp.device_to_torch(device))
    warp_stream = wp.get_stream(device)
    if warp_stream.cuda_stream == torch_stream.cuda_stream:
        return
    if warp_stream.owner and torch_stream.cuda_stream == 0:
        return
    wp.synchronize()


@wp.kernel
def raycast_kernel(
    mesh: wp.uint64,
    ray_starts_world: wp.array(dtype=wp.vec3),  # type: ignore[valid-type]
    ray_directions_world: wp.array(dtype=wp.vec3),  # type: ignore[valid-type]
    ray_hits_world: wp.array(dtype=wp.vec3),  # type: ignore[valid-type]
) -> None:
    tid = wp.tid()

    # NOTE: float()/int() wrappers are load-bearing in Warp kernels: a bare literal is
    # inferred as const, which cannot bind to mesh_query_ray's mutable float&/int& out-params.
    # UP018 (which strips these) is disabled for this file in pyproject.toml.
    t = float(0.0)  # hit distance along ray
    u = float(0.0)  # hit face barycentric u
    v = float(0.0)  # hit face barycentric v
    sign = float(0.0)  # hit face sign
    n = wp.vec3()  # hit face normal
    f = int(0)  # hit face index
    max_dist = float(1e6)  # max raycast disance
    # ray cast against the mesh
    if wp.mesh_query_ray(  # type: ignore[call-arg]
        mesh,
        ray_starts_world[tid],
        ray_directions_world[tid],
        max_dist,
        t,
        u,
        v,
        sign,
        n,
        f,
    ):
        ray_hits_world[tid] = ray_starts_world[tid] + t * ray_directions_world[tid]


def ray_cast(ray_starts_world: torch.Tensor, ray_directions_world: torch.Tensor, wp_mesh: wp.Mesh) -> torch.Tensor:
    """Performs ray casting on the terrain mesh.

    Args:
        ray_starts_world (Torch.tensor): The starting position of the ray.
        ray_directions_world (Torch.tensor): The ray direction.

    Returns:
        [Torch.tensor]: The ray hit position. Returns float('inf') for missed hits.
    """
    shape = ray_starts_world.shape
    ray_starts_world = ray_starts_world.view(-1, 3)
    ray_directions_world = ray_directions_world.view(-1, 3)
    num_rays = len(ray_starts_world)
    ray_starts_world_wp = from_torch_vec3(ray_starts_world, wp_mesh.device)
    ray_directions_world_wp = from_torch_vec3(ray_directions_world, wp_mesh.device)
    ray_hits_world = torch.full_like(ray_starts_world, float("inf"))
    # full_like preserves the checked layout and device, so this output only needs wrapping.
    ray_hits_world_wp = wp.from_torch(ray_hits_world, dtype=wp.vec3)
    wp.launch(
        kernel=raycast_kernel,
        dim=num_rays,
        inputs=[
            wp_mesh.id,
            ray_starts_world_wp,
            ray_directions_world_wp,
            ray_hits_world_wp,
        ],
        device=wp_mesh.device,
    )
    _order_before_torch(wp_mesh.device)
    return ray_hits_world.view(shape)


@wp.kernel
def nearest_point_kernel(
    mesh: wp.uint64,
    points: wp.array(dtype=wp.vec3),  # type: ignore[valid-type]
    mesh_points: wp.array(dtype=wp.vec3),  # type: ignore[valid-type]
) -> None:
    tid = wp.tid()

    max_dist = float(1e6)  # max raycast disance
    query = wp.mesh_query_point(mesh, points[tid], max_dist=max_dist)
    if not query.result:
        return

    # Evaluate the position of the nearest location found.
    mesh_points[tid] = wp.mesh_eval_position(
        mesh,
        query.face,
        query.u,
        query.v,
    )


def nearest_point(points: torch.Tensor, wp_mesh: wp.Mesh) -> torch.Tensor:
    """Find the nearest terrain-mesh position for each query point.

    Args:
        points (Torch.tensor): The query points.

    Returns:
        [Torch.tensor]: The nearest mesh positions. Returns float('inf') when no point is found.
    """
    shape = points.shape
    points = points.view(-1, 3)
    num_points = len(points)
    points_wp = from_torch_vec3(points, wp_mesh.device)
    mesh_points = torch.full_like(points, float("inf"))
    # full_like preserves the checked layout and device, so this output only needs wrapping.
    mesh_points_wp = wp.from_torch(mesh_points, dtype=wp.vec3)
    wp.launch(
        kernel=nearest_point_kernel,
        dim=num_points,
        inputs=[wp_mesh.id, points_wp, mesh_points_wp],
        device=wp_mesh.device,
    )
    _order_before_torch(wp_mesh.device)
    return mesh_points.view(shape)


def convert_to_wp_mesh(
    vertices: npt.NDArray[np.floating[Any]], triangles: npt.NDArray[np.integer[Any]], device: str
) -> wp.Mesh:
    return wp.Mesh(
        points=wp.array(vertices.astype(np.float32), dtype=wp.vec3, device=device),
        indices=wp.array(triangles.astype(np.int32).flatten(), dtype=int, device=device),
        # Built once and ray cast every step: favour query speed over build time.
        bvh_constructor="sah",
    )


_MISS = wp.constant(math.inf)


@wp.func
def nearest_mesh_hit(
    origin: wp.vec3,
    direction: wp.vec3,
    env: int,
    mesh_ids: wp.array(dtype=wp.uint64, ndim=2),  # type: ignore[valid-type]
    positions: wp.array(dtype=wp.vec3, ndim=2),  # type: ignore[valid-type]
    orientations: wp.array(dtype=wp.quat, ndim=2),  # type: ignore[valid-type]
    max_distance: float,
) -> float:
    """Intersect one ray with the selected environment's positioned meshes."""
    nearest = float(max_distance)
    hit_distance = float(_MISS)
    for mesh in range(mesh_ids.shape[1]):
        mesh_id = mesh_ids[env % mesh_ids.shape[0], mesh]
        if mesh_id == wp.uint64(0):
            continue
        orientation = orientations[env, mesh]
        local_origin = wp.vec3(wp.quat_rotate_inv(orientation, origin - positions[env, mesh]))
        local_direction = wp.vec3(wp.quat_rotate_inv(orientation, direction))
        # Warp's mutable mesh-query out-parameters cannot use inferred constants.
        t = float(0.0)
        u = float(0.0)
        v = float(0.0)
        sign = float(0.0)
        normal = wp.vec3()
        face = wp.int32(0)
        if wp.mesh_query_ray(  # type: ignore[call-arg]
            mesh_id, local_origin, local_direction, nearest, t, u, v, sign, normal, face
        ):
            nearest = t
            hit_distance = t
    return hit_distance


@wp.kernel(enable_backward=False)
def _cast_distances(
    origins: wp.array(dtype=wp.vec3, ndim=2),  # type: ignore[valid-type]
    directions: wp.array(dtype=wp.vec3, ndim=2),  # type: ignore[valid-type]
    env_ids: wp.array(dtype=wp.int32),  # type: ignore[valid-type]
    mesh_ids: wp.array(dtype=wp.uint64, ndim=2),  # type: ignore[valid-type]
    positions: wp.array(dtype=wp.vec3, ndim=2),  # type: ignore[valid-type]
    orientations: wp.array(dtype=wp.quat, ndim=2),  # type: ignore[valid-type]
    max_distance: float,
    distances: wp.array(dtype=wp.float32, ndim=2),  # type: ignore[valid-type]
) -> None:
    # The Warp stub also permits 1D launches. These variables are int32 in our 2D launch.
    row = wp.int32(0)
    ray = wp.int32(0)
    row, ray = wp.tid()  # type: ignore[misc]
    env = env_ids[row]
    distances[row, ray] = nearest_mesh_hit(
        origins[row, ray], directions[row, ray], env, mesh_ids, positions, orientations, max_distance
    )


def mesh_ray_distances(
    origins: torch.Tensor,
    directions: torch.Tensor,
    env_ids: torch.Tensor,
    mesh_ids: Any,
    positions: torch.Tensor,
    orientations_xyzw: torch.Tensor,
    max_distance: float,
) -> torch.Tensor:
    """Cast world-space rays against the meshes and poses for each selected environment."""
    device = positions.device
    lengths = directions.shape[:2]
    if not lengths.numel() or not mesh_ids.shape[1]:
        return torch.full(lengths, math.inf, dtype=torch.float32, device=device)
    origins = origins.to(device=device, dtype=torch.float32).expand(directions.shape).contiguous()
    directions = directions.to(device=device, dtype=torch.float32).contiguous()
    env_ids = env_ids.to(device=device, dtype=torch.int32).contiguous()
    distances = torch.empty(lengths, dtype=torch.float32, device=device)
    stream = wp.stream_from_torch(torch.cuda.current_stream(device)) if device.type == "cuda" else None
    wp.launch(
        _cast_distances,
        dim=distances.shape,
        inputs=[
            from_torch_vec3(origins, mesh_ids.device),
            from_torch_vec3(directions, mesh_ids.device),
            wp.from_torch(env_ids),
            mesh_ids,
            from_torch_vec3(positions, mesh_ids.device),
            wp.from_torch(orientations_xyzw, dtype=wp.quat),
            max_distance,
        ],
        outputs=[wp.from_torch(distances)],
        device=mesh_ids.device,
        stream=stream,
    )
    return distances
