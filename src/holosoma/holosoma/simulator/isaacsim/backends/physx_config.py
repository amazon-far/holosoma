"""Shared PhysX scene configuration."""

from __future__ import annotations

from typing import Any

GPU_MAX_RIGID_PATCH_COUNT = 10 * 2**15


def physx_scene_kwargs(config: Any) -> dict[str, Any]:
    """Map Holosoma's PhysX scene policy to the SDK fields."""
    return {
        "bounce_threshold_velocity": config.bounce_threshold_velocity,
        "solver_type": config.solver_type,
        "max_position_iteration_count": config.num_position_iterations,
        "max_velocity_iteration_count": config.num_velocity_iterations,
        "gpu_max_rigid_patch_count": GPU_MAX_RIGID_PATCH_COUNT,
    }
