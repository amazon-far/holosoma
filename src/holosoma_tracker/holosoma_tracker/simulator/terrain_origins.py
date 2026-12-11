"""IsaacSim of the Holosoma trackers: environment origins from the terrain term, mesh terrain friction by product.

The core IsaacSim places environments on its own ``env_spacing`` grid. On tiled terrain the origins must be the tile
origins the terrain term sampled, so this simulator writes them into the scene after it is built.

The mesh terrain's physics material combines friction and restitution with the robot's material by multiplication, as
the core plane terrain does (``multiplied_mesh_terrain_material``).

The simulator application can leave another GPU current on a multi-GPU node; the simulator makes its own device current
before it builds anything, so code that allocates on ``torch.device("cuda")`` uses this rank's GPU.

The class keeps the name ``IsaacSim``: the simulator type is derived from the class name.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch
from loguru import logger

from holosoma.simulator.isaacsim.isaacsim import IsaacSim as CoreIsaacSim


@contextmanager
def multiplied_mesh_terrain_material() -> Iterator[None]:
    """Within the block, the core mesh terrain material combines friction and restitution by multiplication."""
    from holosoma.simulator.isaacsim import scene_fixtures

    original = scene_fixtures.create_prim_from_mesh

    def create_prim_from_mesh(*args: Any, physics_material: Any = None, **kwargs: Any) -> Any:
        if physics_material is not None:
            physics_material = dataclasses.replace(
                physics_material, friction_combine_mode="multiply", restitution_combine_mode="multiply"
            )
        return original(*args, physics_material=physics_material, **kwargs)

    scene_fixtures.create_prim_from_mesh = create_prim_from_mesh
    try:
        yield
    finally:
        scene_fixtures.create_prim_from_mesh = original


class IsaacSim(CoreIsaacSim):
    """IsaacSim at the terrain term's environment origins, mesh terrain friction by product (module docstring)."""

    def __init__(self, tyro_config: Any, terrain_manager: Any, device: str, hooks: Any) -> None:
        if str(device).startswith("cuda"):
            torch.cuda.set_device(device)
        super().__init__(tyro_config, terrain_manager, device, hooks)

    def _setup_scene(self) -> None:
        with multiplied_mesh_terrain_material():
            super()._setup_scene()

    def create_envs(  # type: ignore[override]
        self, num_envs: int, env_origins: torch.Tensor, base_init_state: torch.Tensor
    ) -> Any:
        result = super().create_envs(num_envs, env_origins, base_init_state)
        scene_origins = self.scene.env_origins
        if scene_origins.shape != env_origins.shape:
            raise RuntimeError(
                f"terrain origins {tuple(env_origins.shape)} do not match the scene's {tuple(scene_origins.shape)}"
            )
        terrain_origins = env_origins.to(device=scene_origins.device, dtype=scene_origins.dtype)
        if not bool(torch.isfinite(terrain_origins).all()):
            raise RuntimeError("the terrain origins contain non-finite values")
        scene_origins.copy_(terrain_origins)
        logger.info(f"Placed {num_envs} environments at the terrain origins")
        return result


__all__ = ["IsaacSim", "multiplied_mesh_terrain_material"]
