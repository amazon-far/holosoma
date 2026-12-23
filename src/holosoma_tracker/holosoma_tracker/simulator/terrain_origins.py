"""IsaacSim of the Holosoma trackers: environment origins from the terrain term.

The core IsaacSim places environments on its own ``env_spacing`` grid. On tiled terrain the origins must be the tile
origins the terrain term sampled, so this simulator writes them into the scene after it is built.

The simulator application can leave another GPU current on a multi-GPU node; the simulator makes its own device current
before it builds anything, so code that allocates on ``torch.device("cuda")`` uses this rank's GPU.

The class keeps the name ``IsaacSim``: the simulator type is derived from the class name.
"""

from __future__ import annotations

from typing import Any

import torch
from loguru import logger

from holosoma.simulator.isaacsim.isaacsim import IsaacSim as CoreIsaacSim


class IsaacSim(CoreIsaacSim):
    """IsaacSim at the terrain term's environment origins (module docstring)."""

    def __init__(self, tyro_config: Any, terrain_manager: Any, device: str, hooks: Any) -> None:
        if str(device).startswith("cuda"):
            torch.cuda.set_device(device)
        super().__init__(tyro_config, terrain_manager, device, hooks)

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


__all__ = ["IsaacSim"]
