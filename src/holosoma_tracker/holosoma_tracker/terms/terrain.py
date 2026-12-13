"""Low-amplitude rough terrain of the Holosoma trackers (Isaac Lab terrain generator; IsaacSim only).

A grid of ``num_rows`` x ``num_cols`` tiles of ``terrain_length`` x ``terrain_width`` meters: random grids of boxes
and uniform-noise height fields, both with heights in ``amplitude_range``, in the ``terrain_config`` proportions.
Environments start on a random row among the first ``MAX_INIT_LEVEL + 1`` and on a column set by their index.

The generator's sub-terrain functions allocate and draw on ``torch.device("cuda")``, the process's current CUDA device,
not on the device they are given; on a multi-GPU node the simulator application can leave another GPU current. The
tiles are generated with the term's own device current, so every rank draws them on its own GPU from its own stream.
"""

from __future__ import annotations

import contextlib
from typing import Any

import isaaclab.terrains as terrain_gen
import numpy as np
import numpy.typing as npt
import torch
import trimesh
from isaaclab.terrains import TerrainGenerator
from isaaclab.terrains.terrain_generator_cfg import TerrainGeneratorCfg

from holosoma.config_types.terrain import TerrainTermCfg
from holosoma.managers.terrain.base import TerrainTermBase
from holosoma.managers.terrain.terms.locomotion import TerrainLocomotion
from holosoma.simulator.shared.terrain import Terrain
from holosoma.utils import warp_utils

MAX_INIT_LEVEL = 10
BOX_GRID_WIDTH = 0.45
NOISE_STEP = 0.02
NOISE_BORDER_WIDTH = 0.25


class IsaacLabRoughTerrain(Terrain):
    """The terrain tiles of Isaac Lab's ``TerrainGenerator`` behind the core ``Terrain`` interface."""

    def __init__(self, cfg: TerrainTermCfg, num_robots: int, device: str) -> None:
        unknown = set(cfg.terrain_config) - {"boxes", "random_rough"}
        if unknown:
            raise ValueError(f"the rough terrain supports 'boxes' and 'random_rough' tiles, got {sorted(unknown)}")
        heights = (float(cfg.amplitude_range[0]), float(cfg.amplitude_range[1]))
        torch_device = torch.device(device)
        current = torch.cuda.device(torch_device) if torch_device.type == "cuda" else contextlib.nullcontext()
        with current:
            generator = self._generate(cfg, heights, device)
        self._cfg = cfg
        self._mesh = generator.terrain_mesh
        self._env_origins = generator.terrain_origins.astype(np.float32, copy=False)
        self._num_rows = int(generator.cfg.num_rows)
        self._num_cols = int(generator.cfg.num_cols)
        self._num_robots = int(num_robots)
        self._max_init_level = min(MAX_INIT_LEVEL, self._num_rows - 1)

    @staticmethod
    def _generate(cfg: TerrainTermCfg, heights: tuple[float, float], device: str) -> TerrainGenerator:
        return TerrainGenerator(
            TerrainGeneratorCfg(
                size=(cfg.terrain_length, cfg.terrain_width),
                border_width=float(cfg.border_size),
                num_rows=cfg.num_rows,
                num_cols=cfg.num_cols,
                horizontal_scale=cfg.horizontal_scale,
                vertical_scale=cfg.vertical_scale,
                slope_threshold=cfg.slope_treshold,
                use_cache=False,
                sub_terrains={
                    "boxes": terrain_gen.MeshRandomGridTerrainCfg(
                        proportion=cfg.terrain_config.get("boxes", 0.0),
                        grid_width=BOX_GRID_WIDTH,
                        grid_height_range=heights,
                        platform_width=cfg.platform_size,
                    ),
                    "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
                        proportion=cfg.terrain_config.get("random_rough", 0.0),
                        noise_range=heights,
                        noise_step=NOISE_STEP,
                        border_width=NOISE_BORDER_WIDTH,
                    ),
                },
            ),
            device=device,
        )

    @property
    def mesh(self) -> trimesh.Trimesh:
        return self._mesh

    @property
    def env_origin_grid(self) -> npt.NDArray[np.floating[Any]]:
        return self._env_origins

    def sample_env_origins(self) -> npt.NDArray[np.float64]:
        levels = np.random.randint(0, self._max_init_level + 1, size=self._num_robots)
        columns = np.floor_divide(np.arange(self._num_robots), self._num_robots / self._num_cols).astype(np.int32)
        origins: npt.NDArray[np.float64] = self._env_origins[levels, columns]
        return origins


class RoughTerrainLocomotion(TerrainLocomotion):
    """Terrain term on ``IsaacLabRoughTerrain``."""

    def __init__(self, cfg: Any, env: Any) -> None:
        TerrainTermBase.__init__(self, cfg, env)
        self._terrain = IsaacLabRoughTerrain(self._cfg, self.num_envs, self.device)
        self._warp_mesh = warp_utils.convert_to_wp_mesh(
            self._terrain.mesh.vertices, self._terrain.mesh.faces, self.device
        )
        self._env_origins = torch.zeros(self.num_envs, 3, device=self.device, requires_grad=False)
        self._get_env_origins()


__all__ = ["IsaacLabRoughTerrain", "RoughTerrainLocomotion"]
