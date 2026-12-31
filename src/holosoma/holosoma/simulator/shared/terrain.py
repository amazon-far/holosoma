"""Terrain generation and management"""

from __future__ import annotations

import pathlib
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import trimesh

from holosoma.config_types.terrain import TerrainTermCfg
from holosoma.simulator.shared.heightfield import TerrainTileGenerator
from holosoma.simulator.shared.terrain_types import TerrainInterface
from holosoma.utils import terrain_utils
from holosoma.utils.path import resolve_data_file_path


class Terrain(TerrainInterface):
    """Procedural terrain generator

    This class generates heightfield-based terrains with various types of obstacles,
    slopes, and challenging features. Supports random terrain generation. The terrain
    is represented as a 2D heightfield that can be converted to trimesh format for
    physics simulation.

    The terrain system divides the world into a grid of sub-terrains, each containing
    a different terrain type or difficulty level. Robots can be spawned at specific
    locations within this grid for training or evaluation.
    """

    def __init__(self, cfg: TerrainTermCfg, num_robots: int) -> None:
        """Initialize the terrain generator.

        Parameters
        ----------
        cfg : TerrainConfig
            Terrain configuration object. See TerrainConfig for detailed parameter documentation.
        num_robots : int
            Number of robots that will use this terrain (affects layout planning).
        """
        self._cfg: TerrainTermCfg = cfg
        self._num_robots: int = num_robots
        self._type = self._cfg.mesh_type

        self._num_rows: int = int(max(1, self._cfg.num_rows * self._cfg.scale_factor))
        self._num_cols: int = int(max(1, self._cfg.num_cols * self._cfg.scale_factor))

        self._env_length: int = max(1, int(self._cfg.terrain_length * self._cfg.scale_factor))
        self._env_width: int = max(1, int(self._cfg.terrain_width * self._cfg.scale_factor))

        if self._type in ["none"]:
            # a fully-managed terrain isn't supported for these types, so just return
            return

        if self._type == "load_obj":
            mesh = self._initialize_obj_config()
        else:
            mesh = self._initialize_terrain_config()

        self._mesh: trimesh.Trimesh = mesh

    def _initialize_obj_config(self) -> trimesh.Trimesh:
        terrain_path = pathlib.Path(resolve_data_file_path(self._cfg.obj_file_path))
        print(f"[INFO] Loading custom terrain from: {terrain_path}")
        if not terrain_path.is_file():
            raise FileNotFoundError(f"Triangle mesh file not found: {terrain_path}")
        base = trimesh.load(str(terrain_path), process=False)
        if isinstance(base, trimesh.Scene):
            base = base.to_mesh()
        if not isinstance(base, trimesh.Trimesh) or not base.vertices.size or not base.faces.size:
            raise ValueError(f"Triangle mesh asset has no mesh faces: {terrain_path}")

        print(
            f"[INFO] Loaded terrain mesh from obj file with {len(base.vertices)} vertices and {len(base.faces)} faces"
        )

        gap = 1e-4  # keeps tiles “kissing” without intersecting
        stride = (base.bounds[1] - base.bounds[0]) + gap

        tiles = []
        for r in range(self._num_rows):
            for c in range(self._num_cols):
                tile = base.copy()
                tile.apply_translation([c * stride[0], r * stride[1], 0.0])
                tiles.append(tile)

        return cast("trimesh.Trimesh", trimesh.util.concatenate(tiles))

    def _initialize_terrain_config(self) -> trimesh.Trimesh:
        terrain_config = self._cfg.terrain_config
        if self._type == "plane":
            assert len(terrain_config) == 0, "Plane terrain does not support terrain_config"
            terrain_config = {"flat": 1.0}

        # Filter out terrain types with 0.0 probability to avoid generating them
        terrain_config = {k: v for k, v in terrain_config.items() if v > 0.0}
        assert len(terrain_config) > 0, "At least one terrain type must have non-zero probability"

        self._terrain_types: list[str] = list(terrain_config.keys())
        self._terrain_proportions: list[float] = list(terrain_config.values())
        self._proportions: list[float] = [
            np.sum(self._terrain_proportions[: i + 1]) for i in range(len(self._terrain_proportions))
        ]
        self._slope_threshold: float = self._cfg.slope_treshold * self._cfg.scale_factor

        self._border_size: float = self._cfg.border_size * self._cfg.scale_factor
        self._num_sub_terrains: int = self._num_rows * self._num_cols
        self._env_origins: npt.NDArray[np.float64] = np.zeros((self._num_rows, self._num_cols, 3))

        # don't apply scale factor to horizontal scale, it's applied indirectly through other params
        self._horizontal_scale: float = self._cfg.horizontal_scale

        # apply scale factor so vertical scale is proportional to horizontal scaling
        self._vertical_scale: float = self._cfg.vertical_scale * self._cfg.scale_factor

        self._width_per_env_pixels: int = int(self._env_width / self._horizontal_scale)
        self._length_per_env_pixels: int = int(self._env_length / self._horizontal_scale)

        self._border: int = max(1, int(self._border_size / self._horizontal_scale))
        self._tot_cols: int = max(1, int(self._num_cols * self._width_per_env_pixels + 2 * self._border))
        self._tot_rows: int = max(1, int(self._num_rows * self._length_per_env_pixels + 2 * self._border))

        self._total_width: float = self._num_cols * self._env_width + 2 * self._border_size
        self._total_length: float = self._num_rows * self._env_length + 2 * self._border_size

        self._height_field_raw: npt.NDArray[np.int16] = np.zeros((self._tot_rows, self._tot_cols), dtype=np.int16)
        self._tile_generator = TerrainTileGenerator(self._cfg)
        self.randomized_terrain()

        vertices, triangles = terrain_utils.convert_heightfield_to_trimesh(
            self._height_field_raw, self._horizontal_scale, self._vertical_scale, self._slope_threshold
        )
        # The heightfield grid has no duplicate vertices, so trimesh's merge pass is skipped.
        mesh: trimesh.Trimesh = trimesh.Trimesh(vertices=vertices, faces=triangles, process=False)
        mesh.vertices[..., :2] -= self._border_size
        return mesh

    @property
    def env_origin_grid(self) -> npt.NDArray[np.floating[Any]]:
        """Per-tile origins, [num_rows, num_cols, 3]. OBJ terrains have no ``_env_origins``."""
        if self._type == "load_obj":
            return self._get_load_obj_env_origin_grid()
        return self._env_origins

    def sample_env_origins(self) -> npt.NDArray[np.float64]:
        origin_grid = self.env_origin_grid
        terrain_levels = np.random.randint(0, self._num_rows, (self._num_robots,))
        terrain_types: npt.NDArray[np.int32] = np.floor_divide(
            np.arange(self._num_robots),
            (self._num_robots / self._num_cols),
        ).astype(np.int32)
        return cast("npt.NDArray[np.float64]", origin_grid[terrain_levels, terrain_types])

    @property
    def mesh(self) -> trimesh.Trimesh:
        return self._mesh

    def _get_load_obj_env_origin_grid(self) -> npt.NDArray[np.float32]:
        grid = getattr(self, "_load_obj_origin_grid", None)
        if grid is None:
            grid = self._build_load_obj_env_origin_grid()
            self._load_obj_origin_grid = grid
        return grid

    def _build_load_obj_env_origin_grid(self) -> npt.NDArray[np.float32]:
        """Compute per-tile origins for OBJ terrains."""
        if not hasattr(self, "_mesh"):
            raise RuntimeError("Mesh must be initialized before computing load_obj env origins.")

        bounds = self._mesh.bounds.astype(np.float64)
        min_corner, max_corner = bounds
        span = max_corner - min_corner
        eps = 1e-9
        tile_length = span[0] / max(self._num_rows, 1)
        tile_width = span[1] / max(self._num_cols, 1)
        if tile_length <= eps or tile_width <= eps:
            raise ValueError("Loaded OBJ mesh must span positive X and Y extents to place env origins.")

        row_centers = min_corner[0] + (np.arange(self._num_rows) + 0.5) * tile_length
        col_centers = min_corner[1] + (np.arange(self._num_cols) + 0.5) * tile_width
        grid_x, grid_y = np.meshgrid(row_centers, col_centers, indexing="ij")

        heights: npt.NDArray[np.float64] = np.full((self._num_rows, self._num_cols), min_corner[2], dtype=np.float64)
        vertices = self._mesh.vertices
        if vertices.size > 0:
            row_indices = np.clip(
                ((vertices[:, 0] - min_corner[0]) / tile_length).astype(np.int64), 0, self._num_rows - 1
            )
            col_indices = np.clip(
                ((vertices[:, 1] - min_corner[1]) / tile_width).astype(np.int64), 0, self._num_cols - 1
            )
            np.maximum.at(heights, (row_indices, col_indices), vertices[:, 2])

        return np.stack(
            (
                grid_x.astype(np.float32, copy=False),
                grid_y.astype(np.float32, copy=False),
                heights.astype(np.float32, copy=False),
            ),
            axis=-1,
        )

    def randomized_terrain(self) -> None:
        """Generate randomized terrain layout with mixed terrain types.

        Creates a grid of sub-terrains where each cell is randomly assigned
        a terrain type based on the configured proportions. Difficulty levels
        are also randomly assigned except for slope terrains which use
        progressive difficulty based on row position.
        """
        proportions = np.array(self._terrain_proportions) / np.sum(self._terrain_proportions)
        for k in range(self._num_sub_terrains):
            print(f"generating randomized terrains {k} / {self._num_sub_terrains}     ", end="\r")
            # Env coordinates in the world
            (i, j) = np.unravel_index(k, (self._num_rows, self._num_cols))

            terrain_type = np.random.choice(self._terrain_types, p=proportions)
            difficulty = np.random.choice([0.5, 0.75, 0.9])
            if terrain_type in {"smooth_slope", "rough_slope", "slope"}:
                difficulty = i / self._num_rows
            terrain = self.make_terrain(terrain_type, difficulty)
            self.add_terrain_to_map(terrain, int(i), int(j))
        print("\n generated all randomized terrains!")

    def make_terrain(self, terrain_type: str, difficulty: float) -> Any:
        """Create a single sub-terrain of the specified type and difficulty.

        Parameters
        ----------
        terrain_type : str
            Type of terrain to generate (e.g., "flat", "rough", "slope", "stairs").
        difficulty : float
            Difficulty level in range [0, 1] where 0 is easiest and 1 is hardest.

        Returns
        -------
        terrain_utils.SubTerrain
            Generated sub-terrain object with populated heightfield data.
        """
        return self._tile_generator.generate(
            terrain_type,
            difficulty,
            width=self._length_per_env_pixels,
            length=self._width_per_env_pixels,
            vertical_scale=self._vertical_scale,
            horizontal_scale=self._horizontal_scale,
        )

    def add_terrain_to_map(self, terrain: Any, row: int, col: int) -> None:
        """Add a sub-terrain to the global heightfield map at specified position.

        Parameters
        ----------
        terrain : terrain_utils.SubTerrain
            Sub-terrain object to add to the global map.
        row : int
            Row index in the terrain grid where to place the sub-terrain.
        col : int
            Column index in the terrain grid where to place the sub-terrain.
        """
        i = row
        j = col
        # map coordinate system
        start_x = self._border + i * self._length_per_env_pixels
        end_x = self._border + (i + 1) * self._length_per_env_pixels
        start_y = self._border + j * self._width_per_env_pixels
        end_y = self._border + (j + 1) * self._width_per_env_pixels
        self._height_field_raw[start_x:end_x, start_y:end_y] = terrain.height_field_raw

        # Origin is center of the tile, not the corner.
        env_origin_x = (i + 0.5) * self._env_length
        env_origin_y = (j + 0.5) * self._env_width

        x1 = int((self._env_length / 2.0 - 0.5) / terrain.horizontal_scale)
        x2 = int((self._env_length / 2.0 + 0.5) / terrain.horizontal_scale)
        y1 = int((self._env_width / 2.0 - 0.5) / terrain.horizontal_scale)
        y2 = int((self._env_width / 2.0 + 0.5) / terrain.horizontal_scale)
        env_origin_z = np.max(terrain.height_field_raw[x1:x2, y1:y2]) * terrain.vertical_scale
        self._env_origins[i, j] = [env_origin_x, env_origin_y, env_origin_z]
