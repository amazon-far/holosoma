# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.

"""Generate heightfields and sample heights for scenes and terrain."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from functools import partial
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import trimesh

from holosoma.utils import terrain_utils
from holosoma.utils.safe_torch_import import torch
from holosoma.utils.sampler import STAGE_SETUP, TermSampler
from holosoma.utils.terrain_utils import SubTerrain, convert_heightfield_to_trimesh, heightfield_vertices

if TYPE_CHECKING:
    from holosoma.config_types.scene import HeightfieldConfig
    from holosoma.config_types.terrain import TerrainTermCfg


HEIGHT_RAY_OFFSET = (0.0, 0.0, 0.25)


def sample_heightfield(config: HeightfieldConfig, actor_name: str, training_seed: int, env_id: int) -> SubTerrain:
    """Sample one tile using the training seed, actor name, and environment ID."""
    sampler = TermSampler.bind(training_seed, f"scene.heightfields.{actor_name}", STAGE_SETUP)
    variant = env_id if config.per_environment else 0
    # Seed the NumPy stream that the existing terrain generators use.
    seed_words = sampler.draw_int(0, 65_535, env_ids=torch.tensor([variant], device="cpu"), coords=(range(4),))
    rng = np.random.RandomState(seed_words.numpy()[0].astype(np.uint32))
    intervals = round(config.size / config.horizontal_scale)
    tile = SubTerrain(
        width=intervals + 1,
        length=intervals + 1,
        vertical_scale=config.vertical_scale,
        horizontal_scale=config.size / intervals,
    )
    config.generator.generate(tile, rng, difficulty=1.0)
    return tile


def heightfield_mesh(field: SubTerrain, slope_threshold: float) -> trimesh.Trimesh:
    """Triangulate a heightfield around its local XY origin."""
    vertices, triangles = convert_heightfield_to_trimesh(
        field.height_field_raw, field.horizontal_scale, field.vertical_scale, slope_threshold
    )
    _center_vertices(vertices, field)
    return trimesh.Trimesh(vertices=vertices, faces=triangles, process=False)


def centered_heightfield_vertices(field: SubTerrain, slope_threshold: float) -> npt.NDArray[np.float32]:
    """Build a variant's vertices for a scene actor that already has the grid topology."""
    vertices = heightfield_vertices(
        field.height_field_raw, field.horizontal_scale, field.vertical_scale, slope_threshold
    )
    _center_vertices(vertices, field)
    return vertices


def _center_vertices(vertices: npt.NDArray[np.float32], field: SubTerrain) -> None:
    vertices[:, 0] -= (field.width - 1) * field.horizontal_scale / 2
    vertices[:, 1] -= (field.length - 1) * field.horizontal_scale / 2


def height_grid(spacing: float, radius: float, device: str) -> torch.Tensor:
    """Return a symmetric XY grid about the origin, with one row per sample."""
    count = int(2 * radius / spacing) + 1
    if count % 2 == 0:
        count += 1
    return sampling_grid(count, spacing, device)


def sampling_grid(count: int, spacing: float, device: str) -> torch.Tensor:
    """Return an XY grid with ``count`` points on each axis."""
    extent = (count - 1) * spacing / 2
    points = torch.linspace(-extent, extent, count, device=device)
    x, y = torch.meshgrid(points, points, indexing="ij")
    return torch.stack((x, y, torch.zeros_like(x)), dim=-1).reshape(-1, 3)


def interquartile_mean(values: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Average the same sorted band as the locomotion height reward."""
    count = values.shape[dim]
    if count == 1:
        return values.squeeze(dim)
    sorted_values = values.sort(dim=dim).values
    start = max(1, count // 4)
    stop = min(count - 1, 3 * count // 4)
    return sorted_values.narrow(dim, start, stop - start + 1).mean(dim=dim)


class TerrainTileGenerator:
    """Adapt legacy terrain settings to the shared tile shapes."""

    def __init__(self, cfg: TerrainTermCfg) -> None:
        self._shapes: dict[str, Callable[[terrain_utils.SubTerrain, float], None]] = {
            "flat": flat_terrain,
            "rough": rough_terrain,
            "smooth_slope": partial(smooth_slope_terrain, max_slope=cfg.max_slope, platform_size=cfg.platform_size),
            "rough_slope": partial(
                rough_slope_terrain,
                max_slope=cfg.max_slope,
                platform_size=cfg.platform_size,
                amplitude_range=cfg.amplitude_range,
            ),
            "smooth_stairs": partial(
                smooth_stairs_terrain, platform_size=cfg.platform_size, step_width_range=cfg.step_width_range
            ),
            "rough_stairs": partial(
                rough_stairs_terrain,
                platform_size=cfg.platform_size,
                step_width_range=cfg.step_width_range,
                amplitude_range=cfg.amplitude_range,
            ),
            "slope": partial(slope_terrain, max_slope=cfg.max_slope),
            "low_obstacles": low_obstacles_terrain,
            "gap": partial(gap_terrain, platform_size=cfg.platform_size),
            "stepping_stone": partial(stepping_stone_terrain, platform_size=cfg.platform_size),
        }

    def generate(
        self,
        kind: str,
        difficulty: float,
        *,
        width: int,
        length: int,
        vertical_scale: float,
        horizontal_scale: float,
    ) -> terrain_utils.SubTerrain:
        terrain = terrain_utils.SubTerrain(
            "terrain", width=width, length=length, vertical_scale=vertical_scale, horizontal_scale=horizontal_scale
        )
        self._shapes[kind](terrain, difficulty)
        return terrain


def flat_terrain(terrain: terrain_utils.SubTerrain, difficulty: float) -> None:
    """Create a completely flat terrain with zero height everywhere.

    Parameters
    ----------
    terrain : terrain_utils.SubTerrain
        Terrain object with `height_field_raw` attribute to modify.
    difficulty : float
        Difficulty level in range [0, 1], unused for flat terrain.
    """
    terrain.height_field_raw[:] = 0.0


def rough_terrain(
    terrain: terrain_utils.SubTerrain, difficulty: float, *, rng: np.random.RandomState | None = None
) -> None:
    """Generate rough terrain with random height variations below ground level.

    Creates uniform random heights between -max_height and -0.025 meters,
    where max_height increases with difficulty. All terrain is below ground level.

    Parameters
    ----------
    terrain : terrain_utils.SubTerrain
        Terrain object with `height_field_raw` and `vertical_scale` attributes.
    difficulty : float
        Difficulty level in range [0, 1], controls maximum height variation.
    """
    random = np.random if rng is None else rng
    max_height = 0.025 * difficulty / 0.9
    terrain.height_field_raw = (
        random.uniform(-max_height * 2 - 0.025, -0.025, terrain.height_field_raw.shape) / terrain.vertical_scale
    )


def smooth_slope_terrain(
    terrain: terrain_utils.SubTerrain,
    difficulty: float,
    *,
    max_slope: float,
    platform_size: float,
    rng: np.random.RandomState | None = None,
) -> None:
    """Generate a smooth sloped terrain using pyramid slope pattern.

    Creates a sloped terrain where the slope angle increases with difficulty.
    Randomly chooses between upward and downward slopes. Uses terrain_utils
    to create a pyramid-shaped slope with a central platform.

    Parameters
    ----------
    terrain : terrain_utils.SubTerrain
        Terrain object with `height_field_raw` attribute to modify.
    difficulty : float
        Difficulty level in range [0, 1], controls slope steepness.
    """
    random = np.random if rng is None else rng
    slope = difficulty * max_slope
    random_01 = random.randint(0, 2)
    down = random_01 * 2 - 1
    slope *= down
    terrain_utils.pyramid_sloped_terrain(terrain, slope=slope, platform_size=platform_size)


def rough_slope_terrain(
    terrain: terrain_utils.SubTerrain,
    difficulty: float,
    *,
    max_slope: float,
    platform_size: float,
    amplitude_range: Sequence[float],
    noise_spacing: float = 0.2,
    rng: np.random.RandomState | None = None,
) -> None:
    """Generate a rough sloped terrain with random height variations on the slope.

    First creates a pyramid-shaped slope (same as smooth_slope_terrain),
    then adds random uniform terrain variations on top. The amplitude of
    roughness is randomly chosen from the configured amplitude range.

    Parameters
    ----------
    terrain : terrain_utils.SubTerrain
        Terrain object with `height_field_raw` attribute to modify.
    difficulty : float
        Difficulty level in range [0, 1], controls slope steepness.
    """
    random = np.random if rng is None else rng
    slope = difficulty * max_slope
    amplitude = random.uniform(amplitude_range[0], amplitude_range[1])
    random_01 = random.randint(0, 2)
    down = random_01 * 2 - 1
    slope *= down
    terrain_utils.pyramid_sloped_terrain(terrain, slope=slope, platform_size=platform_size)
    terrain_utils.random_uniform_terrain(
        terrain,
        min_height=-amplitude,
        max_height=amplitude,
        step=terrain.vertical_scale,
        downsampled_scale=noise_spacing,
        rng=rng,
    )


def smooth_stairs_terrain(
    terrain: terrain_utils.SubTerrain,
    difficulty: float,
    *,
    platform_size: float,
    step_width_range: Sequence[float],
    rng: np.random.RandomState | None = None,
) -> None:
    """Generate smooth stair terrain with increasing step height based on difficulty.

    Creates pyramid-shaped stairs with random step width from configured range
    and step height that increases with difficulty (0.05m to 0.23m). Randomly
    chooses between upward and downward stairs. Uses terrain_utils to create
    the stair pattern with a central platform.

    Parameters
    ----------
    terrain : terrain_utils.SubTerrain
        Terrain object with `height_field_raw` attribute to modify.
    difficulty : float
        Difficulty level in range [0, 1], controls step height.
    """
    random = np.random if rng is None else rng
    step_width = random.uniform(step_width_range[0], step_width_range[1])
    step_height = 0.05 + 0.18 * difficulty
    random_01 = random.randint(0, 2)
    down = random_01 * 2 - 1
    step_height *= down
    terrain_utils.pyramid_stairs_terrain(
        terrain, step_width=step_width, step_height=step_height, platform_size=platform_size
    )


def rough_stairs_terrain(
    terrain: terrain_utils.SubTerrain,
    difficulty: float,
    *,
    platform_size: float,
    step_width_range: Sequence[float],
    amplitude_range: Sequence[float],
    noise_spacing: float = 0.2,
    rng: np.random.RandomState | None = None,
) -> None:
    """Generate rough stair terrain with random height variations on the stairs.

    First creates pyramid-shaped stairs (same as smooth_stairs_terrain),
    then adds random uniform terrain variations on top. The amplitude of
    roughness is randomly chosen from the configured amplitude range.
    Step height increases with difficulty and can be positive or negative.

    Parameters
    ----------
    terrain : terrain_utils.SubTerrain
        Terrain object with `height_field_raw` attribute to modify.
    difficulty : float
        Difficulty level in range [0, 1], controls step height.
    """
    random = np.random if rng is None else rng
    step_width = random.uniform(step_width_range[0], step_width_range[1])
    step_height = 0.05 + 0.18 * difficulty
    amplitude = random.uniform(amplitude_range[0], amplitude_range[1])
    random_01 = random.randint(0, 2)
    down = random_01 * 2 - 1
    step_height *= down
    terrain_utils.pyramid_stairs_terrain(
        terrain, step_width=step_width, step_height=step_height, platform_size=platform_size
    )
    terrain_utils.random_uniform_terrain(
        terrain,
        min_height=-amplitude,
        max_height=amplitude,
        step=terrain.vertical_scale,
        downsampled_scale=noise_spacing,
        rng=rng,
    )


def slope_terrain(terrain: terrain_utils.SubTerrain, difficulty: float, *, max_slope: float) -> None:
    """Generate a linear slope terrain with peak in the middle.

    Creates a terrain that slopes up linearly from left to center, then
    slopes down linearly from center to right, forming a triangular ridge.
    The slope steepness increases with difficulty. This is different from
    the pyramid slopes as it creates smooth linear transitions.

    Parameters
    ----------
    terrain : terrain_utils.SubTerrain
        Terrain object with `width`, `length`, `horizontal_scale`, `vertical_scale`,
        and `height_field_raw` attributes.
    difficulty : float
        Difficulty level in range [0, 1], controls slope steepness.
    """
    slope = difficulty * max_slope
    midpoint = terrain.width // 2
    max_height = int(slope * (terrain.horizontal_scale / terrain.vertical_scale) * midpoint)
    distance_from_edge = midpoint - np.abs(np.arange(terrain.width) - midpoint)
    height = (max_height * distance_from_edge / midpoint).astype(terrain.height_field_raw.dtype)
    terrain.height_field_raw += height[:, None]


def low_obstacles_terrain(
    terrain: terrain_utils.SubTerrain, difficulty: float, *, rng: np.random.RandomState | None = None
) -> None:
    """Generate terrain with randomly placed square depressions (obstacles).

    Creates 30 square obstacles of fixed size (terrain.width//10) placed at
    random positions. All obstacles are at the same depth below ground level,
    with depth increasing with difficulty. The terrain starts flat and then
    obstacles are carved out as negative height regions.

    Parameters
    ----------
    terrain : terrain_utils.SubTerrain
        Terrain object with `width`, `length`, `vertical_scale`, and
        `height_field_raw` attributes.
    difficulty : float
        Difficulty level in range [0, 1], controls obstacle depth.
    """
    random = np.random if rng is None else rng
    max_height = 0.03 * difficulty / 0.9
    obst_size = terrain.width // 10
    obst_num = 30
    xs = random.randint(0, terrain.length - obst_size, (obst_num,))
    ys = random.randint(0, terrain.width - obst_size, (obst_num,))
    terrain.height_field_raw[:] = 0.0
    for i in range(obst_num):
        terrain.height_field_raw[xs[i] : xs[i] + obst_size, ys[i] : ys[i] + obst_size] = (
            -max_height / terrain.vertical_scale
        )


def gap_terrain(
    terrain: terrain_utils.SubTerrain,
    difficulty: float,
    *,
    platform_size: float,
    rng: np.random.RandomState | None = None,
) -> None:
    """Generate terrain with gaps and platforms in the center.

    Creates a central platform at ground level surrounded by gaps (depressions)
    at random depth (0.4-0.6m). Gap size increases with difficulty from 0 to 0.5m.
    May create additional outer gaps/platforms if terrain is large enough.
    The pattern is symmetric around the center of the terrain.

    Parameters
    ----------
    terrain : terrain_utils.SubTerrain
        Terrain object with `length`, `width`, `horizontal_scale`, `vertical_scale`,
        and `height_field_raw` attributes.
    difficulty : float
        Difficulty level in range [0, 1], controls gap size.
    """
    random = np.random if rng is None else rng
    gap_size = 0.5 * difficulty
    gap_size = math.ceil(gap_size / terrain.horizontal_scale)
    platform_cells = math.ceil(platform_size / terrain.horizontal_scale)

    center_x = terrain.length // 2
    center_y = terrain.width // 2

    depth = random.uniform(0.4, 0.6)
    depth = depth / terrain.vertical_scale

    # First gap rectangle
    x1 = platform_cells // 2
    x2 = x1 + gap_size
    y1 = platform_cells // 2
    y2 = y1 + gap_size

    # Second gap rectangle
    x_margin = (terrain.length - platform_cells) // 4 - gap_size
    y_margin = (terrain.width - platform_cells) // 4 - gap_size
    if x_margin > 8 and y_margin > 8:
        x3 = x2 + x_margin
        x4 = x3 + gap_size
        y3 = y2 + y_margin
        y4 = y3 + gap_size
        terrain.height_field_raw[center_x - x4 : center_x + x4, center_y - y4 : center_y + y4] = -depth
        terrain.height_field_raw[center_x - x3 : center_x + x3, center_y - y3 : center_y + y3] = 0

    terrain.height_field_raw[center_x - x2 : center_x + x2, center_y - y2 : center_y + y2] = -depth
    terrain.height_field_raw[center_x - x1 : center_x + x1, center_y - y1 : center_y + y1] = 0


def stepping_stone_terrain(
    terrain: terrain_utils.SubTerrain,
    difficulty: float,
    *,
    platform_size: float,
    rng: np.random.RandomState | None = None,
) -> None:
    """Generate terrain with stepping stones and gaps with a central platform.

    Creates a grid of stepping stones separated by gaps, with stone density
    and size decreasing as difficulty increases. The background (gaps) is set
    to a random depth between 0.4-0.6m below ground level. A central square
    platform is always maintained at ground level for robot spawning.

    Parameters
    ----------
    terrain : terrain_utils.SubTerrain
        Terrain object with `width`, `length`, `horizontal_scale`, `vertical_scale`,
        and `height_field_raw` attributes.
    difficulty : float
        Difficulty level in range [0, 1] where 0 creates dense large stones
        and 1 creates sparse small stones.
    """
    random = np.random if rng is None else rng
    H, W = terrain.length, terrain.width

    # Convert meters -> grid cells for depth and platform
    depth = random.uniform(0.4, 0.6)
    gap_val = -depth / terrain.vertical_scale
    cp_cells = max(1, int(platform_size / terrain.horizontal_scale))

    # 1. Fill entire field with gap depth
    terrain.height_field_raw[:] = gap_val

    # 2. Divide into fixed grid
    n = 10
    stride_x = W / n
    stride_y = H / n

    # 3. Compute stone size in cells: shrink with difficulty
    max_cell = int(min(stride_x, stride_y))
    stone_shrink_ratio = 0.4
    stone_cells = max(1, int((1 - difficulty * stone_shrink_ratio) * max_cell))

    # 4) Place stepping stones at random offsets within each cell
    for i in range(n):
        for j in range(n):
            # cell boundaries
            cell_x1 = int(i * stride_x)
            cell_x2 = int((i + 1) * stride_x)
            cell_y1 = int(j * stride_y)
            cell_y2 = int((j + 1) * stride_y)
            # random top-left within cell such that stone fits
            if cell_x2 - cell_x1 >= stone_cells:
                x1 = random.randint(cell_x1, cell_x2 - stone_cells + 1)
            else:
                x1 = cell_x1
            if cell_y2 - cell_y1 >= stone_cells:
                y1 = random.randint(cell_y1, cell_y2 - stone_cells + 1)
            else:
                y1 = cell_y1
            x2 = min(W, x1 + stone_cells)
            y2 = min(H, y1 + stone_cells)
            terrain.height_field_raw[y1:y2, x1:x2] = 0

    # 5. Carve out the central flat platform
    cx, cy = W // 2, H // 2
    half = cp_cells // 2
    x1 = max(0, cx - half)
    x2 = min(W, cx + half)
    y1 = max(0, cy - half)
    y2 = min(H, cy + half)
    terrain.height_field_raw[y1:y2, x1:x2] = 0


def perlin_terrain(
    terrain: terrain_utils.SubTerrain, amplitude: float, wavelength: float, rng: np.random.RandomState
) -> None:
    """Sample two-dimensional Perlin noise on the heightfield grid."""
    x = np.arange(terrain.width)[:, None] * (terrain.horizontal_scale / wavelength)
    y = np.arange(terrain.length)[None, :] * (terrain.horizontal_scale / wavelength)
    i, j = x.astype(np.intp), y.astype(np.intp)
    x, y = x - i, y - j

    angles = rng.uniform(0, 2 * np.pi, (i[-1, 0] + 2, j[0, -1] + 2))
    dx, dy = np.cos(angles), np.sin(angles)
    lower_left = dx[i, j] * x + dy[i, j] * y
    lower_right = dx[i + 1, j] * (x - 1) + dy[i + 1, j] * y
    upper_left = dx[i, j + 1] * x + dy[i, j + 1] * (y - 1)
    upper_right = dx[i + 1, j + 1] * (x - 1) + dy[i + 1, j + 1] * (y - 1)

    # Quintic interpolation makes the surface smooth across lattice edges.
    u = x**3 * (x * (6 * x - 15) + 10)
    v = y**3 * (y * (6 * y - 15) + 10)
    lower = lower_left + u * (lower_right - lower_left)
    upper = upper_left + u * (upper_right - upper_left)
    terrain.height_field_raw = (lower + v * (upper - lower)) * (amplitude / terrain.vertical_scale)
