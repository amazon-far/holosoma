"""The rough terrain is generated with the term's own CUDA device current, and the env origins it samples are tiles of
its grid.

Isaac Lab's sub-terrain functions allocate and draw on ``torch.device("cuda")``, the current device, whatever device
the generator is given. A stand-in generator records the device that is current while it runs; Isaac Lab itself is
not needed, nor MuJoCo.
"""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
import sys
import types
from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest

from holosoma.utils.simulator_config import SimulatorConfig, SimulatorType
from holosoma_tracker.config_values.recipe import holosoma_local_terrain


@pytest.fixture
def terrain_module(monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[Any, list[str | None]]]:
    current: dict[str, str | None] = {"device": None}
    generated: list[str | None] = []

    class _Cfg:
        def __init__(self, **fields: Any) -> None:
            self.__dict__.update(fields)

    class _Generator:
        def __init__(self, cfg: Any, device: str) -> None:
            generated.append(current["device"])
            self.cfg = cfg
            self.terrain_mesh = None
            self.terrain_origins = np.arange(cfg.num_rows * cfg.num_cols * 3.0).reshape(cfg.num_rows, cfg.num_cols, 3)

    isaaclab = types.ModuleType("isaaclab")
    terrains = types.ModuleType("isaaclab.terrains")
    generator_cfg = types.ModuleType("isaaclab.terrains.terrain_generator_cfg")
    terrains.TerrainGenerator = _Generator  # type: ignore[attr-defined]
    terrains.MeshRandomGridTerrainCfg = _Cfg  # type: ignore[attr-defined]
    terrains.HfRandomUniformTerrainCfg = _Cfg  # type: ignore[attr-defined]
    generator_cfg.TerrainGeneratorCfg = _Cfg  # type: ignore[attr-defined]
    for name, module in (
        ("isaaclab", isaaclab),
        ("isaaclab.terrains", terrains),
        ("isaaclab.terrains.terrain_generator_cfg", generator_cfg),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.delitem(sys.modules, "holosoma_tracker.terms.terrain", raising=False)
    # The terrain module's core imports pick their draw adapter from the simulator type; MuJoCo's imports without a
    # simulator. Modules imported here are dropped afterwards, so no other test sees this choice.
    monkeypatch.setattr(SimulatorConfig, "_simulator_type", SimulatorType.MUJOCO)
    if importlib.util.find_spec("mujoco") is None:  # the MuJoCo draw adapter only imports it at module level
        monkeypatch.setitem(sys.modules, "mujoco", types.ModuleType("mujoco"))
    preloaded = set(sys.modules)
    terrain = importlib.import_module("holosoma_tracker.terms.terrain")

    @contextlib.contextmanager
    def _device(device: Any) -> Iterator[None]:
        previous = current["device"]
        current["device"] = str(device)
        try:
            yield
        finally:
            current["device"] = previous

    monkeypatch.setattr(terrain.torch.cuda, "device", _device)
    yield terrain, generated
    for name in set(sys.modules) - preloaded:
        sys.modules.pop(name, None)


def test_tiles_are_generated_on_the_terms_device(terrain_module: tuple[Any, list[str | None]]) -> None:
    terrain, generated = terrain_module
    cfg = holosoma_local_terrain.terrain_term
    terrain.IsaacLabRoughTerrain(cfg, 4, "cuda:2")
    assert generated == ["cuda:2"]
    terrain.IsaacLabRoughTerrain(cfg, 4, "cpu")
    assert generated == ["cuda:2", None]


def test_robots_start_on_tile_origins(terrain_module: tuple[Any, list[str | None]]) -> None:
    terrain, _ = terrain_module
    rough = terrain.IsaacLabRoughTerrain(holosoma_local_terrain.terrain_term, 4, "cpu")
    tiles = np.asarray(rough.env_origin_grid).reshape(-1, 3)
    assert all(any(np.array_equal(origin, tile) for tile in tiles) for origin in rough.sample_env_origins())
