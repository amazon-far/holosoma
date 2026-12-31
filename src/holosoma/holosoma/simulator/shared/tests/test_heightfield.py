# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.

from dataclasses import dataclass, replace

import numpy as np
import numpy.typing as npt
import pytest
from pydantic import TypeAdapter, ValidationError

from holosoma.config_types.heightfield import (
    ComposedHeightfieldGeneratorConfig,
    FlatHeightfieldGeneratorConfig,
    GapHeightfieldGeneratorConfig,
    HeightfieldGeneratorConfig,
    HeightfieldLayer,
    LowObstaclesHeightfieldGeneratorConfig,
    PerlinHeightfieldGeneratorConfig,
    RoughHeightfieldGeneratorConfig,
    RoughSlopeHeightfieldGeneratorConfig,
    RoughStairsHeightfieldGeneratorConfig,
    SlopeHeightfieldGeneratorConfig,
    SmoothSlopeHeightfieldGeneratorConfig,
    SmoothStairsHeightfieldGeneratorConfig,
    SteppingStoneHeightfieldGeneratorConfig,
    WaveHeightfieldGeneratorConfig,
)
from holosoma.config_types.scene import HeightfieldConfig, SceneConfig
from holosoma.config_values.loco.g1.experiment import g1_29dof
from holosoma.simulator.shared.heightfield import heightfield_mesh, sample_heightfield
from holosoma.utils.config_utils import CONFIG_CLASS_KEY
from holosoma.utils.eval_utils import _experiment_config_from_saved
from holosoma.utils.terrain_utils import SubTerrain


@pytest.mark.parametrize(
    "generator",
    [
        FlatHeightfieldGeneratorConfig(),
        RoughHeightfieldGeneratorConfig(),
        SmoothSlopeHeightfieldGeneratorConfig(),
        RoughSlopeHeightfieldGeneratorConfig(),
        SmoothStairsHeightfieldGeneratorConfig(),
        RoughStairsHeightfieldGeneratorConfig(),
        SlopeHeightfieldGeneratorConfig(),
        LowObstaclesHeightfieldGeneratorConfig(),
        GapHeightfieldGeneratorConfig(),
        SteppingStoneHeightfieldGeneratorConfig(),
        WaveHeightfieldGeneratorConfig(),
        PerlinHeightfieldGeneratorConfig(),
    ],
)
def test_each_terrain_kind_generates_a_centered_scene_mesh(generator: HeightfieldGeneratorConfig) -> None:
    config = HeightfieldConfig(generator=generator, slope_threshold=1000.0)
    tile = sample_heightfield(config, "ground", 31, 4)
    mesh = heightfield_mesh(tile, config.slope_threshold)
    np.testing.assert_allclose(mesh.bounds[:, :2], [[-4.0, -4.0], [4.0, 4.0]])
    heights = tile.height_field_raw * tile.vertical_scale
    np.testing.assert_allclose(mesh.vertices[:, 2].reshape(81, 81), heights, atol=1e-7)
    assert mesh.faces.shape == (2 * 80 * 80, 3)


def test_heightfield_seed_separates_worlds_and_actor_names() -> None:
    config = HeightfieldConfig(generator=RoughHeightfieldGeneratorConfig())

    def heights(
        cfg: HeightfieldConfig, name: str, training_seed: int, env_id: int
    ) -> npt.NDArray[np.int16 | np.float64]:
        return sample_heightfield(cfg, name, training_seed, env_id).height_field_raw

    np.testing.assert_array_equal(heights(config, "floor", 12, 7), heights(config, "floor", 12, 7))
    assert not np.array_equal(heights(config, "floor", 12, 7), heights(config, "floor", 12, 0))
    assert not np.array_equal(heights(config, "floor", 12, 7), heights(config, "other", 12, 7))
    assert not np.array_equal(heights(config, "floor", 12, 7), heights(config, "floor", 15, 7))
    shared = replace(config, per_environment=False)
    np.testing.assert_array_equal(heights(shared, "floor", 12, 7), heights(shared, "floor", 12, 0))


@dataclass(frozen=True)
class RaisedHeightfieldGeneratorConfig(HeightfieldGeneratorConfig):
    height: float = 0.5

    def generate(self, terrain: SubTerrain, rng: np.random.RandomState, difficulty: float) -> None:
        terrain.height_field_raw[:] = self.height / terrain.vertical_scale


def test_composed_heightfield_survives_checkpoint_reload() -> None:
    wave = WaveHeightfieldGeneratorConfig(num_waves=2, amplitude=0.15)
    noise = PerlinHeightfieldGeneratorConfig(wavelength=0.8)
    layers = (
        HeightfieldLayer(wave),
        HeightfieldLayer(noise, -0.5),
        HeightfieldLayer(RaisedHeightfieldGeneratorConfig()),
    )
    field = HeightfieldConfig(generator=ComposedHeightfieldGeneratorConfig(layers))
    experiment = replace(g1_29dof, scene=SceneConfig(heightfields={"ground": field}))
    saved = experiment.to_serializable_dict()
    saved_generator = saved["scene"]["heightfields"]["ground"]["generator"]
    cls = RaisedHeightfieldGeneratorConfig
    assert CONFIG_CLASS_KEY in saved_generator
    assert saved_generator["layers"][2]["generator"] == {
        CONFIG_CLASS_KEY: f"{cls.__module__}.{cls.__qualname__}",
        "height": 0.5,
    }
    restored = _experiment_config_from_saved(saved).scene.heightfields["ground"]
    assert restored == field

    def sample(generator: HeightfieldGeneratorConfig) -> npt.NDArray[np.int16 | np.float64]:
        return sample_heightfield(replace(restored, generator=generator), "ground", 12, 0).height_field_raw

    np.testing.assert_allclose(sample(restored.generator), sample(wave) - 0.5 * sample(noise) + 100)
    assert np.ptp(sample(noise)) > 0


@pytest.mark.parametrize(
    ("fields", "error"),
    [
        ({"terrain_weights": {"flat": 1.0}}, "terrain_weights"),
        ({"generator": {"kind": "flat"}}, CONFIG_CLASS_KEY),
    ],
)
def test_heightfield_rejects_superseded_configuration_formats(fields: dict[str, object], error: str) -> None:
    with pytest.raises(ValidationError, match=error):
        TypeAdapter(HeightfieldConfig).validate_python(fields)
