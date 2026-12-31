# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.

"""Geometry providers for scene heightfields."""

# Keep numerical and simulator dependencies out of configuration loading.
# ruff: noqa: PLC0415

from __future__ import annotations

from abc import ABC, abstractmethod
from pkgutil import resolve_name
from typing import TYPE_CHECKING, Annotated, Any

from pydantic import (
    AfterValidator,
    BeforeValidator,
    ConfigDict,
    Field,
    FiniteFloat,
    PlainSerializer,
    TypeAdapter,
    model_validator,
)
from pydantic.dataclasses import dataclass

from holosoma.utils.config_utils import CONFIG_CLASS_KEY

if TYPE_CHECKING:
    import numpy as np

    from holosoma.utils.terrain_utils import SubTerrain


_CONFIG = ConfigDict(extra="forbid", arbitrary_types_allowed=True)
_NON_NEGATIVE = Annotated[FiniteFloat, Field(ge=0)]
_DIFFICULTY = Annotated[FiniteFloat, Field(ge=0, le=1)]


class HeightfieldGeneratorConfig(ABC):
    """Fill a heightfield grid using its spacing, vertical units, and seeded random stream.

    Define custom generators as dataclasses in an importable module or a preset
    loaded with ``--import-file`` so saved configurations can restore them.
    """

    def validate_grid(self, spacing: float, samples: int) -> None:  # noqa: B027
        """Check any grid requirements of this generator."""

    @abstractmethod
    def generate(self, terrain: SubTerrain, rng: np.random.RandomState, difficulty: float) -> None:
        """Fill the supplied grid with heights in units of its vertical scale."""
        raise NotImplementedError


def _parse_generator(value: Any) -> Any:
    if not isinstance(value, dict):
        return value

    fields = dict(value)
    class_path = fields.pop(CONFIG_CLASS_KEY, None)
    if not isinstance(class_path, str):
        raise ValueError(f"Heightfield generator configuration requires {CONFIG_CLASS_KEY!r}.")
    try:
        generator: object = resolve_name(class_path)
    except (AttributeError, ImportError, ValueError) as exc:
        raise ValueError(f"Cannot import heightfield generator {class_path!r}.") from exc
    if not isinstance(generator, type) or not issubclass(generator, HeightfieldGeneratorConfig):
        raise ValueError(f"Invalid heightfield generator class {class_path!r}.")

    return TypeAdapter(generator).validate_python(fields)


def serialize_heightfield_generator(generator: HeightfieldGeneratorConfig) -> dict[str, Any]:
    cls = type(generator)
    fields = TypeAdapter(cls).dump_python(generator)
    return {**fields, CONFIG_CLASS_KEY: f"{cls.__module__}.{cls.__qualname__}"}


HeightfieldGenerator = Annotated[
    HeightfieldGeneratorConfig,
    BeforeValidator(_parse_generator),
    PlainSerializer(serialize_heightfield_generator),
]


def _ordered_range(bounds: tuple[float, float]) -> tuple[float, float]:
    if bounds[0] > bounds[1]:
        raise ValueError("The lower bound must be at most the upper bound.")
    return bounds


_Range = Annotated[tuple[_NON_NEGATIVE, _NON_NEGATIVE], AfterValidator(_ordered_range)]
_NOISE_SPACING = 0.2


def _validate_noise_grid(spacing: float, samples: int) -> None:
    if spacing > _NOISE_SPACING or int(samples * spacing / _NOISE_SPACING) < 2:
        raise ValueError("Rough slopes and stairs need at least two noise samples spaced 0.2 meters apart.")


def _validate_stair_grid(step_width: float, spacing: float) -> None:
    if step_width < spacing:
        raise ValueError("Heightfield stair width must be at least one horizontal sample interval.")


@dataclass(frozen=True, config=_CONFIG)
class FlatHeightfieldGeneratorConfig(HeightfieldGeneratorConfig):
    """A level surface at zero height."""

    def generate(self, terrain: SubTerrain, rng: np.random.RandomState, difficulty: float) -> None:
        from holosoma.simulator.shared.heightfield import flat_terrain

        flat_terrain(terrain, difficulty)


@dataclass(frozen=True, config=_CONFIG)
class RoughHeightfieldGeneratorConfig(HeightfieldGeneratorConfig):
    """Random depressions at individual grid points."""

    def generate(self, terrain: SubTerrain, rng: np.random.RandomState, difficulty: float) -> None:
        from holosoma.simulator.shared.heightfield import rough_terrain

        rough_terrain(terrain, difficulty, rng=rng)


@dataclass(frozen=True, config=_CONFIG)
class SmoothSlopeHeightfieldGeneratorConfig(HeightfieldGeneratorConfig):
    """A pyramid slope with a central platform."""

    max_slope: _NON_NEGATIVE = 0.3
    platform_size: _NON_NEGATIVE = 2.0

    def generate(self, terrain: SubTerrain, rng: np.random.RandomState, difficulty: float) -> None:
        from holosoma.simulator.shared.heightfield import smooth_slope_terrain

        smooth_slope_terrain(terrain, difficulty, max_slope=self.max_slope, platform_size=self.platform_size, rng=rng)


@dataclass(frozen=True, config=_CONFIG)
class RoughSlopeHeightfieldGeneratorConfig(HeightfieldGeneratorConfig):
    """A pyramid slope with a central platform and uniform noise."""

    max_slope: _NON_NEGATIVE = 0.3
    platform_size: _NON_NEGATIVE = 2.0
    amplitude_range: _Range = (0.01, 0.05)

    def validate_grid(self, spacing: float, samples: int) -> None:
        _validate_noise_grid(spacing, samples)

    def generate(self, terrain: SubTerrain, rng: np.random.RandomState, difficulty: float) -> None:
        from holosoma.simulator.shared.heightfield import rough_slope_terrain

        rough_slope_terrain(
            terrain,
            difficulty,
            max_slope=self.max_slope,
            platform_size=self.platform_size,
            amplitude_range=self.amplitude_range,
            noise_spacing=_NOISE_SPACING,
            rng=rng,
        )


@dataclass(frozen=True, config=_CONFIG)
class SmoothStairsHeightfieldGeneratorConfig(HeightfieldGeneratorConfig):
    """Pyramid stairs with a central platform."""

    platform_size: _NON_NEGATIVE = 2.0
    step_width_range: _Range = (0.30, 0.40)

    def validate_grid(self, spacing: float, samples: int) -> None:
        _validate_stair_grid(self.step_width_range[0], spacing)

    def generate(self, terrain: SubTerrain, rng: np.random.RandomState, difficulty: float) -> None:
        from holosoma.simulator.shared.heightfield import smooth_stairs_terrain

        smooth_stairs_terrain(
            terrain, difficulty, platform_size=self.platform_size, step_width_range=self.step_width_range, rng=rng
        )


@dataclass(frozen=True, config=_CONFIG)
class RoughStairsHeightfieldGeneratorConfig(HeightfieldGeneratorConfig):
    """Pyramid stairs with a central platform and uniform noise."""

    platform_size: _NON_NEGATIVE = 2.0
    step_width_range: _Range = (0.30, 0.40)
    amplitude_range: _Range = (0.01, 0.05)

    def validate_grid(self, spacing: float, samples: int) -> None:
        _validate_stair_grid(self.step_width_range[0], spacing)
        _validate_noise_grid(spacing, samples)

    def generate(self, terrain: SubTerrain, rng: np.random.RandomState, difficulty: float) -> None:
        from holosoma.simulator.shared.heightfield import rough_stairs_terrain

        rough_stairs_terrain(
            terrain,
            difficulty,
            platform_size=self.platform_size,
            step_width_range=self.step_width_range,
            amplitude_range=self.amplitude_range,
            noise_spacing=_NOISE_SPACING,
            rng=rng,
        )


@dataclass(frozen=True, config=_CONFIG)
class SlopeHeightfieldGeneratorConfig(HeightfieldGeneratorConfig):
    """A linear slope that rises to a ridge."""

    max_slope: _NON_NEGATIVE = 0.3

    def generate(self, terrain: SubTerrain, rng: np.random.RandomState, difficulty: float) -> None:
        from holosoma.simulator.shared.heightfield import slope_terrain

        slope_terrain(terrain, difficulty, max_slope=self.max_slope)


@dataclass(frozen=True, config=_CONFIG)
class LowObstaclesHeightfieldGeneratorConfig(HeightfieldGeneratorConfig):
    """Shallow square depressions at random positions."""

    def generate(self, terrain: SubTerrain, rng: np.random.RandomState, difficulty: float) -> None:
        from holosoma.simulator.shared.heightfield import low_obstacles_terrain

        low_obstacles_terrain(terrain, difficulty, rng=rng)


@dataclass(frozen=True, config=_CONFIG)
class GapHeightfieldGeneratorConfig(HeightfieldGeneratorConfig):
    """A central platform surrounded by gaps."""

    platform_size: _NON_NEGATIVE = 2.0

    def generate(self, terrain: SubTerrain, rng: np.random.RandomState, difficulty: float) -> None:
        from holosoma.simulator.shared.heightfield import gap_terrain

        gap_terrain(terrain, difficulty, platform_size=self.platform_size, rng=rng)


@dataclass(frozen=True, config=_CONFIG)
class SteppingStoneHeightfieldGeneratorConfig(HeightfieldGeneratorConfig):
    """A grid of stepping stones around a central platform."""

    platform_size: _NON_NEGATIVE = 2.0

    def generate(self, terrain: SubTerrain, rng: np.random.RandomState, difficulty: float) -> None:
        from holosoma.simulator.shared.heightfield import stepping_stone_terrain

        stepping_stone_terrain(terrain, difficulty, platform_size=self.platform_size, rng=rng)


@dataclass(frozen=True, config=_CONFIG)
class WaveHeightfieldGeneratorConfig(HeightfieldGeneratorConfig):
    """Sinusoidal waves along both axes."""

    num_waves: Annotated[int, Field(gt=0)] = 1
    amplitude: _NON_NEGATIVE = 0.1
    """Wave amplitude in meters."""

    def generate(self, terrain: SubTerrain, rng: np.random.RandomState, difficulty: float) -> None:
        from holosoma.utils.terrain_utils import wave_terrain

        wave_terrain(terrain, num_waves=self.num_waves, amplitude=self.amplitude)


@dataclass(frozen=True, config=_CONFIG)
class PerlinHeightfieldGeneratorConfig(HeightfieldGeneratorConfig):
    """Smooth noise from random gradients on a grid."""

    amplitude: _NON_NEGATIVE = 0.05
    """Scale of the height variation in meters."""
    wavelength: Annotated[FiniteFloat, Field(gt=0)] = 1.0
    """Distance in meters between random gradients."""

    def validate_grid(self, spacing: float, samples: int) -> None:
        if self.wavelength < spacing:
            raise ValueError("Perlin wavelength must be at least one horizontal sample interval.")

    def generate(self, terrain: SubTerrain, rng: np.random.RandomState, difficulty: float) -> None:
        from holosoma.simulator.shared.heightfield import perlin_terrain

        perlin_terrain(terrain, self.amplitude, self.wavelength, rng)


@dataclass(frozen=True, config=_CONFIG)
class WeightedHeightfieldChoice:
    generator: HeightfieldGenerator
    weight: _NON_NEGATIVE = 1.0


@dataclass(frozen=True, config=_CONFIG)
class ChoiceHeightfieldGeneratorConfig(HeightfieldGeneratorConfig):
    """Choose one generator by weight and sample a difficulty for it."""

    choices: Annotated[tuple[WeightedHeightfieldChoice, ...], Field(min_length=1)]
    difficulties: Annotated[tuple[_DIFFICULTY, ...], Field(min_length=1)] = (0.5, 0.75, 0.9)

    @model_validator(mode="after")
    def validate_weights(self) -> ChoiceHeightfieldGeneratorConfig:
        if not any(choice.weight > 0 for choice in self.choices):
            raise ValueError("At least one heightfield choice must have a positive weight.")
        return self

    def validate_grid(self, spacing: float, samples: int) -> None:
        for choice in self.choices:
            if choice.weight > 0:
                choice.generator.validate_grid(spacing, samples)

    def generate(self, terrain: SubTerrain, rng: np.random.RandomState, difficulty: float) -> None:
        import numpy as np

        weights = np.asarray([choice.weight for choice in self.choices], dtype=np.float64)
        weights /= weights.max()
        index = int(rng.choice(len(self.choices), p=weights / weights.sum()))
        self.choices[index].generator.generate(terrain, rng, float(rng.choice(self.difficulties)))


@dataclass(frozen=True, config=_CONFIG)
class HeightfieldLayer:
    generator: HeightfieldGenerator
    scale: FiniteFloat = 1.0


@dataclass(frozen=True, config=_CONFIG)
class ComposedHeightfieldGeneratorConfig(HeightfieldGeneratorConfig):
    """Add the scaled heights from each layer at every grid point."""

    layers: Annotated[tuple[HeightfieldLayer, ...], Field(min_length=1)]

    def validate_grid(self, spacing: float, samples: int) -> None:
        for layer in self.layers:
            layer.generator.validate_grid(spacing, samples)

    def generate(self, terrain: SubTerrain, rng: np.random.RandomState, difficulty: float) -> None:
        import numpy as np

        from holosoma.utils.terrain_utils import SubTerrain

        heights = np.zeros((terrain.width, terrain.length), dtype=np.float64)
        for layer in self.layers:
            tile = SubTerrain(
                width=terrain.width,
                length=terrain.length,
                vertical_scale=terrain.vertical_scale,
                horizontal_scale=terrain.horizontal_scale,
            )
            layer.generator.generate(tile, rng, difficulty)
            heights += layer.scale * tile.height_field_raw
        terrain.height_field_raw = heights


def default_heightfield_generator() -> ChoiceHeightfieldGeneratorConfig:
    return ChoiceHeightfieldGeneratorConfig(
        choices=(
            WeightedHeightfieldChoice(FlatHeightfieldGeneratorConfig(), 0.2),
            WeightedHeightfieldChoice(RoughHeightfieldGeneratorConfig(), 0.6),
            WeightedHeightfieldChoice(LowObstaclesHeightfieldGeneratorConfig(), 0.2),
        )
    )
