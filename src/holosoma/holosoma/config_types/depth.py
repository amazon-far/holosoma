"""Settings of the depth-image observation term: camera, preprocessing and augmentation.

:class:`DepthProcessingConfig` is the deterministic transform from a metric depth frame to the
network input. It is the transform ``holosoma_inference.depth.preprocess`` applies at deployment,
plus a border crop. The :class:`DepthAugmentationConfig` effects model depth-sensor noise and
calibration error during training and are off by default. :class:`DepthImageTermConfig` holds
both, and is what the term's ``params`` are parsed into.
"""

from __future__ import annotations

import math
from dataclasses import field
from typing import Any, Literal

from pydantic import ConfigDict, model_validator
from pydantic.dataclasses import dataclass

# Imported at runtime so pydantic can resolve the forward reference inside the DistributionLike union.
from holosoma.config_types.distribution import DistributionLike, DistributionSpec  # noqa: F401

_FORBID_EXTRA = ConfigDict(extra="forbid")


@dataclass(frozen=True, config=_FORBID_EXTRA)
class DepthProcessingConfig:
    """Fill, clamp, crop, resize, and normalize a metric depth frame.

    Applied in this order, matching ``holosoma_inference.depth.preprocess``:

    1. Pixels with no reading (NaN, or zero or negative depth) take the ``invalid_fill`` plane;
       ``-inf`` reads as ``near`` and ``+inf`` as ``far``.
    2. Clamp to ``[near, far]``, so out-of-range values cannot bleed through the resize kernel.
    3. Crop the border (deployment crops nothing; see ``crop_*``).
    4. Bicubic resize with antialiasing (``torch`` ``interpolate``, which the deployment resize reproduces).
    5. Clamp to ``[near, far]`` again, removing bicubic over- and undershoot at depth edges.
    6. Normalize to ``(depth - near) / (far - near) - 0.5``, so the output lies in ``[-0.5, 0.5]``.
    """

    near: float = 0.3
    """Closest valid depth in meters; closer values are clamped to it."""

    far: float = 3.0
    """Farthest valid depth in meters; farther values are clamped to it."""

    invalid_fill: Literal["far", "near"] = "far"
    """The plane a pixel with no reading (NaN, or depth <= 0) takes, as at deployment."""

    crop_top: int = 0
    """Rows removed from the top of the frame before resizing.

    Cropping removes the invalid and noisy border a real D435i produces. A model trained with a
    crop needs a depth source that crops the same way: the continuous-velocity export requires
    every crop to be zero, and ``holosoma_inference.depth.preprocess`` does not crop.
    """

    crop_bottom: int = 0
    """Rows removed from the bottom of the frame before resizing."""

    crop_left: int = 0
    """Columns removed from the left of the frame before resizing."""

    crop_right: int = 0
    """Columns removed from the right of the frame before resizing."""

    resize: list[int] | None = None
    """Output ``[height, width]`` after cropping, or ``None`` to keep the cropped size."""

    @model_validator(mode="after")
    def validate_processing(self) -> DepthProcessingConfig:
        """Validate the depth range, crop, and resize."""
        if not (math.isfinite(self.near) and math.isfinite(self.far) and 0.0 <= self.near < self.far):
            raise ValueError(f"DepthProcessingConfig needs 0 <= near < far, got {self.near}..{self.far}.")
        crops = (self.crop_top, self.crop_bottom, self.crop_left, self.crop_right)
        if any(value < 0 for value in crops):
            raise ValueError(f"DepthProcessingConfig crops must be non-negative, got {crops}.")
        if self.resize is not None and (len(self.resize) != 2 or min(self.resize) <= 0):
            raise ValueError(f"DepthProcessingConfig.resize must be [height, width] > 0, got {self.resize}.")
        return self


@dataclass(frozen=True, config=_FORBID_EXTRA)
class DepthGaussianNoiseConfig:
    """Independent per-pixel Gaussian noise, the depth term's sensor noise.

    Added by the term's ``generate_noise``, so like every observation noise it applies only when
    the group sets ``enable_noise`` and is drawn from the observation manager's generator.
    """

    enabled: bool = False
    std: float = 0.03
    """Standard deviation in meters."""


def _default_offset_distribution() -> dict[str, Any]:
    return {"kind": "gaussian", "mean": 0.0, "std": 0.03}


@dataclass(frozen=True, config=_FORBID_EXTRA)
class DepthOffsetConfig:
    """A constant per-env depth offset, like a camera calibration bias, drawn once at startup.

    Drawn through a :class:`~holosoma.utils.sampler.TermSampler`, so it is keyed by the run's
    randomization seed like the other startup randomizations. Added by the term's
    ``generate_noise``, so it applies only when the group sets ``enable_noise``.
    """

    enabled: bool = False
    distribution: DistributionLike = field(default_factory=_default_offset_distribution)
    """Offset in meters: a ``[low, high]`` pair (uniform) or a distribution dict."""


@dataclass(frozen=True, config=_FORBID_EXTRA)
class DepthAugmentationConfig:
    """Training-time sensor noise of the depth term. Each effect is off unless enabled.

    Both need ``enable_noise`` on the group. Artifacts of the captured frame itself belong in an
    ``augment_frame`` override of the term.
    """

    gaussian_noise: DepthGaussianNoiseConfig = field(default_factory=DepthGaussianNoiseConfig)
    per_env_offset: DepthOffsetConfig = field(default_factory=DepthOffsetConfig)


@dataclass(frozen=True, config=_FORBID_EXTRA)
class DepthImageTermConfig:
    """Parameters of ``DepthImageObsTerm``, parsed from the term's ``params``; unknown keys are rejected."""

    sensor: str
    """Name of a mounted camera that produces ``"depth"``."""

    processing: DepthProcessingConfig
    """Transform from the metric frame to the network input."""

    augmentation: DepthAugmentationConfig = field(default_factory=DepthAugmentationConfig)
    """Training-time sensor noise."""
