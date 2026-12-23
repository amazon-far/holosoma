"""Depth-image preprocessing and augmentation settings for depth observation terms.

:class:`DepthProcessingConfig` is the deterministic transform from a metric depth frame to the
network input. It is the transform ``holosoma_inference.depth.preprocess`` applies at deployment,
plus a border crop. The :class:`DepthAugmentationConfig` effects simulate real depth-sensor
artifacts during training and are off by default.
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

    Cropping removes the invalid and noisy border a real D435i produces. The deployment export
    contract currently requires every crop to be zero, so a model trained with a crop needs a
    depth source that crops the same way.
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
class DepthEdgeNoiseConfig:
    """Stereo-like artifacts at depth discontinuities, found with a Sobel gradient.

    Pixels near strong edges are replaced by a random 3x3 neighbor, and far-side pixels at
    moderate edges are dropped to ``far``.
    """

    enabled: bool = False
    shuffle_gradient_threshold: float = 1.0
    """Sobel magnitude above which a pixel may be shuffled with a neighbor."""
    shuffle_probability: float = 0.9
    """Probability that an edge pixel seeds a shuffled 3x3 region."""
    drop_gradient_threshold: float = 0.6
    """Sobel magnitude above which a far-side pixel may be dropped."""
    drop_min_depth: float = 2.5
    """A pixel is far-side if the 3x3 max depth around it exceeds this (meters)."""
    drop_probability: float = 0.7
    """Probability that a far-side edge pixel is dropped."""
    border: int = 3
    """Pixels this close to the image border are never modified."""


@dataclass(frozen=True, config=_FORBID_EXTRA)
class DepthHolesConfig:
    """Temporally coherent Perlin-noise holes, as from missing stereo matches."""

    enabled: bool = False
    threshold: float = 0.2
    """Fraction of the normalized noise range below which a pixel becomes a hole."""
    min_depth: float = 0.2
    """Only pixels deeper than this (meters) can become holes."""
    max_depth: float = 2.0
    """Only pixels shallower than this (meters) can become holes."""
    noise_shape: list[int] = field(default_factory=lambda: [64, 96])
    """``[height, width]`` the noise is generated at before resizing to the image."""
    seed: int | None = None
    """Offsets the noise sequence. ``None`` reproduces the fixed sequence of earlier releases,
    identical on every run and process."""


@dataclass(frozen=True, config=_FORBID_EXTRA)
class DepthGaussianNoiseConfig:
    """Independent per-pixel Gaussian noise, the depth term's sensor noise.

    Added by the term's ``generate_noise``, so like every observation noise it applies only when
    the group sets ``enable_noise`` and is drawn from the observation manager's generator. It is
    added to the frame the policy is served, after the latency delay.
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
    randomization seed like the other startup randomizations.
    """

    enabled: bool = False
    distribution: DistributionLike = field(default_factory=_default_offset_distribution)
    """Offset in meters: a ``[low, high]`` pair (uniform) or a distribution dict."""


@dataclass(frozen=True, config=_FORBID_EXTRA)
class DepthAugmentationConfig:
    """Training-time depth artifacts. Each is off unless enabled.

    Edge noise, holes and the per-env offset are applied to the resized metric frame, in that
    order, before it enters the latency history. Gaussian noise is the term's sensor noise and is
    added to the served frame (see :class:`DepthGaussianNoiseConfig`).
    """

    edge_noise: DepthEdgeNoiseConfig = field(default_factory=DepthEdgeNoiseConfig)
    holes: DepthHolesConfig = field(default_factory=DepthHolesConfig)
    gaussian_noise: DepthGaussianNoiseConfig = field(default_factory=DepthGaussianNoiseConfig)
    per_env_offset: DepthOffsetConfig = field(default_factory=DepthOffsetConfig)
