"""Configuration types for observation manager."""

from __future__ import annotations

from dataclasses import field
from typing import Any, Literal

from pydantic import ConfigDict, model_validator
from pydantic.dataclasses import dataclass


@dataclass(frozen=True, config=ConfigDict(extra="forbid"))
class ObsDelayCfg:
    """Latency of an observation term: each env is served the term's output from some control steps ago."""

    latency_step_range: tuple[int, int]
    """Inclusive ``(min, max)`` delay in control steps, drawn per env; ``(n, n)`` for a fixed delay."""

    buffer_len: int
    """Number of frames kept per env; must be greater than the maximum delay."""

    latency_resample: Literal["step", "episode"] = "step"
    """When a ranged delay is redrawn: on every step, so an env may be served an older frame than on the
    previous step, or once when an env's episode starts."""

    @model_validator(mode="after")
    def _validate_range(self) -> ObsDelayCfg:
        low, high = self.latency_step_range
        if not 0 <= low <= high < self.buffer_len:
            raise ValueError(
                f"ObsDelayCfg needs 0 <= min <= max < buffer_len, got latency_step_range={self.latency_step_range} "
                f"and buffer_len={self.buffer_len}."
            )
        return self


@dataclass(frozen=True)
class ObsTermCfg:
    """Configuration for a single observation term."""

    func: str
    """Import path to the observation function, e.g.
    ``holosoma.managers.observation.terms.locomotion:base_lin_vel``."""

    params: dict[str, Any] = field(default_factory=dict)
    """Additional keyword arguments forwarded to ``func``."""

    scale: float | tuple[float, ...] = 1.0
    """Scaling factor(s) applied after noise and clipping."""

    noise: float = 0.0
    """Noise magnitude applied before scaling when the group enables noise."""

    clip: tuple[float, float] | None = None
    """Optional min/max clip bounds applied after scaling."""

    global_clip: bool = True
    """Whether ``ObservationManagerCfg.clip_observations`` applies to this term. Set ``False`` for image
    terms, whose values (e.g. uint8 RGB, the depth ``+inf`` no-hit sentinel) must not be clipped."""

    copy: bool = True
    """Copy the term's output when no scale, clip or noise already did. ``False`` returns what the term
    reads, e.g. a camera's output buffer, which is rewritten in place every frame; not allowed in a
    group with ``history_length > 1``."""

    delay: ObsDelayCfg | None = None
    """Optional latency, applied after noise, scaling and clipping and before the group history."""


@dataclass(frozen=True)
class ObsGroupCfg:
    """Configuration for an observation group (e.g. actor or critic input)."""

    terms: dict[str, ObsTermCfg] = field(default_factory=dict)
    """Mapping of term name to its configuration."""

    concatenate: bool = True
    """Whether to concatenate term outputs into a single tensor."""

    enable_noise: bool = False
    """If ``True``, apply each term's noise setting before scaling."""

    history_length: int = 1
    """Number of timesteps to retain for history stacking (``1`` disables history)."""

    history_initialization: Literal["zero_pad", "repeat_first_valid_obs"] = "zero_pad"
    """How a reset environment's history is filled until it holds ``history_length`` frames: zeros, or its first
    observation (the inference runtime's ``task.wbt_history_initialization``)."""


@dataclass(frozen=True)
class ObservationManagerCfg:
    """Configuration for the observation manager."""

    groups: dict[str, ObsGroupCfg] = field(default_factory=dict)
    """Mapping of group name to its configuration."""

    clip_observations: float = 100.0
    """Global observation clipping threshold, applied to every term with ``global_clip`` set."""
