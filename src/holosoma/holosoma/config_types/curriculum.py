"""Configuration types for the curriculum manager."""

from __future__ import annotations

from dataclasses import field
from typing import Any

from pydantic import model_validator
from pydantic.dataclasses import dataclass

from holosoma.config_types._reset_terms import fold_reset_terms, warn_reset_terms


@dataclass(frozen=True)
class CurriculumTermCfg:
    """Configuration for a single curriculum hook."""

    func: str
    """Import path for the curriculum hook (function or callable class)."""

    params: dict[str, Any] = field(default_factory=dict)
    """Additional parameters forwarded to the hook."""


@dataclass(frozen=True)
class CurriculumManagerCfg:
    """Configuration for the curriculum manager."""

    params: dict[str, Any] = field(default_factory=dict)
    """Global parameters shared across curriculum hooks."""

    setup_terms: dict[str, CurriculumTermCfg] = field(default_factory=dict)
    """Functions called with ``env`` once, when the training algorithm installs the curriculum."""

    episode_end_terms: dict[str, CurriculumTermCfg] = field(default_factory=dict)
    """Functions called with ``(env, env_ids)`` when episodes end."""

    step_terms: dict[str, CurriculumTermCfg] = field(default_factory=dict)
    """Functions called once per control frame."""

    @model_validator(mode="before")
    @classmethod
    def _fold_reset_terms(cls, data: Any) -> Any:
        return fold_reset_terms(cls, data, "episode_end_terms")

    @property
    def reset_terms(self) -> dict[str, CurriculumTermCfg]:
        """Deprecated, removed after 2027-03-01: use ``episode_end_terms``."""
        warn_reset_terms(type(self), "episode_end_terms")
        return self.episode_end_terms
