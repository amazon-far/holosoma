"""Configuration types for the curriculum manager."""

from __future__ import annotations

from dataclasses import field
from typing import Any, ClassVar

from pydantic.dataclasses import dataclass

from holosoma.config_types._reset_terms import RenamedResetTerms


@dataclass(frozen=True)
class CurriculumTermCfg:
    """Configuration for a single curriculum hook."""

    func: str
    """Import path for the curriculum hook (function or callable class)."""

    params: dict[str, Any] = field(default_factory=dict)
    """Additional parameters forwarded to the hook."""


@dataclass(frozen=True)
class CurriculumManagerCfg(RenamedResetTerms):
    """Configuration for the curriculum manager."""

    _reset_terms_field: ClassVar[str] = "episode_end_terms"

    params: dict[str, Any] = field(default_factory=dict)
    """Global parameters shared across curriculum hooks."""

    setup_terms: dict[str, CurriculumTermCfg] = field(default_factory=dict)
    """Functions called with ``env`` once, when the training algorithm installs the curriculum."""

    episode_end_terms: dict[str, CurriculumTermCfg] = field(default_factory=dict)
    """Functions called with ``(env, env_ids)`` when episodes end."""

    step_terms: dict[str, CurriculumTermCfg] = field(default_factory=dict)
    """Functions called once per control frame."""
