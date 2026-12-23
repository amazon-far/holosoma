"""Base classes and protocols for termination terms."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

from holosoma.managers.utils import LegacyResetAlias
from holosoma.utils.safe_torch_import import torch

if TYPE_CHECKING:
    from holosoma.config_types.termination import TerminationTermCfg

TIMEOUT_REASON = "timeout"
"""Reason that labels episodes ending as timeouts (``TerminationTermCfg.is_timeout``)."""


class TerminationTermBase(LegacyResetAlias, ABC):
    """Base class for stateful termination terms."""

    def __init__(self, cfg: TerminationTermCfg, env: Any) -> None:
        self.cfg = cfg
        self.env = env

    @abstractmethod
    def on_episode_start(self, env_ids: torch.Tensor | None = None) -> None:
        """Called when episodes start in ``env_ids``; resets internal state."""

    @abstractmethod
    def __call__(self, env: Any, **kwargs: Any) -> torch.Tensor | dict[str, torch.Tensor]:
        """Evaluate termination condition: a bool mask, or a dict from reason to bool mask."""
