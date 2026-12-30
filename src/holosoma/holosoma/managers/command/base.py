"""Base classes for command manager terms."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

from holosoma.managers.utils import LegacyResetAlias

if TYPE_CHECKING:
    from torch import Tensor

    from holosoma.config_types.command import CommandTermCfg
    from holosoma.managers.command.manager import CommandManager


class CommandTermBase(LegacyResetAlias, ABC):
    """Base class for stateful command terms.

    Command terms can keep internal state and execute logic during the
    environment lifecycle. Subclasses should implement all lifecycle hooks.
    """

    def __init__(self, cfg: CommandTermCfg, env: Any):
        self.cfg = cfg
        self.env = env
        self.manager: CommandManager | None = None

    @abstractmethod
    def setup(self) -> None:
        """Setup hook called once during environment initialization."""

    def on_episode_end(self, env_ids: Tensor) -> None:
        """Called when episodes end, before their environments reset; reads the ended episodes' state."""
        del env_ids

    @abstractmethod
    def on_episode_start(self, env_ids: Tensor | None) -> None:
        """Called when episodes start in ``env_ids``, after their state is written.

        Args:
            env_ids: Environments starting new episodes, or None for all.
        """

    @abstractmethod
    def step(self) -> None:
        """Per-step hook called during simulation rollout."""
