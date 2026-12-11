"""Sensor ABC for the holosoma policy pipeline."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class Sensor(ABC):
    """Abstract sensor polled at inference time."""

    @abstractmethod
    def start(self) -> None:
        """Start the sensor (no-op for subscription-based sensors)."""

    @abstractmethod
    def get_latest(self) -> Any:
        """Return the most recent reading, or ``None`` if unavailable/stale."""
