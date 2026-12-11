"""Module for configuring the simulator type globally."""

from __future__ import annotations

from enum import Enum

import holosoma.config_types.simulator


class SimulatorType(Enum):
    """Enum for supported simulator types."""

    ISAACSIM = "isaacsim"
    MUJOCO = "mujoco"

    def __str__(self) -> str:
        """Return the string value of the enum."""
        return self.value


class SimulatorConfig:
    """Holds the process-wide simulator type as class state."""

    _simulator_type: SimulatorType | None = None

    @classmethod
    def set_simulator_type(cls, config: holosoma.config_types.simulator.SimulatorConfig) -> None:
        """Set the simulator type from config to use throughout the codebase."""
        simulator_type = config._target_
        simulator_type_name = simulator_type.split(".")[-1].lower()
        simulator_config_name = config.config.name
        if simulator_config_name != simulator_type_name:
            raise ValueError(
                f"Config mismatch: simulator._target_ type '{simulator_type}' inconsistent with "
                f"config name '{simulator_config_name}'"
            )
        cls._set_simulator_type_str(simulator_type_name)

    @classmethod
    def _set_simulator_type_str(cls, simulator_type: str) -> None:
        """Set the simulator type to use throughout the codebase."""
        try:
            cls._simulator_type = SimulatorType(simulator_type)
        except ValueError:
            raise ValueError(f"Unsupported simulator type: {simulator_type}") from None

    @classmethod
    def get_simulator_type(cls) -> SimulatorType:
        """Get the currently configured simulator type."""
        if cls._simulator_type is None:
            raise RuntimeError("Simulator type not set. Call set_simulator_type() first.")
        return cls._simulator_type


simulator_config = SimulatorConfig()


def set_simulator_type(config: holosoma.config_types.simulator.SimulatorConfig) -> None:
    """Set the simulator type from config."""
    simulator_config.set_simulator_type(config)


def get_simulator_type() -> SimulatorType:
    """Get the currently configured simulator type."""
    return simulator_config.get_simulator_type()
