"""Drawing utilities that adapt to the configured simulator."""

from __future__ import annotations

from typing import Any

from holosoma.utils.simulator_config import SimulatorType, get_simulator_type


def _not_initialized(*args: Any, **kwargs: Any) -> Any:
    """Default function that raises when drawing functions aren't initialized."""
    raise NotImplementedError(
        "Drawing functions not initialized. Must set simulator type before importing draw module."
    )


# Start with not_initialized functions
clear_lines = _not_initialized
draw_sphere = _not_initialized
draw_line = _not_initialized

# Initialize based on current simulator type
simulator_type = get_simulator_type()  # Will raise if not set

if simulator_type == SimulatorType.MUJOCO:
    from holosoma.utils.adapters.mujoco_draw_adapter import (
        clear_lines,
        draw_line,
        draw_sphere,
    )
elif simulator_type == SimulatorType.ISAACSIM:
    from holosoma.utils.adapters.isaacsim_draw_adapter import (
        clear_lines,
        draw_line,
        draw_sphere,
    )
else:
    raise ValueError(f"Unsupported simulator type: {simulator_type}")
