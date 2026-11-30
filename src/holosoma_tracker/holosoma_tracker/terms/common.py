"""Helpers shared by the tracker's manager terms."""

from __future__ import annotations

from typing import Any

from holosoma.managers.command.terms.wbt import MotionCommand


def motion_command(env: Any) -> MotionCommand:
    """The environment's ``motion_command`` term."""
    command = env.command_manager.get_state("motion_command")
    if not isinstance(command, MotionCommand):
        raise TypeError(f"expected a MotionCommand, got {type(command).__name__}")
    return command


__all__ = ["motion_command"]
