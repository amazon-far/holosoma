"""MuJoCo command registry"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import glfw
from loguru import logger

from holosoma.simulator.shared.virtual_gantry import GantryCommand, GantryCommandData

if TYPE_CHECKING:
    import torch

    from holosoma.simulator.mujoco.mujoco import MuJoCo


class CommandRegistry:
    """Unified command registry for MuJoCo key mappings."""

    def __init__(self, simulator: MuJoCo) -> None:
        """Initialize command registry with simulator reference.

        Parameters
        ----------
        simulator : MuJoCo
            MuJoCo simulator instance
        """
        self.simulator = simulator
        self.on_command_executed: Callable[[], None] | None = None  # Callback for UI updates

        self.robot_commands: dict[int, Callable[[], None]] = {
            glfw.KEY_W: lambda: self._adjust_command(0, 0.1),  # forward
            glfw.KEY_S: lambda: self._adjust_command(0, -0.1),  # backward
            glfw.KEY_A: lambda: self._adjust_command(1, -0.1),  # left
            glfw.KEY_D: lambda: self._adjust_command(1, 0.1),  # right
            glfw.KEY_Q: lambda: self._adjust_command(3, -0.1),  # heading left
            glfw.KEY_E: lambda: self._adjust_command(3, 0.1),  # heading right
            glfw.KEY_Z: self._zero_commands,
            glfw.KEY_X: lambda: self._toggle_command(4),  # walk/stand
            glfw.KEY_U: lambda: self._adjust_command(8, 0.1),  # height up
            glfw.KEY_L: lambda: self._adjust_command(8, -0.1),  # height down
            glfw.KEY_I: lambda: self._adjust_command(5, 0.1),  # waist yaw up
            glfw.KEY_K: lambda: self._adjust_command(5, -0.1),  # waist yaw down
            glfw.KEY_P: lambda: logger.warning("Push Robots not implemented, ignoring..."),
        }

        self.gantry_commands: dict[int, GantryCommandData] = {
            glfw.KEY_7: GantryCommandData(GantryCommand.LENGTH_ADJUST, {"amount": -0.1}),
            glfw.KEY_8: GantryCommandData(GantryCommand.LENGTH_ADJUST, {"amount": 0.1}),
            glfw.KEY_9: GantryCommandData(GantryCommand.TOGGLE),
            glfw.KEY_0: GantryCommandData(GantryCommand.FORCE_ADJUST),
            glfw.KEY_MINUS: GantryCommandData(GantryCommand.FORCE_SIGN_TOGGLE),
        }

    def execute_command(self, keycode: int) -> bool:
        """Execute any command for keycode. Returns True if handled.

        Parameters
        ----------
        keycode : int
            GLFW keycode for the pressed key

        Returns
        -------
        bool
            True if command was handled, False otherwise
        """
        if keycode in self.gantry_commands and self.simulator.virtual_gantry:
            command_data = self.gantry_commands[keycode]
            if self.simulator.virtual_gantry.handle_command(command_data):
                if self.on_command_executed:
                    self.on_command_executed()
                return True

        if keycode in self.robot_commands:
            self.robot_commands[keycode]()
            logger.info(f"Current Command: {cast('torch.Tensor', self.simulator.commands)[0]}")
            if self.on_command_executed:
                self.on_command_executed()
            return True

        return False

    def _adjust_command(self, index: int, delta: float) -> None:
        """Adjust command value by delta."""
        cast("torch.Tensor", self.simulator.commands)[:, index] += delta

    def _toggle_command(self, index: int) -> None:
        """Toggle command value between 0 and 1."""
        commands = cast("torch.Tensor", self.simulator.commands)
        commands[:, index] = 1 - commands[:, index]

    def _zero_commands(self) -> None:
        """Zero out movement commands."""
        cast("torch.Tensor", self.simulator.commands)[:, :4] = 0
