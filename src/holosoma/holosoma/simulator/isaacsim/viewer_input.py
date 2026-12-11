"""IsaacSim interactive-viewer input.

Acquires the ``carb.input`` keyboard and registers a callback that drives the command tensor,
camera-tracking toggle, and virtual-gantry keys — the only code touching ``carb.input``, and
reachable only when a viewport (headful) exists. Holds a back-reference to the simulator and
mutates its state (``commands``, ``simulator_config``, ``push_requested``, gantry) in place,
mirroring the ``ViewportCameraController(env)`` pattern. Named to match MuJoCo's
``viewer_input.ViewerInputController`` (which additionally owns a HUD overlay + multi-env
world switching that IsaacSim's viewport has no equivalent of)."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any

from loguru import logger

from holosoma.simulator.shared.virtual_gantry import GantryCommand, GantryCommandData

if TYPE_CHECKING:
    from holosoma.simulator.isaacsim.isaacsim import IsaacSim


# Key -> (command column, delta).
_COMMAND_DELTAS = {
    "W": (0, 0.1),  # forward
    "S": (0, -0.1),  # backward
    "A": (1, -0.1),  # left
    "D": (1, 0.1),  # right
    "Q": (3, -0.1),  # heading left
    "E": (3, 0.1),  # heading right
    "U": (8, 0.1),  # height up
    "L": (8, -0.1),  # height down
    "I": (5, 0.1),  # waist yaw up
    "K": (5, -0.1),  # waist yaw down
}
_GANTRY_COMMANDS = {
    "KEY_7": GantryCommandData(GantryCommand.LENGTH_ADJUST, {"amount": -0.1}),
    "KEY_8": GantryCommandData(GantryCommand.LENGTH_ADJUST, {"amount": 0.1}),
    "KEY_9": GantryCommandData(GantryCommand.TOGGLE),
    "KEY_0": GantryCommandData(GantryCommand.FORCE_ADJUST),
    "MINUS": GantryCommandData(GantryCommand.FORCE_SIGN_TOGGLE),
}


class ViewerInputController:
    """Keyboard-driven teleop + gantry controls for the IsaacSim viewport."""

    def __init__(self, simulator: IsaacSim) -> None:
        """Acquire the keyboard and register the callback. No-op (logged) if carb is unavailable.

        Parameters
        ----------
        simulator : IsaacSim
            The IsaacSim simulator instance whose commands/config/gantry this controller drives.
        """
        self.simulator = simulator
        try:
            # Import necessary modules
            import carb.input
            import omni.appwindow

            # Get the input interface
            self.input_interface = carb.input.acquire_input_interface()
            self.appwindow = omni.appwindow.get_default_app_window()
            self.keyboard = self.appwindow.get_keyboard()

            self._carb_input = carb.input
            self.keyboard_sub = self.input_interface.subscribe_to_keyboard_events(
                self.keyboard,
                lambda event, *args: self._on_keyboard_event(event, *args),
            )
            logger.info("Keyboard controls initialized")

        except Exception as e:
            logger.warning(f"Could not initialize keyboard controls: {e}")

    def _on_keyboard_event(self, event: Any, *args: Any, **kwargs: Any) -> bool:
        """Handle a carb keyboard event: mutate commands / tracking / gantry. Returns True if handled."""
        sim = self.simulator
        # Only process key press events
        if event.type != self._carb_input.KeyboardEventType.KEY_PRESS:
            return False
        key = event.input.name
        if key in _COMMAND_DELTAS:
            column, delta = _COMMAND_DELTAS[key]
            sim.commands[:, column] += delta
        elif key == "Z":  # zero the velocity commands
            sim.commands[:, :4] = 0
        elif key == "X":  # walk/stand toggle
            sim.commands[:, 4] = 1 - sim.commands[:, 4]
        elif key == "P":
            logger.info("Push Robots Requested")
            sim.push_requested = True
            return True
        elif key == "Y":
            self._toggle_camera_tracking()
            return True
        elif key in _GANTRY_COMMANDS:
            if sim.virtual_gantry:
                sim.virtual_gantry.handle_command(_GANTRY_COMMANDS[key])
            return True
        else:
            return False
        logger.info(f"Current Command: {sim.commands[:,]}")
        return True

    def _toggle_camera_tracking(self) -> None:
        """Flip viewer camera tracking on the sim config and (dis)engage the viewport controller."""
        sim = self.simulator
        was_enabled = sim.simulator_config.viewer.enable_tracking
        sim.simulator_config = dataclasses.replace(
            sim.simulator_config,
            viewer=dataclasses.replace(sim.simulator_config.viewer, enable_tracking=not was_enabled),
        )

        if sim.viewport_camera_controller is not None:
            if sim.simulator_config.viewer.enable_tracking and not was_enabled:
                # ENABLING tracking: capture current camera offset first
                sim.viewport_camera_controller.capture_current_camera_offset()
                sim.viewport_camera_controller.update_view_to_asset_root("robot")
            elif not sim.simulator_config.viewer.enable_tracking:
                # DISABLING tracking: freeze camera at current position
                # The callback only runs when origin_type == "asset_root", so setting it to
                # anything else will stop tracking while keeping the camera at its current position
                sim.viewport_camera_controller.cfg.origin_type = "static"

        status = "ON" if sim.simulator_config.viewer.enable_tracking else "OFF"
        logger.info(f"Camera tracking: {status}")
