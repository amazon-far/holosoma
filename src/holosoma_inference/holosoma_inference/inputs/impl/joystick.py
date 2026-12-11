"""Joystick device-to-command mappings."""

from __future__ import annotations

from holosoma_inference.inputs.api.commands import StateCommand, VelCmd

STICK_DEADZONE = 0.1

# ---------------------------------------------------------------------------
# Joystick mappings
# ---------------------------------------------------------------------------

JOYSTICK_COMMANDS: dict[str, StateCommand] = {
    "A": StateCommand.START,
    "B": StateCommand.STOP,
    "Y": StateCommand.INIT,
    "up": StateCommand.KP_UP,
    "down": StateCommand.KP_DOWN,
    "left": StateCommand.KP_DOWN_FINE,
    "right": StateCommand.KP_UP_FINE,
    "F1": StateCommand.KP_RESET,
    "select": StateCommand.NEXT_POLICY,
    "L1+R1": StateCommand.KILL,
    "start": StateCommand.STAND_TOGGLE,
    "L2": StateCommand.ZERO_VELOCITY,
    "select+A": StateCommand.START_MOTION_CLIP,
    "X": StateCommand.SWITCH_MODE,
}


def _sticks_to_velcmd(lx: float, ly: float, rx: float) -> VelCmd:
    """Map stick axes to a velocity command: ``ly`` forward, ``-lx`` lateral, ``-rx`` yaw, with deadzone."""
    lin_x = ly if abs(ly) > STICK_DEADZONE else 0.0
    lin_y = -lx if abs(lx) > STICK_DEADZONE else 0.0
    ang_z = -rx if abs(rx) > STICK_DEADZONE else 0.0
    return VelCmd((lin_x, lin_y), ang_z)
