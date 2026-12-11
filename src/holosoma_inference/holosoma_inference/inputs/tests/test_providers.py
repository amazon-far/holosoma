"""Unit tests for input providers.

Tests cover:
- Command mappings
- Keyboard providers: queue-based poll, key-to-command mapping, velocity tracking
- InterfaceInput: merged velocity+command device, edge detection
- ROS2 providers: callback-to-command mapping, velocity clamping
- Factory methods on BasePolicy / LocomotionPolicy / WBT
- DualMode keyboard queue wiring
- _apply_velocity hook
"""

from collections import deque
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from holosoma_inference.inputs import create_input
from holosoma_inference.inputs.api.commands import StateCommand, VelCmd
from holosoma_inference.inputs.impl.joystick import JOYSTICK_COMMANDS
from holosoma_inference.inputs.impl.keyboard import (
    KEYBOARD_COMMANDS,
    KEYBOARD_VELOCITY_LOCOMOTION,
)

from .conftest import skip_dual_mode, skip_policies

# ---------------------------------------------------------------------------
# Fixtures: lightweight mock policy / interface objects
# ---------------------------------------------------------------------------


def _make_interface(**overrides):
    """Build a minimal mock interface with joystick methods."""
    iface = MagicMock()
    iface.get_joystick_msg.return_value = None
    iface.get_joystick_key.return_value = ""
    for k, v in overrides.items():
        setattr(iface, k, v)
    return iface


def _make_policy(**overrides):
    """Build a minimal mock policy with an interface and ROS2 topic config."""
    p = MagicMock()
    p.interface = _make_interface()
    p.config = SimpleNamespace(
        task=SimpleNamespace(
            ros_cmd_vel_topic="cmd_vel",
            ros_state_input_topic="holosoma/state_input",
            ros_vel_timeout=1.0,
        )
    )
    for k, v in overrides.items():
        setattr(p, k, v)
    return p


@pytest.fixture
def interface():
    return _make_interface()


# ============================================================================
# Command enum and mapping tests
# ============================================================================


class TestCommandMappings:
    def test_keyboard_no_velocity_keys_in_command_mapping(self):
        """Velocity keys are in KEYBOARD_VELOCITY_LOCOMOTION, not the command mapping."""
        for key in ("w", "s", "a", "d", "q", "e"):
            assert key not in KEYBOARD_COMMANDS


# ============================================================================
# Keyboard providers
# ============================================================================


class TestKeyboardListener:
    def test_get_keyboard_listener_returns_singleton(self):
        from holosoma_inference.inputs.impl import keyboard as kb_mod
        from holosoma_inference.inputs.impl.keyboard import _KeyboardListenerThread, get_keyboard_listener

        old = kb_mod._listener
        try:
            kb_mod._listener = None
            first = get_keyboard_listener()
            assert isinstance(first, _KeyboardListenerThread)
            assert get_keyboard_listener() is first
        finally:
            kb_mod._listener = old


class TestKeyboardInput:
    def _make(self, velocity_keys=None):
        from holosoma_inference.inputs.impl.keyboard import KeyboardInput

        queue = deque()
        return KeyboardInput(queue, velocity_keys)

    # --- Command tests ---

    @pytest.mark.parametrize(
        ("keys", "expected"),
        [
            (["]", "o", "i"], [StateCommand.START, StateCommand.STOP, StateCommand.INIT]),
            (
                ["v", "b", "f", "g", "r"],
                [
                    StateCommand.KP_DOWN_FINE,
                    StateCommand.KP_UP_FINE,
                    StateCommand.KP_DOWN,
                    StateCommand.KP_UP,
                    StateCommand.KP_RESET,
                ],
            ),
            (["2"], [StateCommand.SWITCH_POLICY_2]),
            (["=", "]", "z"], [StateCommand.STAND_TOGGLE, StateCommand.START, StateCommand.ZERO_VELOCITY]),
            (["m", "o"], [StateCommand.START_MOTION_CLIP, StateCommand.STOP]),
        ],
    )
    def test_poll_returns_mapped_commands(self, keys, expected):
        dev = self._make()
        dev._queue.extend(keys)
        dev.poll_velocity()  # drains queue, buffers commands
        assert dev.poll_commands() == expected

    def test_poll_skips_unmapped_keys(self):
        dev = self._make()
        dev._queue.extend(["unknown", "nope", "]"])
        dev.poll_velocity()
        assert dev.poll_commands() == [StateCommand.START]

    def test_poll_drains_queue(self):
        dev = self._make()
        dev._queue.append("]")
        dev.poll_velocity()
        assert dev.poll_commands() == [StateCommand.START]
        dev.poll_velocity()
        assert dev.poll_commands() == []

    # --- Velocity tests ---

    def test_poll_returns_velocity_command(self):
        dev = self._make(velocity_keys=KEYBOARD_VELOCITY_LOCOMOTION)
        dev._queue.append("w")
        vc = dev.poll_velocity()
        assert isinstance(vc, VelCmd)
        assert pytest.approx(vc.lin_vel[0]) == 0.1
        assert pytest.approx(vc.lin_vel[1]) == 0.0
        assert pytest.approx(vc.ang_vel) == 0.0

    def test_poll_accumulates_increments(self):
        dev = self._make(velocity_keys=KEYBOARD_VELOCITY_LOCOMOTION)
        dev._queue.extend(["w", "w", "a"])
        vc = dev.poll_velocity()
        assert pytest.approx(vc.lin_vel[0]) == 0.2
        assert pytest.approx(vc.lin_vel[1]) == 0.1

    def test_poll_angular_velocity(self):
        dev = self._make(velocity_keys=KEYBOARD_VELOCITY_LOCOMOTION)
        dev._queue.extend(["q", "e", "e"])
        vc = dev.poll_velocity()
        assert pytest.approx(vc.ang_vel) == 0.1

    def test_poll_returns_snapshot(self):
        dev = self._make(velocity_keys=KEYBOARD_VELOCITY_LOCOMOTION)
        dev._queue.append("w")
        vc1 = dev.poll_velocity()
        dev._queue.append("w")
        vc2 = dev.poll_velocity()
        assert pytest.approx(vc1.lin_vel[0]) == 0.1
        assert pytest.approx(vc2.lin_vel[0]) == 0.2

    def test_zero_resets_state(self):
        dev = self._make(velocity_keys=KEYBOARD_VELOCITY_LOCOMOTION)
        dev._queue.extend(["w", "a", "e"])
        dev.poll_velocity()
        dev.zero()
        vc = dev.poll_velocity()
        assert pytest.approx(vc.lin_vel[0]) == 0.0
        assert pytest.approx(vc.lin_vel[1]) == 0.0
        assert pytest.approx(vc.ang_vel) == 0.0

    def test_no_velocity_keys_returns_none(self):
        dev = self._make()
        dev._queue.append("w")
        assert dev.poll_velocity() is None
        assert len(dev._queue) == 0  # queue drained even without velocity keys

    def test_velocity_and_commands_from_same_queue(self):
        """Velocity keys and command keys are processed from a single drain."""
        dev = self._make(KEYBOARD_VELOCITY_LOCOMOTION)
        dev._queue.extend(["w", "]", "a", "="])
        vc = dev.poll_velocity()
        assert pytest.approx(vc.lin_vel[0]) == 0.1
        assert pytest.approx(vc.lin_vel[1]) == 0.1
        assert dev.poll_commands() == [StateCommand.START, StateCommand.STAND_TOGGLE]


# ============================================================================
# InterfaceInput (merged velocity + commands device)
# ============================================================================


def _joystick_msg(lx=0.0, ly=0.0, rx=0.0, keys=0):
    """Create a mock joystick message with stick and button data."""
    return SimpleNamespace(lx=lx, ly=ly, rx=rx, keys=keys)


class TestInterfaceInput:
    def test_poll_velocity_returns_none_when_no_msg(self, interface):
        from holosoma_inference.inputs.impl.interface import InterfaceInput

        interface.get_joystick_msg.return_value = None
        device = InterfaceInput(interface)
        assert device.poll_velocity() is None

    def test_poll_velocity_returns_velocity_command(self, interface):
        from holosoma_inference.inputs.impl.interface import InterfaceInput

        interface.get_joystick_msg.return_value = _joystick_msg(lx=0.0, ly=0.5, rx=-0.2)
        interface.get_joystick_key.return_value = ""

        device = InterfaceInput(interface)
        vc = device.poll_velocity()

        assert isinstance(vc, VelCmd)
        assert vc.lin_vel == pytest.approx((0.5, 0.0))
        assert vc.ang_vel == pytest.approx(0.2)

    def test_poll_velocity_applies_deadzone(self, interface):
        from holosoma_inference.inputs.impl.interface import InterfaceInput

        interface.get_joystick_msg.return_value = _joystick_msg(lx=0.05, ly=0.09, rx=0.03)
        interface.get_joystick_key.return_value = ""

        device = InterfaceInput(interface)
        vc = device.poll_velocity()

        assert vc.lin_vel == (0.0, 0.0)
        assert vc.ang_vel == 0.0

    def test_poll_velocity_returns_none_during_button_press(self, interface):
        from holosoma_inference.inputs.impl.interface import InterfaceInput

        interface.get_joystick_msg.return_value = _joystick_msg(ly=0.5, keys=256)
        interface.get_joystick_key.return_value = "A"

        device = InterfaceInput(interface)
        vc = device.poll_velocity()

        assert vc is None

    def test_poll_velocity_stick_axis_mapping(self, interface):
        from holosoma_inference.inputs.impl.interface import InterfaceInput

        interface.get_joystick_msg.return_value = _joystick_msg(lx=0.5, ly=0.3, rx=0.7)
        interface.get_joystick_key.return_value = ""

        device = InterfaceInput(interface)
        vc = device.poll_velocity()

        assert vc.lin_vel[0] == pytest.approx(0.3)  # ly
        assert vc.lin_vel[1] == pytest.approx(-0.5)  # -lx
        assert vc.ang_vel == pytest.approx(-0.7)  # -rx

    def test_poll_commands_rising_edge(self, interface):
        from holosoma_inference.inputs.impl.interface import InterfaceInput

        interface.get_joystick_msg.return_value = _joystick_msg(keys=256)
        interface.get_joystick_key.return_value = "A"

        device = InterfaceInput(interface)
        commands = device.poll_commands()
        assert commands == [StateCommand.START]

    def test_poll_commands_no_dispatch_on_hold(self, interface):
        from holosoma_inference.inputs.impl.interface import InterfaceInput

        interface.get_joystick_msg.return_value = _joystick_msg(keys=256)
        interface.get_joystick_key.return_value = "A"

        device = InterfaceInput(interface)
        device.poll_commands()  # first press

        # Second poll with same button held — no new rising edge
        assert device.poll_commands() == []

    def test_falling_edge_not_dispatched(self, interface):
        from holosoma_inference.inputs.impl.interface import InterfaceInput

        interface.get_joystick_msg.return_value = _joystick_msg(keys=256)
        interface.get_joystick_key.return_value = "A"
        device = InterfaceInput(interface)
        device.poll_commands()

        interface.get_joystick_msg.return_value = _joystick_msg(keys=0)
        interface.get_joystick_key.return_value = ""
        assert device.poll_commands() == []

    def test_poll_commands_unmapped_ignored(self, interface):
        from holosoma_inference.inputs.impl.interface import InterfaceInput

        interface.get_joystick_msg.return_value = _joystick_msg(keys=999)
        interface.get_joystick_key.return_value = "UNKNOWN"

        device = InterfaceInput(interface)
        assert device.poll_commands() == []

    def test_poll_velocity_then_commands(self, interface):
        """poll_velocity reads sticks, poll_commands reads buttons independently."""
        from holosoma_inference.inputs.impl.interface import InterfaceInput

        interface.get_joystick_msg.return_value = _joystick_msg(ly=0.5, keys=256)
        interface.get_joystick_key.return_value = "A"

        device = InterfaceInput(interface)

        # poll_velocity returns None (buttons pressed suppress sticks)
        vc = device.poll_velocity()
        assert vc is None

        # poll_commands reads joystick independently — "A" is a rising edge
        commands = device.poll_commands()
        assert commands == [StateCommand.START]


# ============================================================================
# ROS2 providers
# ============================================================================


class TestRos2Input:
    def _make(self):
        from holosoma_inference.inputs.impl.ros2 import Ros2Input

        return Ros2Input("cmd_vel", "holosoma/state_input")

    # --- Velocity tests ---

    def test_vel_callback_stores_velocity(self):
        prov = self._make()
        msg = SimpleNamespace(
            twist=SimpleNamespace(
                linear=SimpleNamespace(x=0.5, y=-0.3),
                angular=SimpleNamespace(z=0.8),
            )
        )
        prov._vel_callback(msg)
        vc = prov.poll_velocity()

        assert isinstance(vc, VelCmd)
        assert vc.lin_vel == pytest.approx((0.5, -0.3))
        assert vc.ang_vel == pytest.approx(0.8)

    @pytest.mark.parametrize(
        ("raw", "clamped"),
        [
            ((5.0, -5.0, 99.0), ((1.0, -1.0), 1.0)),
            ((0.0, 0.0, -99.0), ((0.0, 0.0), -1.0)),
            ((1.0, -1.0, 1.0), ((1.0, -1.0), 1.0)),
        ],
    )
    def test_vel_callback_clamps_to_range(self, raw, clamped):
        prov = self._make()
        x, y, z = raw
        msg = SimpleNamespace(
            twist=SimpleNamespace(
                linear=SimpleNamespace(x=x, y=y),
                angular=SimpleNamespace(z=z),
            )
        )
        prov._vel_callback(msg)
        vc = prov.poll_velocity()

        assert (vc.lin_vel, vc.ang_vel) == clamped

    def test_zero_resets_velocity(self):
        prov = self._make()
        msg = SimpleNamespace(
            twist=SimpleNamespace(
                linear=SimpleNamespace(x=0.5, y=0.3),
                angular=SimpleNamespace(z=0.1),
            )
        )
        prov._vel_callback(msg)
        prov.zero()
        vc = prov.poll_velocity()
        assert vc.lin_vel == (0.0, 0.0)
        assert vc.ang_vel == 0.0

    # --- Command tests ---

    def test_known_commands_queued(self):
        prov = self._make()
        prov._cmd_callback(SimpleNamespace(data="start"))
        prov._cmd_callback(SimpleNamespace(data="stop"))
        prov._cmd_callback(SimpleNamespace(data="init"))

        assert prov.poll_commands() == [StateCommand.START, StateCommand.STOP, StateCommand.INIT]

    def test_walk_stand_commands(self):
        prov = self._make()
        prov._cmd_callback(SimpleNamespace(data="walk"))
        prov._cmd_callback(SimpleNamespace(data="stand"))

        assert prov.poll_commands() == [StateCommand.WALK, StateCommand.STAND]

    @pytest.mark.parametrize(("data", "logged"), [("bogus", "bogus"), ("   ", "unknown command")])
    def test_unknown_command_warns(self, data, logged):
        from io import StringIO

        from loguru import logger

        sink = StringIO()
        handler_id = logger.add(sink, format="{message}", level="WARNING")
        try:
            prov = self._make()
            prov._cmd_callback(SimpleNamespace(data=data))
            assert prov.poll_commands() == []
            assert logged in sink.getvalue().lower()
        finally:
            logger.remove(handler_id)

    def test_whitespace_and_case_normalization(self):
        prov = self._make()
        prov._cmd_callback(SimpleNamespace(data="  WALK  "))

        assert prov.poll_commands() == [StateCommand.WALK]

    def test_poll_drains_queue(self):
        prov = self._make()
        prov._cmd_callback(SimpleNamespace(data="start"))
        assert prov.poll_commands() == [StateCommand.START]
        assert prov.poll_commands() == []

    # --- Combined tests ---

    def test_same_object_for_both_roles(self):
        """A single Ros2Input handles velocity and commands simultaneously."""
        prov = self._make()
        prov._vel_callback(
            SimpleNamespace(
                twist=SimpleNamespace(
                    linear=SimpleNamespace(x=0.5, y=0.0),
                    angular=SimpleNamespace(z=0.0),
                )
            )
        )
        prov._cmd_callback(SimpleNamespace(data="start"))

        vc = prov.poll_velocity()
        cmds = prov.poll_commands()

        assert vc.lin_vel[0] == pytest.approx(0.5)
        assert cmds == [StateCommand.START]


# ============================================================================
# Factory methods (BasePolicy / Locomotion / WBT)
# ============================================================================


@skip_policies
class TestCreateInputFactory:
    def _make_policy_for_factory(self, monkeypatch=None, **overrides):
        p = _make_policy()
        p.use_joystick = overrides.pop("use_joystick", True)
        del p._shared_hardware_source
        if monkeypatch is not None:
            p.logger = MagicMock()
        for k, v in overrides.items():
            setattr(p, k, v)
        return p

    def test_keyboard_returns_keyboard_input(self, monkeypatch):
        from holosoma_inference.inputs.impl.keyboard import KeyboardInput

        p = self._make_policy_for_factory(monkeypatch)
        result = create_input(p, "keyboard", "velocity")
        assert isinstance(result, KeyboardInput)
        assert result._mapping == KEYBOARD_COMMANDS

    def test_interface_returns_interface_input(self):
        from holosoma_inference.inputs.impl.interface import InterfaceInput

        p = self._make_policy_for_factory()
        result = create_input(p, "interface", "velocity")
        assert isinstance(result, InterfaceInput)
        assert result._mapping == JOYSTICK_COMMANDS

    def test_joystick_maps_to_usb_joystick(self, monkeypatch):
        pytest.importorskip("evdev")
        from holosoma_inference.inputs.impl import usb_joystick

        sentinel = MagicMock()
        monkeypatch.setattr(usb_joystick, "UsbJoystickInput", lambda **_: sentinel)

        p = self._make_policy_for_factory()
        p.config = SimpleNamespace(task=SimpleNamespace(joystick_device=0))
        result = create_input(p, "joystick", "velocity")
        assert result is sentinel

    def test_ros2_returns_ros2_input(self):
        from holosoma_inference.inputs.impl.ros2 import Ros2Input

        p = self._make_policy_for_factory()
        result = create_input(p, "ros2", "velocity")
        assert isinstance(result, Ros2Input)

    def test_unknown_source_raises(self):
        p = self._make_policy_for_factory()
        with pytest.raises(ValueError, match="Unknown input source"):
            create_input(p, "invalid", "velocity")

    def test_joystick_fallback_to_keyboard(self, monkeypatch):
        from holosoma_inference.inputs.impl.keyboard import KeyboardInput

        p = self._make_policy_for_factory(monkeypatch, use_joystick=False)
        result = create_input(p, "interface", "velocity")
        assert isinstance(result, KeyboardInput)

    def test_both_same_source_shares_object(self):
        """When both channels use the same source, _create_input_providers shares one object."""
        from holosoma_inference.inputs.impl.interface import InterfaceInput
        from holosoma_inference.policies.base import BasePolicy

        p = self._make_policy_for_factory()
        p.config = SimpleNamespace(task=SimpleNamespace(velocity_input="interface", state_input="interface"))
        BasePolicy._create_input_providers(p)
        assert p._velocity_input is p._command_provider
        assert isinstance(p._velocity_input, InterfaceInput)

    def test_both_keyboard_shares_object(self, monkeypatch):
        from holosoma_inference.inputs.impl.keyboard import KeyboardInput
        from holosoma_inference.policies.base import BasePolicy

        p = self._make_policy_for_factory(monkeypatch, use_joystick=False)
        p.config = SimpleNamespace(task=SimpleNamespace(velocity_input="keyboard", state_input="keyboard"))
        BasePolicy._create_input_providers(p)
        assert p._velocity_input is p._command_provider
        assert isinstance(p._velocity_input, KeyboardInput)

    def test_different_sources_create_separate_providers(self, monkeypatch):
        from holosoma_inference.inputs.impl.keyboard import KeyboardInput
        from holosoma_inference.inputs.impl.ros2 import Ros2Input
        from holosoma_inference.policies.base import BasePolicy

        # Prevent rclpy import in start()
        monkeypatch.setattr(Ros2Input, "start", lambda *_: None)

        p = self._make_policy_for_factory(monkeypatch, use_joystick=False)
        p.config = SimpleNamespace(
            task=SimpleNamespace(
                velocity_input="keyboard",
                state_input="ros2",
                ros_cmd_vel_topic="cmd_vel",
                ros_state_input_topic="holosoma/state_input",
                ros_vel_timeout=1.0,
            )
        )
        BasePolicy._create_input_providers(p)
        assert isinstance(p._velocity_input, KeyboardInput)
        assert isinstance(p._command_provider, Ros2Input)
        assert p._velocity_input is not p._command_provider

    def test_velocity_role_gets_velocity_keys(self, monkeypatch):
        from holosoma_inference.inputs.impl.keyboard import KeyboardInput

        p = self._make_policy_for_factory(monkeypatch)
        result = create_input(p, "keyboard", "velocity")
        assert type(result) is KeyboardInput
        assert result._velocity_keys is KEYBOARD_VELOCITY_LOCOMOTION

    def test_command_role_gets_no_velocity_keys(self, monkeypatch):
        from holosoma_inference.inputs.impl.keyboard import KeyboardInput

        p = self._make_policy_for_factory(monkeypatch)
        result = create_input(p, "keyboard", "command")
        assert type(result) is KeyboardInput
        assert result._velocity_keys is None


# ============================================================================
# _apply_velocity hook
# ============================================================================


@skip_policies
class TestApplyVelocity:
    def test_base_policy_passthrough(self):
        from holosoma_inference.policies.base import BasePolicy

        bp = SimpleNamespace(native=MagicMock())
        BasePolicy._apply_velocity(bp, VelCmd((0.5, -0.3), 0.8))
        bp.native.velocity.assert_called_once_with(0.5, -0.3, 0.8)


# ============================================================================
# DualMode keyboard queue wiring
# ============================================================================


@skip_dual_mode
class TestDualModeKeyboardQueueWiring:
    def test_shared_queue_no_stale_accumulation(self):
        """Both policies share one input queue — no stale commands after switch."""
        from holosoma_inference.inputs.impl.keyboard import KeyboardInput, _KeyboardListenerThread
        from holosoma_inference.policies.dual_mode import DualModePolicy

        dual = object.__new__(DualModePolicy)
        dual.primary = _make_policy()
        dual.secondary = _make_policy()
        dual.active = dual.primary
        dual.active_label = "primary"

        listener = _KeyboardListenerThread()
        q = listener.subscribe()

        dev = KeyboardInput(q, KEYBOARD_VELOCITY_LOCOMOTION)
        # Both policies share the same input provider
        dual.primary._velocity_input = dev
        dual.primary._command_provider = dev
        dual.secondary._velocity_input = dev
        dual.secondary._command_provider = dev

        dual.primary._dispatch_command = MagicMock()
        dual.secondary._dispatch_command = MagicMock()

        dual._setup_command_intercept()

        # Simulate keypresses while primary is active
        for sub_q in listener._subscribers:
            sub_q.extend(["]", "w", "o"])

        # Primary drains the shared queue
        dual.active._command_provider.poll_velocity()
        cmds = dual.active._command_provider.poll_commands()
        assert cmds == [StateCommand.START, StateCommand.STOP]

        # Switch to secondary
        dual._handle_mode_switch()

        # Queue is already empty — no stale commands
        cmds_after = dual.active._command_provider.poll_commands()
        assert cmds_after == []
