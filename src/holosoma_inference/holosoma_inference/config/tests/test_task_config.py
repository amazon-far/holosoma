"""Tests for task input source configuration."""

import pytest

from holosoma_inference.config.config_types.task import TaskConfig


@pytest.mark.parametrize(
    ("shortcut", "velocity_input"),
    [("use_joystick", "interface"), ("use_usb_joystick", "joystick"), ("use_keyboard", "keyboard")],
)
def test_shortcut_sets_both_channels(shortcut, velocity_input):
    tc = TaskConfig(model_path="test.onnx", **{shortcut: True})
    assert tc.velocity_input == velocity_input
    assert tc.state_input == velocity_input


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"use_joystick": True, "velocity_input": "ros2"}, "Cannot combine"),
        ({"use_joystick": True, "state_input": "ros2"}, "Cannot combine"),
        ({"use_joystick": True, "velocity_input": "ros2", "state_input": "ros2"}, "Cannot combine"),
        ({"use_usb_joystick": True, "velocity_input": "ros2"}, "Cannot combine"),
        ({"use_keyboard": True, "velocity_input": "ros2"}, "Cannot combine"),
        ({"use_keyboard": True, "state_input": "joystick"}, "Cannot combine"),
        ({"use_joystick": True, "use_usb_joystick": True}, "Cannot combine multiple input shortcuts"),
        ({"use_keyboard": True, "use_joystick": True}, "Cannot combine multiple input shortcuts"),
    ],
)
def test_conflicting_inputs_rejected(kwargs, match):
    with pytest.raises(Exception, match=match):
        TaskConfig(model_path="test.onnx", **kwargs)


class TestDefaultConfigs:
    def test_default_configs_use_keyboard(self):
        from holosoma_inference.config.config_values.task import TASK_REGISTRY as DEFAULTS

        for name, config in DEFAULTS.items():
            assert config.velocity_input == "keyboard", f"{name}: unexpected velocity_input"
            assert config.state_input == "keyboard", f"{name}: unexpected state_input"
