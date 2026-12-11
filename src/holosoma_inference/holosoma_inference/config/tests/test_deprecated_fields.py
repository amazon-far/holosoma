"""Tests for the deprecated, unread RobotConfig and TaskConfig fields."""

import dataclasses
import warnings

import pytest

from holosoma_inference.config.config_types.task import Ros2DepthConsumerConfig
from holosoma_inference.config.config_values.inference import INFERENCE_REGISTRY


def test_presets_set_no_deprecated_field():
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        for preset in INFERENCE_REGISTRY.values():
            for config in filter(None, (preset, preset.secondary)):
                dataclasses.replace(config.robot)
                dataclasses.replace(config.task)


@pytest.mark.parametrize(
    ("section", "field", "value"),
    [
        ("robot", "dof_names_upper_body", ("waist_yaw_joint",)),
        ("robot", "torso_link_name", "pelvis"),
        ("robot", "num_upper_body_joints", 16),
        ("task", "joystick_type", "ps4"),
        ("task", "depth", Ros2DepthConsumerConfig(topics=("depth",))),
    ],
)
def test_setting_a_deprecated_field_warns(section, field, value):
    config = getattr(INFERENCE_REGISTRY["g1-29dof-loco"], section)
    with pytest.warns(FutureWarning, match=rf"{type(config).__name__}\.{field} is deprecated .* after 2027-03-01"):
        dataclasses.replace(config, **{field: value})
