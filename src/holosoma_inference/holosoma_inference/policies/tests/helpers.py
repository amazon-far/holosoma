"""Shared builders for the runner tests."""

from __future__ import annotations

import runpy
from dataclasses import replace
from pathlib import Path

import holosoma_inference as inference
from holosoma_inference.config.config_types.contextual import ContextualConfig
from holosoma_inference.config.config_types.inference import InferenceConfig
from holosoma_inference.config.config_types.observation import ObservationConfig
from holosoma_inference.config.config_types.robot import RobotConfig

HOLOSOMA_CPP_TESTS = Path(__file__).resolve().parents[3] / "holosoma_cpp" / "tests"

THREE_JOINT_ROBOT = RobotConfig(
    robot_type="test",
    robot="test",
    num_joints=3,
    num_motors=3,
    dof_names=("hip", "knee", "ankle"),
    dof_names_upper_body=(),
    dof_names_lower_body=("hip", "knee", "ankle"),
    default_dof_angles=(0.1, 0.2, 0.3),
    default_motor_angles=(0.1, 0.2, 0.3),
    motor2joint=(0, 1, 2),
    joint2motor=(0, 1, 2),
)


def velocity_models() -> dict:
    """The globals of ``gen_velocity_models.py``: ``EXPORT`` and ``export_stub``."""
    return runpy.run_path(str(HOLOSOMA_CPP_TESTS / "gen_velocity_models.py"))


def three_joint_contextual_config(tmp_path: Path, contextual: ContextualConfig | None = None) -> InferenceConfig:
    """A 3-joint robot over the generated contextual graph, which takes 2x3 depth frames.

    ``contextual`` defaults to the primitive ``simple`` discretizer with an empty IMU-to-obs chain.
    """
    path = tmp_path / "contextual.onnx"
    runpy.run_path(str(HOLOSOMA_CPP_TESTS / "gen_contextual_models.py"))["write_model"](path)
    if contextual is None:
        contextual = ContextualConfig(discretizer="simple", depth_height=2, depth_width=3, imu_to_obs_joint_chain=())
    base = inference.get_config("g1-29dof-loco")
    return replace(
        base,
        robot=THREE_JOINT_ROBOT,
        observation=ObservationConfig({"actor_obs": []}, {}, {}, {}),
        task=replace(base.task, model_path=str(path), use_phase=False),
        contextual=contextual,
        secondary=None,
    )
