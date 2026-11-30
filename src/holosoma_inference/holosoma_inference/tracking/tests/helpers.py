"""Shared builders for the tracker tests: release contracts, stub ONNX actors, clips and robot states."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from holosoma_inference.config.config_values.robot import g1_29dof
from holosoma_inference.tools.restamp_tracker_onnx import build_contract
from holosoma_inference.tools.tracker_specs import SPECS
from holosoma_inference.tracking.contract import TrackerContract

FIXTURES = Path(__file__).resolve().parent / "fixtures"
NUM_DOFS = 29
ROBOT_DOF_NAMES = tuple(g1_29dof.dof_names)
BODY_NAMES = (
    "pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link", "right_hip_roll_link",
    "right_knee_link", "right_ankle_roll_link", "torso_link", "left_shoulder_roll_link", "left_elbow_link",
    "left_wrist_yaw_link", "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link",
    "waist_yaw_link", "left_hip_pitch_link",
)  # fmt: skip


def export_record(kind: str) -> dict[str, Any]:
    """A training export's metadata (reduced): per-joint values, term names and the training config structure.

    Like the released checkpoints, the local export records its repeat-first history and the global exports
    record no history initialization (their training zero-filled). ``global-pose-validity`` is the global export
    with the trailing pose-validity input.
    """
    return json.loads((FIXTURES / f"holosoma_{kind.replace('-', '_')}_export.json").read_text())


def release_contract(kind: str) -> TrackerContract:
    return build_contract(export_record(kind)["metadata"], SPECS[f"holosoma-{kind}"])


def stub_weight(obs_dim: int) -> np.ndarray:
    i = np.arange(obs_dim, dtype=np.float64)[:, None]
    j = np.arange(NUM_DOFS, dtype=np.float64)[None, :]
    return (0.02 * np.sin(0.7 * i + 1.3 * j)).astype(np.float32)


def write_tracker_onnx(path: Path, metadata: dict[str, str], obs_dim: int, *, weight: np.ndarray | None = None) -> None:
    """An ``obs``/``time_step`` -> ``actions`` stub actor carrying ``metadata``."""
    weight = stub_weight(obs_dim) if weight is None else weight
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["obs", "W"], ["h"]), helper.make_node("Tanh", ["h"], ["actions"])],
        "tracker_stub",
        [
            helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, obs_dim]),
            helper.make_tensor_value_info("time_step", TensorProto.FLOAT, [1, 1]),
        ],
        [helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, NUM_DOFS])],
        initializer=[numpy_helper.from_array(weight, "W")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    for key, value in metadata.items():
        model.metadata_props.append(onnx.StringStringEntryProto(key=key, value=value))
    onnx.save(model, str(path))


def random_quat_wxyz(rng: np.random.Generator, count: int, max_angle: float) -> np.ndarray:
    axis = rng.standard_normal((count, 3))
    axis /= np.linalg.norm(axis, axis=-1, keepdims=True)
    angle = rng.uniform(-max_angle, max_angle, size=(count, 1))
    return np.concatenate([np.cos(angle / 2), axis * np.sin(angle / 2)], axis=-1)


def make_clip(frames: int, *, walking: bool, seed: int = 7) -> dict[str, np.ndarray]:
    """A smooth 50 Hz holosoma clip in the robot (SDK) joint order."""
    rng = np.random.default_rng(seed)
    t = np.arange(frames)[:, None] / 50.0
    phase = rng.uniform(0, 2 * np.pi, size=(1, NUM_DOFS))
    joints = 0.3 * np.sin(2 * np.pi * 0.8 * t + phase) + rng.normal(0, 0.05, size=(1, NUM_DOFS))
    yaw = (0.9 if walking else 0.0) + 0.6 * np.sin(2 * np.pi * 0.3 * t[:, 0])
    pitch = 0.1 * np.sin(2 * np.pi * 0.5 * t[:, 0])
    root_quat = np.stack(
        [np.cos(yaw / 2) * np.cos(pitch / 2), -np.sin(yaw / 2) * np.sin(pitch / 2),
         np.cos(yaw / 2) * np.sin(pitch / 2), np.sin(yaw / 2) * np.cos(pitch / 2)], axis=-1
    )  # fmt: skip
    speed = 1.2 if walking else 0.4
    root_pos = np.stack([speed * t[:, 0] + 0.7, 0.3 * np.sin(t[:, 0]) - 0.4, 0.76 + 0.02 * np.sin(4 * t[:, 0])], -1)
    num_bodies = len(BODY_NAMES)
    body_pos = root_pos[:, None, :] + rng.normal(0, 0.2, size=(1, num_bodies, 3)) * np.ones((frames, 1, 1))
    body_pos[:, 0] = root_pos
    body_quat = np.repeat(root_quat[:, None, :], num_bodies, axis=1)
    body_quat[:, 1:] = random_quat_wxyz(rng, num_bodies - 1, 1.0)[None]
    return {
        "fps": np.array(50),
        "joint_pos": np.concatenate([root_pos, root_quat, joints], axis=1),
        "joint_vel": np.zeros((frames, 6 + NUM_DOFS)),
        "body_pos_w": body_pos,
        "body_quat_w": body_quat,
        "body_names": np.array(BODY_NAMES),
        "joint_names": np.array(ROBOT_DOF_NAMES),
    }


def robot_state(
    rng: np.random.Generator, *, pos: np.ndarray | None = None, quat_wxyz: np.ndarray | None = None
) -> np.ndarray:
    """A robot-order state ``[pos | quat_wxyz | q | lin_vel_world | ang_vel_body | dq]`` of shape (1, 94)."""
    quat = random_quat_wxyz(rng, 1, 0.4)[0] if quat_wxyz is None else np.asarray(quat_wxyz)
    position = rng.normal(0, 0.3, 3) if pos is None else np.asarray(pos)
    lin_vel = rng.normal(0, 0.5, 3)
    ang_vel = rng.normal(0, 1.0, 3)
    q = rng.normal(0, 0.4, NUM_DOFS)
    dq = rng.normal(0, 2.0, NUM_DOFS)
    return np.concatenate([position, quat, q, lin_vel, ang_vel, dq]).astype(np.float32).astype(np.float64)[None]
