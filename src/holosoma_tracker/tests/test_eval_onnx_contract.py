"""The HumanTracker backends' contract reader on one- and two-input ONNX graphs, built in memory."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import yaml
from onnx import TensorProto, helper

import holosoma_tracker
from holosoma_tracker.eval.humantracker import holosoma_contract as contract

PACKAGE_DIR = Path(holosoma_tracker.__file__).resolve().parent
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "holosoma_local_actor_contract.json"
OBS_DIM, ACTION_DIM = 12, 4


def _policy(with_time_step: bool, metadata: dict[str, str] | None = None) -> bytes:
    """``actions = obs @ W``: a linear actor with the export's input/output names, optionally with ``time_step``."""
    weights = np.arange(OBS_DIM * ACTION_DIM, dtype=np.float32).reshape(OBS_DIM, ACTION_DIM) / 10.0
    inputs = [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, OBS_DIM])]
    if with_time_step:
        inputs.append(helper.make_tensor_value_info("time_step", TensorProto.FLOAT, [1, 1]))
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["obs", "W"], ["actions"])],
        "actor",
        inputs,
        [helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, ACTION_DIM])],
        [helper.make_tensor("W", TensorProto.FLOAT, weights.shape, weights.ravel().tolist())],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    for key, value in (metadata or {}).items():
        model.metadata_props.add(key=key, value=value)
    onnx.checker.check_model(model)
    return model.SerializeToString()


def _session(model: bytes) -> ort.InferenceSession:
    return ort.InferenceSession(model, providers=["CPUExecutionProvider"])


def test_one_and_two_input_graphs_give_the_same_actions() -> None:
    obs = np.random.default_rng(0).standard_normal((1, OBS_DIM)).astype(np.float32)
    actions = {}
    for with_time_step in (False, True):
        session = _session(_policy(with_time_step))
        inputs = {i.name: i.shape for i in session.get_inputs()}
        obs_dim, has_time_step = contract.policy_inputs(inputs)
        assert obs_dim == OBS_DIM
        assert has_time_step is with_time_step
        feed = contract.feed(obs, has_time_step)
        assert set(feed) == set(inputs)
        actions[with_time_step] = session.run(["actions"], feed)[0]
    assert np.array_equal(actions[False], actions[True])


def test_unexpected_inputs_are_refused() -> None:
    with pytest.raises(ValueError, match="neither"):
        contract.policy_inputs({"g1_input": [1, 640], "proprioception": [1, 930]})
    with pytest.raises(ValueError, match="neither"):
        contract.policy_inputs({"obs": [1, 12], "time_step": [1, 1], "extra": [1]})


RELEASE_KEYS = ("dof_names", "kp", "kd", "action_scale", "default_joint_pos", "observation_names")


def _release_and_training_metadata() -> tuple[dict[str, str], dict[str, str]]:
    """Release-contract metadata (no training config) and training metadata of the same Holosoma-Local actor."""
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    training = {**fixture["metadata"], "experiment_config": json.dumps(fixture["experiment_config"])}
    release = {key: fixture["metadata"][key] for key in RELEASE_KEYS}
    return release, training


def test_release_metadata_gives_the_training_values() -> None:
    release, training = _release_and_training_metadata()
    assert "experiment_config" not in release
    assert contract.effort_limits(release) == contract.effort_limits(training)
    assert contract.default_joint_angles(release) == contract.default_joint_angles(training)
    # float32 default pose in the release contract, the config's decimals in the training metadata
    assert json.loads(release["default_joint_pos"])[0] != -0.312
    assert contract.default_joint_angles(release)["left_hip_pitch_joint"] == -0.312


def test_metadata_read_from_a_session() -> None:
    release, _ = _release_and_training_metadata()
    release |= {"holosoma_tracker_history_initialization": "repeat_first", "holosoma_tracker_anchor_body": "pelvis"}
    meta = _session(_policy(with_time_step=False, metadata=release)).get_modelmeta().custom_metadata_map
    assert contract.history_initialization(meta, "zero") == "repeat_first"
    assert contract.anchor_body(meta) == "pelvis"
    assert contract.history_initialization({}, "zero") == "zero"


def test_effort_table_is_the_model15_plant() -> None:
    plant = yaml.safe_load((PACKAGE_DIR / "robots" / "g1_model15.yaml").read_text(encoding="utf-8"))
    assert {joint["name"]: float(joint["effort_limit"]) for joint in plant["joints"]} == contract.G1_EFFORT_LIMITS


def test_future_frames_and_global_modes() -> None:
    layout = [
        {"name": "actor_obs", "history_length": 9, "terms": [{"name": "obs0", "kind": "projected_gravity", "dim": 3}]},
        {"name": "actor_targets", "history_length": 1, "terms": [{"name": "a", "dim": 145, "frames": [0, 2, 4, 6, 8]}]},
    ]
    release = {
        "holosoma_tracker_observation_layout": json.dumps(layout),
        "holosoma_tracker_kind": "global",
        "holosoma_tracker_tracking_modes": json.dumps(["full_body", "five_point", "three_point", "two_point"]),
    }
    assert contract.future_frames(release) == contract.REFERENCE_FRAMES
    assert contract.is_global_export(release)
    assert contract.global_variant(release) == contract.GLOBAL_VARIANT
    assert contract.tracking_modes(release) == ["dense_29dof", "five_point", "three_point", "two_point"]
    assert not contract.is_global_export({"holosoma_tracker_kind": "local"})
    assert not contract.is_global_export({})
    assert contract.tracking_modes({"holosoma_tracker_kind": "global"}) == []
    assert contract.future_frames({}) is None
    assert contract.future_frames({"holosoma_tracker_observation_layout": json.dumps(layout[:1])}) is None
    disagree = [*layout, {"name": "x", "history_length": 1, "terms": [{"name": "b", "dim": 29, "frames": [0, 1]}]}]
    with pytest.raises(ValueError, match="disagree"):
        contract.future_frames({"holosoma_tracker_observation_layout": json.dumps(disagree)})
