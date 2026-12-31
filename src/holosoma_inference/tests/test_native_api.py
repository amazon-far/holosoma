"""Exercise the installed native library with a real ONNX model, no robot SDK."""

import gc
import json
import os
import runpy
import signal
import subprocess
import sys
import time
import weakref
from dataclasses import replace
from importlib.resources import files
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper
from pydantic.dataclasses import dataclass

import holosoma_inference as inference
from holosoma_inference.config.config_types.robot import RobotConfig


@pytest.fixture
def native_config(tmp_path):
    config = inference.get_config("g1-29dof-loco")
    obs = config.observation
    width = sum(obs.obs_dims[name] for name in obs.obs_dict["actor_obs"]) * obs.history_length_dict.get("actor_obs", 1)
    weights = np.zeros((width, 29), dtype=np.float32)
    weights[:29] = np.eye(29, dtype=np.float32)
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["actor_obs", "weights"], ["actions"])],
        "native-api-fixture",
        [helper.make_tensor_value_info("actor_obs", TensorProto.FLOAT, [1, width])],
        [helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, 29])],
        [numpy_helper.from_array(weights, "weights")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    helper.set_model_props(model, {"kp": json.dumps([40.0] * 29), "kd": json.dumps([2.0] * 29)})
    path = tmp_path / "policy.onnx"
    onnx.save(model, path)
    return replace(config, task=replace(config.task, model_path=str(path)), secondary=None), width


def test_library_import_has_no_robot_side_effects():
    code = (
        "import sys; import holosoma_inference; from holosoma_inference import _native; "
        "assert not any(n in sys.modules for n in "
        "('unitree_interface','rclpy','pinocchio','holosoma_inference.sdk'))"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_contextual_config_and_inputs_use_the_same_native_policy(tmp_path):
    from holosoma_inference.config.config_types.contextual import ContextualConfig
    from holosoma_inference.config.config_types.observation import ObservationConfig

    generator = Path(__file__).parents[1] / "holosoma_cpp/tests/gen_contextual_models.py"
    path = tmp_path / "contextual.onnx"
    runpy.run_path(str(generator))["write_model"](path)
    base = inference.get_config("g1-29dof-loco")
    robot = RobotConfig(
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
    config = replace(
        base,
        robot=robot,
        observation=ObservationConfig({"actor_obs": []}, {}, {}, {}),
        task=replace(base.task, model_path=str(path), use_phase=False),
        contextual=ContextualConfig(discretizer="simple", depth_height=2, depth_width=3, imu_to_obs_joint_chain=()),
        secondary=None,
    )
    # The continuous family is the default, so a primitive export without a discretizer is
    # refused with the fix named, not with a bare missing-key error.
    with pytest.raises(RuntimeError, match='needs a discretizer \\(discretizer: "simple"\\)'):
        inference.get_policy_from_preset(replace(config, contextual=replace(config.contextual, discretizer=None)))
    policy = inference.get_policy_from_preset(config)
    assert isinstance(policy._engine, inference.Policy)
    inputs = inference.ContextualInput()
    inputs.monotonic_time = 1
    state = np.zeros(19)
    state[3] = 1
    state[7:10] = robot.default_dof_angles
    first = policy.step_contextual(state, inputs)
    np.testing.assert_allclose(first.q, [15.1, -9.8, 40.3])
    np.testing.assert_array_equal(first.kp, [10, 20, 30])
    inputs.monotonic_time = 2
    second = policy.step_contextual(state, inputs)
    np.testing.assert_array_equal(policy.last_observation[12:15], [20, -20, 5])
    np.testing.assert_allclose(second.q, [60.1, -9.8, 40.3])
    with pytest.raises(ValueError, match="ContextualInput"):
        policy.step_state(state)
    policy.reset()
    np.testing.assert_allclose(policy.step_contextual(state, inputs).q, first.q)
    # A zero orientation is a fault through the Python binding too, not an upright robot.
    broken = state.copy()
    broken[3] = 0
    with pytest.raises(ValueError, match="orientation"):
        policy.step_contextual(broken, inputs)


def test_contextual_imu_to_obs_chain_and_depth_age_cross_the_native_config_boundary(tmp_path):
    import json

    from holosoma_inference import _native
    from holosoma_inference.config.config_types.contextual import ContextualConfig
    from holosoma_inference.config.config_types.observation import ObservationConfig
    from holosoma_inference.native import _native_config

    generator = Path(__file__).parents[1] / "holosoma_cpp/tests/gen_contextual_models.py"
    path = tmp_path / "contextual.onnx"
    runpy.run_path(str(generator))["write_model"](path)
    base = inference.get_config("g1-29dof-loco")
    robot = RobotConfig(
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

    def config(contextual):
        return replace(
            base,
            robot=robot,
            observation=ObservationConfig({"actor_obs": []}, {}, {}, {}),
            task=replace(base.task, model_path=str(path), use_phase=False),
            contextual=contextual,
            secondary=None,
        )

    # The default G1 waist chain names joints this robot does not have: loud, not skipped.
    with pytest.raises(ValueError, match="imu_to_obs_joint_chain"):
        inference.get_policy_from_preset(config(ContextualConfig(discretizer="simple", depth_height=2, depth_width=3)))
    chained = config(
        ContextualConfig(discretizer="simple", depth_height=2, depth_width=3, imu_to_obs_joint_chain=(("hip", "x"),))
    )
    policy = inference.get_policy_from_preset(chained)
    state = np.zeros(19)
    state[3] = 1
    state[7:10] = (np.pi / 2, 0.2, 0.3)
    inputs = inference.ContextualInput()
    policy.step_contextual(state, inputs)
    # Upright IMU, hip rolled 90 degrees about x: gravity lands on the chained frame's y axis.
    np.testing.assert_allclose(policy.last_observation[:3], [0, -1, 0], atol=1e-6)
    for bad in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError, match="max_depth_age_s"):
            ContextualConfig(max_depth_age_s=bad)
        # The native parser holds the same line for configs that skip the Python dataclass.
        document = json.loads(_native_config(chained))
        document["contextual"]["max_depth_age_s"] = bad
        with pytest.raises(RuntimeError, match="max_depth_age_s"):
            _native.Policy.from_config(json.dumps(document), True)


def test_the_d435i_preset_keeps_the_primitive_command_interface_its_students_were_trained_on():
    contextual = inference.get_config("g1-29dof-depth-d435i").contextual
    assert contextual.discretizer == "simple"
    assert contextual.require_climb_head is False


def test_continuous_velocity_command_crosses_the_native_config_boundary(tmp_path):
    from holosoma_inference import _native
    from holosoma_inference.config.config_types.contextual import ContextualConfig
    from holosoma_inference.config.config_types.observation import ObservationConfig
    from holosoma_inference.native import _native_config

    generator = runpy.run_path(str(Path(__file__).parents[1] / "holosoma_cpp/tests/gen_velocity_models.py"))
    metadata = generator["EXPORT"]["metadata_props"]
    path = tmp_path / "velocity.onnx"
    generator["export_stub"](path, metadata)
    base = inference.get_config("g1-29dof-loco")
    assert list(base.robot.dof_names) == json.loads(metadata["dof_names"])

    def config(contextual):
        return replace(
            base,
            observation=ObservationConfig({"actor_obs": []}, {}, {}, {}),
            task=replace(base.task, model_path=str(path), use_phase=False),
            contextual=contextual,
            secondary=None,
        )

    # The defaults select the continuous velocity command, so a bare config drives this export.
    continuous = config(ContextualConfig())
    document = json.loads(_native_config(continuous))
    # None crosses as null, never as a sentinel word, and the frame stays unset.
    assert document["contextual"]["discretizer"] is None
    assert document["contextual"]["require_climb_head"] is False
    assert document["contextual"]["imu_to_obs_joint_chain"] is None
    policy = inference.get_policy_from_preset(continuous)
    n = base.robot.num_joints
    state = np.zeros(13 + 2 * n)
    state[3] = 1
    state[7 : 7 + n] = base.robot.default_dof_angles
    inputs = inference.ContextualInput()
    inputs.velocity = (0.4, -0.1, 0.2)
    inputs.depth = [0.0] * (58 * 87)
    command = policy.step_contextual(state, inputs)
    np.testing.assert_allclose(policy.last_observation[95:98], [0.4, -0.1, 0.2], rtol=1e-6)
    np.testing.assert_allclose(command.kp, json.loads(metadata["kp"]))

    # A continuous model has no climb head to require.
    with pytest.raises(ValueError, match="require_climb_head"):
        inference.get_policy_from_preset(config(ContextualConfig(require_climb_head=True)))
    # The native defaults agree: a section without the two keys builds the same continuous policy.
    absent = dict(document)
    absent["contextual"] = {
        k: v for k, v in document["contextual"].items() if k not in ("discretizer", "require_climb_head")
    }
    _native.Policy.from_config(json.dumps(absent), True)
    # A primitive discretizer refuses this export by name.
    document["contextual"]["discretizer"] = "simple"
    with pytest.raises(RuntimeError, match="discretizer: null"):
        _native.Policy.from_config(json.dumps(document), True)


def _contextual_runner(config):
    from holosoma_inference.policies.native_runner import NativeContextualRunner

    inputs = _NoInput()
    return NativeContextualRunner(
        config, interface=_ScriptedInterface(_low_state()), velocity_input=inputs, command_provider=inputs
    )


def _continuous_export_config(tmp_path, metadata=None, *more_metadata):
    """A preset over the export stub; each extra metadata dict adds a model to switch to."""
    from holosoma_inference.config.config_types.contextual import ContextualConfig
    from holosoma_inference.config.config_types.observation import ObservationConfig

    generator = runpy.run_path(str(Path(__file__).parents[1] / "holosoma_cpp/tests/gen_velocity_models.py"))
    paths = []
    for i, meta in enumerate((metadata, *more_metadata)):
        paths.append(tmp_path / f"velocity{i or ''}.onnx")
        generator["export_stub"](paths[-1], meta or generator["EXPORT"]["metadata_props"])
    base = inference.get_config("g1-29dof-loco")
    return replace(
        base,
        observation=ObservationConfig({"actor_obs": []}, {}, {}, {}),
        task=replace(
            base.task, model_path=str(paths[0]) if len(paths) == 1 else [str(p) for p in paths], use_phase=False
        ),
        contextual=ContextualConfig(discretizer=None, require_climb_head=False),
        secondary=None,
    )


def _offline_depth_consumer():
    """The real topic consumer without its ROS subscription (rclpy is a deployment extra)."""
    from holosoma_inference import depth

    class Offline(depth.DepthConsumer):
        built = []

        def _attach(self, topic):
            self.topic, self.started = topic, False
            Offline.built.append(self)

        def start(self):
            self.started = True

    return Offline


def _export_metadata(**changes):
    generator = runpy.run_path(str(Path(__file__).parents[1] / "holosoma_cpp/tests/gen_velocity_models.py"))
    metadata = dict(generator["EXPORT"]["metadata_props"])
    for key, value in changes.items():
        if value is None:
            del metadata[key]
        else:
            metadata[key] = json.dumps(value)
    return metadata


def test_a_continuous_export_exposes_the_depth_contract_its_metadata_declares(tmp_path):
    runner = _contextual_runner(_continuous_export_config(tmp_path))
    metadata = _export_metadata()
    near, far = json.loads(metadata["depth_clip_m"])
    fill = json.loads(metadata["depth_observation_params"])["invalid_fill"]
    raw = tuple(json.loads(metadata["depth_raw_shape_hw"]))
    resize, name = json.loads(metadata["depth_resize"]), json.loads(metadata["depth_contract"])
    expected = {"near_m": near, "far_m": far, "invalid_fill": fill, "raw_shape_hw": raw, "resize": resize, "name": name}
    assert runner.depth_contract == expected
    assert runner.depth_contract == {
        "near_m": 0.3,
        "far_m": 2.0,
        "invalid_fill": "near",
        "raw_shape_hw": (63, 112),
        "resize": "bicubic_antialias",
        "name": "gma_zed_x_mini_v1",
    }


def test_the_depth_topic_preprocesses_as_the_export_declares_and_refuses_another_frame_size(tmp_path, monkeypatch):
    from holosoma_inference import depth
    from holosoma_inference.run_policy import _start_depth_source

    offline = _offline_depth_consumer()
    monkeypatch.setattr(depth, "DepthConsumer", offline)
    config = _continuous_export_config(tmp_path)
    runner = _contextual_runner(config)
    source = _start_depth_source(runner, config, None, "depth/depth_registered")
    assert source.started and source.topic == "depth/depth_registered"
    assert source.settings() == depth.settings_for(runner.depth_contract)
    frame = np.full((63, 112), 1.0, np.float32)
    frame[0, 0] = np.nan  # a hole takes the declared near fill
    assert source.push(frame, 1.0)
    stored, _ = runner._latest_depth()
    framing = {"raw_shape_hw": (63, 112), "resize": depth.BICUBIC_ANTIALIAS}
    np.testing.assert_array_equal(stored, depth.preprocess(frame, 0.3, 2.0, "near", **framing))
    # Control: the far fill would have given another frame, so the equality reads the fill.
    assert not np.array_equal(stored, depth.preprocess(frame, 0.3, 2.0, "far", **framing))
    # The ZED at its native resolution would reach the model with another field of view.
    assert not source.push(np.full((376, 672), 1.0, np.float32), 2.0)
    assert (source.frames, source.rejected) == (1, 1)


@pytest.mark.parametrize("missing", ["depth_raw_shape_hw", "depth_resize"])
def test_the_depth_topic_is_refused_for_an_export_that_does_not_say_how_to_frame_it(tmp_path, monkeypatch, missing):
    from holosoma_inference import depth
    from holosoma_inference.run_policy import _start_depth_source

    offline = _offline_depth_consumer()
    monkeypatch.setattr(depth, "DepthConsumer", offline)
    config = _continuous_export_config(tmp_path, _export_metadata(**{missing: None}))
    runner = _contextual_runner(config)
    with pytest.raises(ValueError, match=depth.UNFRAMED_CONTRACT):
        _start_depth_source(runner, config, None, "depth/depth_registered")
    assert offline.built == []


def test_a_policy_switch_brings_the_next_exports_depth_contract_to_the_topic(tmp_path, monkeypatch):
    from holosoma_inference import depth
    from holosoma_inference.inputs.api.commands import StateCommand
    from holosoma_inference.run_policy import _start_depth_source

    monkeypatch.setattr(depth, "DepthConsumer", _offline_depth_consumer())
    params = json.loads(_export_metadata()["depth_observation_params"])
    second = _export_metadata(depth_clip_m=[0.5, 3.0], depth_observation_params={**params, "invalid_fill": "far"})
    config = _continuous_export_config(tmp_path, None, second)
    runner = _contextual_runner(config)
    source = _start_depth_source(runner, config, None, "depth/depth_registered")
    frame = np.full((63, 112), 1.0, np.float32)
    frame[0, 0] = np.nan
    assert source.push(frame, 1.0)
    first, _ = runner._latest_depth()
    runner._dispatch_command(StateCommand.NEXT_POLICY)
    assert runner.active_policy_index == 1
    assert (runner.depth_contract["near_m"], runner.depth_contract["invalid_fill"]) == (0.5, "far")
    assert source.push(frame, 2.0)
    after, _ = runner._latest_depth()
    framing = {"raw_shape_hw": (63, 112), "resize": depth.BICUBIC_ANTIALIAS}
    np.testing.assert_array_equal(first, depth.preprocess(frame, 0.3, 2.0, "near", **framing))
    np.testing.assert_array_equal(after, depth.preprocess(frame, 0.5, 3.0, "far", **framing))
    assert not np.array_equal(first, after)


def test_a_continuous_export_that_declares_no_depth_contract_is_refused_at_load(tmp_path):
    generator = runpy.run_path(str(Path(__file__).parents[1] / "holosoma_cpp/tests/gen_velocity_models.py"))
    for key in ("depth_clip_m", "depth_observation_params"):
        metadata = dict(generator["EXPORT"]["metadata_props"])
        del metadata[key]
        with pytest.raises(RuntimeError, match=f"ONNX metadata {key} is missing"):
            _contextual_runner(_continuous_export_config(tmp_path, metadata))


def test_a_primitive_export_declares_no_depth_contract_and_keeps_the_far_fill(tmp_path, monkeypatch):
    from holosoma_inference import depth
    from holosoma_inference.config.config_types.contextual import ContextualConfig
    from holosoma_inference.config.config_types.observation import ObservationConfig
    from holosoma_inference.run_policy import _start_depth_source

    monkeypatch.setattr(depth, "DepthConsumer", _offline_depth_consumer())
    generator = Path(__file__).parents[1] / "holosoma_cpp/tests/gen_contextual_models.py"
    path = tmp_path / "contextual.onnx"
    runpy.run_path(str(generator))["write_model"](path)
    base = inference.get_config("g1-29dof-loco")
    robot = RobotConfig(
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
    config = replace(
        base,
        robot=robot,
        observation=ObservationConfig({"actor_obs": []}, {}, {}, {}),
        task=replace(base.task, model_path=str(path), use_phase=False),
        contextual=ContextualConfig(discretizer="simple", depth_height=2, depth_width=3, imu_to_obs_joint_chain=()),
        secondary=None,
    )
    from holosoma_inference.policies.native_runner import NativeContextualRunner

    inputs = _NoInput()
    runner = NativeContextualRunner(
        config, interface=_ScriptedInterface(np.zeros((1, 19))), velocity_input=inputs, command_provider=inputs
    )
    assert runner.depth_contract is None
    source = _start_depth_source(runner, config, None, "depth/depth_registered")
    assert source.started and source.settings() == depth.DepthSettings(depth.NEAR_M, depth.FAR_M, "far", None, None)


def test_packed_observation_uses_native_graph_scaling_and_defaults(native_config):
    config, width = native_config
    policy = inference.LocomotionPolicy(config)
    obs = np.arange(width, dtype=np.float32)[None, :]
    expected = np.minimum(obs[:, :29], 100) * np.float32(config.task.policy_action_scale) + np.asarray(
        config.robot.default_dof_angles
    )
    np.testing.assert_allclose(policy.step(obs), expected, rtol=1e-6, atol=1e-7)
    policy.reset()
    np.testing.assert_allclose(policy.step(obs), expected, rtol=1e-6, atol=1e-7)


def test_native_rejects_invalid_shapes_and_nonfinite_input(native_config):
    config, width = native_config
    policy = inference.get_policy_from_preset(config)
    for obs in (np.zeros((2, width)), np.zeros((1, width - 1)), np.full((1, width), np.nan)):
        with pytest.raises(ValueError, match="observation"):
            policy.step(obs)
    with pytest.raises(ValueError, match="orientation"):
        policy.step_state(np.zeros((1, 71)))  # invalid all-zero orientation
    assert np.isfinite(policy.step(np.zeros((1, width)))).all()


def test_state_api_preserves_hold_and_explicit_engagement(native_config):
    config, _ = native_config
    policy = inference.get_policy_from_preset(config, autostart=False)
    state = np.zeros((1, 71))
    state[0, 3] = 1
    state[0, 7:36] = np.linspace(-0.2, 0.2, 29)
    held = policy.step_state(state)
    np.testing.assert_allclose(held.q, state[0, 7:36])
    assert policy.last_observation.size == 0
    policy.command("START")
    active = policy.step_state(state)
    assert policy.last_observation.size > 0
    assert not np.allclose(active.q, held.q)
    policy.command("STOP")
    np.testing.assert_allclose(policy.step_state(state).q, held.q)


def test_state_api_preserves_explicit_corrected_gravity(native_config):
    config, _ = native_config
    policy = inference.get_policy_from_preset(config)
    state = np.zeros((1, 74))
    state[0, 3] = 1
    state[0, -3:] = [0.2, -0.1, -0.97]
    policy.step_state(state)
    terms = sorted(config.observation.obs_dict["actor_obs"])
    history = config.observation.history_length_dict.get("actor_obs", 1)
    start = sum(config.observation.obs_dims[t] * history for t in terms[: terms.index("projected_gravity")])
    latest = start + (history - 1) * 3
    np.testing.assert_allclose(policy.last_observation[latest : latest + 3], state[0, -3:], atol=1e-6)


def test_state_api_advances_locomotion_phase_once_per_tick(native_config):
    config, _ = native_config
    config = replace(config, task=replace(config.task, auto_walk_on_vel_cmd=True, use_phase=True))
    policy = inference.get_policy_from_preset(config)
    state = np.zeros((1, 71))
    state[0, 3] = 1
    policy.velocity(0.2, 0.0, 0.0)
    policy.step_state(state)
    first = policy.last_observation.copy()
    policy.step_state(state)
    second = policy.last_observation.copy()
    terms = sorted(config.observation.obs_dict["actor_obs"])
    start = sum(config.observation.obs_dims[t] for t in terms[: terms.index("sin_phase")])
    dt = 2 * np.pi / (config.task.rl_rate * config.task.gait_period)
    np.testing.assert_allclose(first[start : start + 2], [np.sin(dt), -np.sin(dt)], atol=1e-6)
    np.testing.assert_allclose(second[start : start + 2], [np.sin(2 * dt), -np.sin(2 * dt)], atol=1e-6)


STOCK, SWAPPED, STANDING = [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]  # sign of cos(phase) per foot


class _LeadFootPolicy:
    """Locomotion policy with the given gait_lead_foot, stepped with an upright zero state."""

    def __init__(self, native_config, lead, autostart=True):
        config, _ = native_config
        task = replace(config.task, auto_walk_on_vel_cmd=True, use_phase=True, gait_lead_foot=lead)
        config = replace(config, task=task)
        terms = sorted(config.observation.obs_dict["actor_obs"])
        self._cos_phase = sum(config.observation.obs_dims[t] for t in terms[: terms.index("cos_phase")])
        self._state = np.zeros((1, 71))
        self._state[0, 3] = 1
        self.policy = inference.get_policy_from_preset(config, autostart=autostart)

    def step(self, **kwargs):
        """Steps once and returns the sign of cos(phase) of both feet."""
        self.policy.step_state(self._state, **kwargs)
        return np.sign(self.policy.last_observation[self._cos_phase :][:2])

    def start_from_standing(self, vx, vy, wz):
        self.policy.velocity(0.0, 0.0, 0.0)
        self.step()
        np.testing.assert_array_equal(self.step(), STANDING)
        self.policy.velocity(vx, vy, wz)
        return self.step()


@pytest.mark.parametrize(
    ("lead", "vy", "expected"),
    [
        ("left", 0.2, STOCK),  # left already leads and the command is to the left
        ("left", -0.2, SWAPPED),
        ("right", -0.2, STOCK),
        ("right", 0.2, SWAPPED),
    ],
)
def test_lateral_start_lifts_the_foot_on_the_commanded_side_first(native_config, lead, vy, expected):
    np.testing.assert_array_equal(_LeadFootPolicy(native_config, lead).start_from_standing(0.0, vy, 0.0), expected)


@pytest.mark.parametrize(
    ("lead", "vx", "vy", "wz"),
    [
        ("", 0.0, 0.2, 0.0),  # option off: fixed restart
        ("left", 0.0, 0.0, 0.5),  # yaw-only start
        ("right", 0.3, 0.005, 0.0),  # lateral component below the 0.01 threshold
    ],
)
def test_non_lateral_or_disabled_start_keeps_the_fixed_restart(native_config, lead, vx, vy, wz):
    np.testing.assert_array_equal(_LeadFootPolicy(native_config, lead).start_from_standing(vx, vy, wz), STOCK)


@pytest.mark.parametrize("deferred", [False, True])
def test_lateral_command_held_at_start_gets_the_lead_foot_choice(native_config, deferred):
    # deferred: the Python runner can start the policy after this tick's phase update (headless start on the
    # first valid state), so the first inference must already see the chosen restart.
    lead = _LeadFootPolicy(native_config, "left", autostart=not deferred)
    lead.policy.velocity(0.0, -0.2, 0.0)
    if deferred:
        lead.step()
        lead.policy.command("START")
    np.testing.assert_array_equal(lead.step(advance_phase=not deferred), SWAPPED)


def test_lateral_command_right_after_a_start_without_a_command_gets_the_choice(native_config):
    lead = _LeadFootPolicy(native_config, "left", autostart=False)
    lead.policy.command("START")
    lead.step(advance_phase=False)
    lead.policy.velocity(0.0, -0.2, 0.0)
    np.testing.assert_array_equal(lead.step(), SWAPPED)


def test_start_with_a_forward_command_held_matches_the_option_off(native_config):
    on, off = _LeadFootPolicy(native_config, "right"), _LeadFootPolicy(native_config, "")
    for lead in (on, off):
        lead.policy.velocity(0.3, 0.0, 0.0)
        lead.step()
    np.testing.assert_array_equal(on.policy.last_observation, off.policy.last_observation)


@pytest.mark.parametrize(("option", "expected"), [("left", STANDING), ("", STOCK)])
def test_stop_clears_the_command_only_when_the_option_is_set(native_config, option, expected):
    lead = _LeadFootPolicy(native_config, option)
    lead.policy.velocity(0.0, 0.2, 0.0)
    np.testing.assert_array_equal(lead.step(), STOCK)
    lead.policy.command("STOP")
    lead.policy.command("START")
    np.testing.assert_array_equal(lead.step(), expected)


def test_preset_lookup_does_not_share_mutable_observation_maps():
    config = inference.get_config("g1-29dof-loco")
    config.observation.obs_dims["native_test_only"] = 9
    assert "native_test_only" not in inference.get_config("g1-29dof-loco").observation.obs_dims


def test_python_factory_uses_the_public_policy_interface(native_config):
    config, _ = native_config
    policy = inference.get_policy_from_preset(config)
    assert isinstance(policy._engine, inference.Policy)
    state = inference.RobotState()
    state.dof_pos = [0.0] * 29
    state.dof_vel = [0.0] * 29
    command = policy._engine.step(state)
    assert isinstance(command, inference.JointCommand)
    assert len(command.q) == policy._engine.num_dofs() == len(policy._engine.dof_names) == 29
    with pytest.raises(RuntimeError, match="own reference"):
        policy._engine.set_reference(inference.ReferenceWindow())


def test_public_policy_borrows_one_reference_and_returns_command_snapshots(tmp_path):
    generator = Path(__file__).parents[1] / "holosoma_cpp/tests/gen_live_stub_models.py"
    write_model = runpy.run_path(str(generator))["_write_model"]
    checkpoint = tmp_path / "live.onnx"
    write_model(checkpoint, history=9, lookahead_layout="flat_0p2s")
    # Zero padding makes the command change while history fills, which the snapshot check needs.
    policy = inference.Policy.from_live_model(str(checkpoint), history_initialization="zero_pad")
    assert policy.lookahead_offsets == [0, 2, 4, 6, 8]
    state = inference.RobotState()
    state.dof_pos = state.dof_vel = [0.0] * 29
    with pytest.raises(RuntimeError, match="set_reference"):
        policy.step(state)

    def window():
        reference = inference.ReferenceWindow()
        reference.q = reference.dq = [0.0] * (5 * 29)
        reference.quat = [[1, 0, 0, 0]] * 5
        return reference

    first = window()
    retained = weakref.ref(first)
    policy.set_reference(first)
    del first
    gc.collect()
    assert retained() is not None
    command = policy.step(state)
    saved = list(command.q)
    for _ in range(9):
        policy.step(state)
    assert command.q == saved
    assert policy.step(state).q != saved
    assert len(policy.last_observation) == 2267
    policy.set_reference(window())
    gc.collect()
    assert retained() is None
    assert len(policy.step(state).q) == 29
    policy.set_reference(None)
    with pytest.raises(RuntimeError, match="set_reference"):
        policy.step(state)


def test_library_accepts_robot_config_with_host_transport_fields(native_config):
    from dataclasses import asdict

    @dataclass(frozen=True)
    class TransportRobot(RobotConfig):
        command_topic: str = "/example/commands"

    config, width = native_config
    robot = TransportRobot(**asdict(config.robot))
    config = replace(config, robot=robot)
    policy = inference.get_policy_from_preset(config)
    assert policy.config.robot.command_topic == "/example/commands"
    assert np.isfinite(policy.step(np.zeros((1, width)))).all()


def test_embedded_motion_resumes_progress_after_a_library_reset():
    config = inference.get_config("g1-29dof-wbt")
    path = files("holosoma_inference").joinpath("models/wbt/fastsac_g1_29dof_dancing.onnx")
    config = replace(config, task=replace(config.task, model_path=str(path), use_sim_time=False), secondary=None)
    policy = inference.get_policy_from_preset(config)
    state = np.zeros((1, 71))
    state[0, 3] = 1
    state[0, 7:36] = config.robot.default_dof_angles
    policy.step_state(state)
    policy.step_state(state)
    assert policy.motion_timestep == 2
    policy.reset()
    policy.step_state(state)
    policy.step_state(state)
    assert policy.motion_timestep == 2


def test_library_autostart_captures_the_first_robot_heading():
    config = inference.get_config("g1-29dof-wbt")
    path = files("holosoma_inference").joinpath("models/wbt/fastsac_g1_29dof_dancing.onnx")
    config = replace(config, task=replace(config.task, model_path=str(path), use_sim_time=False), secondary=None)
    observations = []
    for yaw in (0.0, 1.0):
        policy = inference.get_policy_from_preset(config)
        state = np.zeros((1, 71))
        state[0, 3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        state[0, 7:36] = config.robot.default_dof_angles
        policy.step_state(state)
        observations.append(policy.last_observation)
    np.testing.assert_allclose(observations[0], observations[1], atol=2e-5)


def test_python_runner_passes_joint_ordered_gains_to_the_sdk(native_config):
    from holosoma_inference.policies.native_runner import NativeLocomotionRunner

    config, _ = native_config
    permutation = tuple(reversed(range(29)))
    config = replace(
        config,
        robot=replace(
            config.robot,
            joint2motor=permutation,
            motor2joint=permutation,
            motor_kp=tuple(range(10, 39)),
            motor_kd=tuple(range(1, 30)),
        ),
    )

    class Interface:
        kp_level = kd_level = 1.0

        def get_low_state(self):
            state = np.zeros((1, 71))
            state[0, 3] = 1
            return state

        def send_low_command(self, *args, **kwargs):
            self.sent = kwargs

    class Input:
        def poll_velocity(self):
            return None

        def poll_commands(self):
            return []

    interface, inputs = Interface(), Input()
    runner = NativeLocomotionRunner(config, interface=interface, velocity_input=inputs, command_provider=inputs)
    runner._handle_start_policy()
    runner.policy_action()
    np.testing.assert_allclose(interface.sent["kp_override"], np.asarray(config.robot.motor_kp)[list(permutation)])


def test_injected_runner_can_warm_up_without_publishing_or_engaging(native_config):
    from holosoma_inference.policies.native_runner import NativeLocomotionRunner

    config, width = native_config

    class Interface:
        def get_low_state(self):
            state = np.zeros((1, 71))
            state[0, 3] = 1
            return state

        def send_low_command(self, *_args, **_kwargs):
            pytest.fail("warm-up published a command")

    class Input:
        def poll_velocity(self):
            return None

        def poll_commands(self):
            return []

    interface, provider = Interface(), Input()
    runner = NativeLocomotionRunner(config, interface=interface, velocity_input=provider, command_provider=provider)
    result = runner.rl_inference(interface.get_low_state())
    assert result.shape == (1, 29) and np.isfinite(result).all()
    assert runner.native.last_observation.size == width
    assert not runner.use_policy_action


@pytest.mark.parametrize(
    ("override", "message"),
    [({"q": [np.nan] * 29}, "finite"), ({"q": [0.0]}, "finite"), ({"kp": [-1.0] * 29}, "nonnegative")],
)
def test_invalid_robot_output_transform_never_reaches_transport(native_config, override, message):
    from holosoma_inference.policies.native_runner import NativeLocomotionRunner

    class Runner(NativeLocomotionRunner):
        def transform_command(self, _command, _state):
            return override

    class Interface:
        def get_low_state(self):
            state = np.zeros((1, 71))
            state[0, 3] = 1
            return state

        def send_low_command(self, *_args, **_kwargs):
            pytest.fail("invalid transformed command reached the SDK")

    class Inputs:
        def poll_velocity(self):
            return None

        def poll_commands(self):
            return []

    config, _ = native_config
    inputs = Inputs()
    runner = Runner(config, interface=Interface(), velocity_input=inputs, command_provider=inputs)
    with pytest.raises(ValueError, match=message):
        runner.policy_action()


class _ScriptedInterface:
    """Return scripted low states (the last one repeats) and record published commands."""

    kp_level = kd_level = 1.0

    def __init__(self, *states):
        self.states = list(states)
        self.sent = []

    def get_low_state(self):
        return self.states.pop(0) if len(self.states) > 1 else self.states[0]

    def send_low_command(self, *args, **kwargs):
        self.sent.append(kwargs)


class _NoInput:
    def poll_velocity(self):
        return None

    def poll_commands(self):
        return []


def _low_state(quat=(1.0, 0.0, 0.0, 0.0), **values):
    state = np.zeros((1, 71))
    state[0, 3:7] = quat
    for index, value in values.items():
        state[0, int(index.removeprefix("i"))] = value
    return state


def _runner(config, interface, **task):
    from holosoma_inference.policies.native_runner import NativeLocomotionRunner

    config = replace(config, task=replace(config.task, **task))
    inputs = _NoInput()
    return NativeLocomotionRunner(config, interface=interface, velocity_input=inputs, command_provider=inputs)


@pytest.mark.parametrize(
    "waiting_state",
    [_low_state(quat=(0.0, 0.0, 0.0, 0.0)), _low_state(i7=np.nan), _low_state(quat=(np.inf, 0.0, 0.0, 0.0))],
    ids=["no-message-yet", "nonfinite-joint", "nonfinite-orientation"],
)
def test_runner_waits_for_first_valid_state_without_inferring_or_publishing(native_config, waiting_state):
    config, _ = native_config
    interface = _ScriptedInterface(waiting_state, waiting_state, _low_state())
    runner = _runner(config, interface)
    runner.use_policy_action = True
    assert runner.policy_action() is False
    assert runner.policy_action() is False
    assert interface.sent == []
    assert runner.native.last_observation.size == 0
    assert not runner.use_policy_action
    assert runner.policy_action() is True
    assert len(interface.sent) == 1
    assert runner.use_policy_action


def test_runner_fails_when_no_valid_state_arrives_within_the_startup_timeout(native_config):
    config, _ = native_config
    interface = _ScriptedInterface(_low_state(quat=(0.0, 0.0, 0.0, 0.0)))
    runner = _runner(config, interface, startup_state_timeout=0.05)
    assert runner.policy_action() is False
    time.sleep(0.1)
    with pytest.raises(TimeoutError, match="startup-state-timeout"):
        runner.policy_action()
    assert interface.sent == []


@pytest.mark.parametrize(
    ("invalid_state", "message"),
    [(_low_state(quat=(0.0, 0.0, 0.0, 0.0)), "orientation must be nonzero"), (_low_state(i7=np.nan), "finite")],
    ids=["zero-orientation", "nonfinite-joint"],
)
def test_runner_rejects_an_invalid_state_once_running(native_config, invalid_state, message):
    config, _ = native_config
    interface = _ScriptedInterface(_low_state(), invalid_state)
    runner = _runner(config, interface)
    assert runner.policy_action() is True
    with pytest.raises(ValueError, match=message):
        runner.policy_action()
    assert len(interface.sent) == 1


def test_headless_auto_start_waits_for_the_first_valid_state(native_config):
    config, _ = native_config
    interface = _ScriptedInterface(_low_state(quat=(0.0, 0.0, 0.0, 0.0)), _low_state())
    runner = _runner(config, interface)
    runner.use_policy_action = True
    assert not runner.native._engine.active
    assert runner.policy_action() is False
    assert not runner.native._engine.active
    assert runner.policy_action() is True
    assert runner.native._engine.active


def test_stop_while_waiting_cancels_a_pending_auto_start(native_config):
    config, _ = native_config
    interface = _ScriptedInterface(_low_state(quat=(0.0, 0.0, 0.0, 0.0)), _low_state())
    runner = _runner(config, interface)
    runner.use_policy_action = True
    runner._handle_stop_policy()
    assert runner.policy_action() is False
    assert runner.policy_action() is True
    assert not runner.native._engine.active


def test_runner_does_not_advance_phase_while_waiting(native_config):
    config, _ = native_config
    interface = _ScriptedInterface(_low_state(quat=(0.0, 0.0, 0.0, 0.0)), _low_state())
    runner = _runner(config, interface)

    class PhaseSpy:
        def __init__(self, engine):
            self.engine, self.updates = engine, 0

        def update_phase(self):
            self.updates += 1
            self.engine.update_phase()

        def __getattr__(self, name):
            return getattr(self.engine, name)

    spy = runner.native._engine = PhaseSpy(runner.native._engine)
    runner.update_phase_time()
    assert runner.policy_action() is False
    runner.update_phase_time()
    assert spy.updates == 0
    assert runner.policy_action() is True
    runner.update_phase_time()
    assert spy.updates == 1


def test_initially_valid_state_takes_the_fast_path(native_config):
    config, _ = native_config
    interface = _ScriptedInterface(_low_state())
    runner = _runner(config, interface)
    assert runner.policy_action() is True
    assert runner._state_wait_started is None


def test_runner_ignores_start_until_a_valid_state_arrives(native_config):
    config, _ = native_config
    interface = _ScriptedInterface(_low_state(quat=(0.0, 0.0, 0.0, 0.0)))
    runner = _runner(config, interface)
    runner._handle_start_policy()
    assert not runner.use_policy_action


@pytest.mark.parametrize("timeout", [0.0, -1.0, float("inf"), float("nan")])
def test_startup_state_timeout_must_be_a_positive_finite_duration(native_config, timeout):
    config, _ = native_config
    with pytest.raises(ValueError, match="startup-state-timeout"):
        replace(config.task, startup_state_timeout=timeout)


def _write_live_model(tmp_path, name="live.onnx", **kwargs):
    generator = Path(__file__).parents[1] / "holosoma_cpp/tests/gen_live_stub_models.py"
    write_model = runpy.run_path(str(generator))["_write_model"]
    checkpoint = tmp_path / name
    write_model(checkpoint, **kwargs)
    return str(checkpoint)


def _split_window(marker):
    reference = inference.ReferenceWindow()
    reference.q = [marker] * (10 * 29)
    reference.dq = [0.0] * (10 * 29)
    reference.quat = [[1, 0, 0, 0]] * 10
    return reference


def _oldest_and_newest_history_slot(policy, marker):
    state = inference.RobotState()
    state.dof_pos = state.dof_vel = [0.0] * 29
    window = _split_window(marker)
    policy.set_reference(window)
    policy.step(state)
    observation = np.asarray(policy.last_observation)
    return observation[0], observation[2 * 58]


@pytest.mark.parametrize(("mode", "padded"), [("repeat_first_valid_obs", 1.0), ("zero_pad", 0.0)])
def test_live_model_history_initialization_reaches_the_native_core(tmp_path, mode, padded):
    checkpoint = _write_live_model(tmp_path, history=3, lookahead_layout="split")
    policy = inference.Policy.from_live_model(checkpoint, history_initialization=mode)
    oldest, newest = _oldest_and_newest_history_slot(policy, 0.5)
    assert newest == pytest.approx(0.5)
    assert oldest == pytest.approx(padded * 0.5)


def test_live_model_defaults_to_repeat_first_valid_obs_and_rejects_other_spellings(tmp_path):
    checkpoint = _write_live_model(tmp_path, history=3, lookahead_layout="split", history_initialization="zero")
    oldest, newest = _oldest_and_newest_history_slot(inference.Policy.from_live_model(checkpoint), 0.5)
    assert oldest == newest == pytest.approx(0.5)
    with pytest.raises(Exception, match="wbt_history_initialization"):
        inference.Policy.from_live_model(checkpoint, history_initialization="zero")


def test_python_config_forwards_history_initialization_to_the_metadata_policy(tmp_path):
    from holosoma_inference.native import GeneralWBTPolicy

    checkpoint = _write_live_model(tmp_path, history=3, lookahead_layout="split")
    config = inference.get_config("g1-29dof-loco")
    observation = replace(config.observation, obs_dict={"actor_obs": [], "actor_targets": []})
    results = {}
    for mode in ("repeat_first_valid_obs", "zero_pad"):
        task = replace(config.task, model_path=checkpoint, use_phase=False, wbt_history_initialization=mode)
        policy = GeneralWBTPolicy(replace(config, observation=observation, task=task, secondary=None))
        window = _split_window(0.5)
        policy.set_reference(window)
        state = np.zeros((1, 71))
        state[0, 3] = 1
        policy.step_state(state)
        results[mode] = (policy.last_observation[0], policy.last_observation[2 * 58])
    assert results["repeat_first_valid_obs"] == pytest.approx((0.5, 0.5))
    assert results["zero_pad"] == pytest.approx((0.0, 0.5))


def test_task_config_rejects_an_unknown_history_initialization(native_config):
    config, _ = native_config
    with pytest.raises(ValueError, match="wbt_history_initialization"):
        replace(config.task, wbt_history_initialization="zero")


@pytest.mark.parametrize(
    ("control", "raw", "clip"),
    [(None, 50.0, 20.0), ({"action_clip_value": 10.0}, 50.0, 10.0), ({"clip_actions": False}, 150.0, 20.0)],
    ids=["missing-uses-ceiling", "tighter-declared", "training-clip-disabled"],
)
def test_live_wbt_policy_reports_and_applies_the_effective_action_clip(tmp_path, control, raw, clip):
    checkpoint = _write_live_model(tmp_path, control=control, constant_action=raw, action_scale=0.25)
    policy = inference.LiveWbtPolicy(checkpoint, history_initialization="zero_pad")
    assert policy.history_initialization == "zero_pad"
    assert policy.action_clip == pytest.approx(clip)
    observation = inference.LiveRobotObservation()
    reference = inference.ReferenceSequence()
    reference.lookahead = [inference.ReferenceFrame() for _ in range(10)]
    # The stub checkpoint's default pose is 0.01 rad per joint index.
    targets = np.asarray(policy.step(observation, reference)).reshape(-1) - 0.01 * np.arange(29)
    expected = np.where(np.arange(29) % 2, -clip, clip) * 0.25
    np.testing.assert_allclose(targets, expected, rtol=1e-6)
    np.testing.assert_allclose(policy.last_raw_action, np.where(np.arange(29) % 2, -raw, raw))
    np.testing.assert_allclose(policy.last_clipped_action, np.where(np.arange(29) % 2, -clip, clip))


def test_live_wbt_policy_rejects_an_unknown_history_initialization(tmp_path):
    with pytest.raises(ValueError, match="repeat_first_valid_obs or zero_pad"):
        inference.LiveWbtPolicy(_write_live_model(tmp_path), history_initialization="zero")


class _RecordingVelocity(_NoInput):
    def __init__(self):
        self.zeroed = 0
        self.stopped = 0

    def zero(self):
        self.zeroed += 1

    def start(self):
        pass

    def stop(self):
        self.stopped += 1


def test_dual_mode_secondary_engages_when_switched_to_before_it_has_stepped(native_config):
    from holosoma_inference.policies.dual_mode import DualModePolicy
    from holosoma_inference.policies.native_runner import NativeLocomotionRunner

    config, _ = native_config
    interface, inputs = _ScriptedInterface(_low_state()), _NoInput()

    class Runner(NativeLocomotionRunner):
        def __init__(self, config, shared_hardware=None):
            if shared_hardware is not None:
                super().__init__(config, shared_hardware=shared_hardware)
            else:
                super().__init__(config, interface=interface, velocity_input=inputs, command_provider=inputs)

    dual = DualModePolicy(config, config, policy_selector=lambda _config: Runner)
    dual.primary._handle_start_policy()
    assert dual.primary.policy_action() is True and dual.primary.use_policy_action
    dual._handle_mode_switch()
    assert dual.active is dual.secondary
    assert not dual.primary.use_policy_action
    assert dual.secondary.use_policy_action


@pytest.mark.parametrize("shortcut", ["use_joystick", "use_usb_joystick", "use_keyboard"])
def test_input_shortcut_survives_the_native_model_path_rewrite(native_config, shortcut):
    from holosoma_inference.native import NativePolicy

    config, _ = native_config
    config = replace(config, task=replace(config.task, **{shortcut: True}))
    NativePolicy(config, autostart=False)
    resolved = config.task.velocity_input
    assert replace(config.task, model_path="other.onnx").velocity_input == resolved
    with pytest.raises(ValueError, match="Cannot combine"):
        replace(config.task, velocity_input="ros2")


@pytest.mark.parametrize(
    ("command", "zeroes"),
    [("ZERO_VELOCITY", [1]), ("STAND_TOGGLE", [0, 1]), ("WALK", [0])],
    ids=["zero-velocity", "stand-toggle-walk-then-stance", "walk"],
)
def test_runner_zeroes_the_operator_velocity_input_when_the_engine_does(native_config, command, zeroes):
    from holosoma_inference.inputs.api.commands import StateCommand
    from holosoma_inference.policies.native_runner import NativeLocomotionRunner

    config, _ = native_config
    velocity = _RecordingVelocity()
    runner = NativeLocomotionRunner(
        config, interface=_ScriptedInterface(_low_state()), velocity_input=velocity, command_provider=_NoInput()
    )
    for expected in zeroes:
        runner._dispatch_command(StateCommand[command])
        assert velocity.zeroed == expected


def test_runner_rejects_subclasses_overriding_retired_python_policy_hooks():
    from holosoma_inference.policies import BasePolicy, LocomotionPolicy, WholeBodyTrackingPolicy

    for alias in (BasePolicy, LocomotionPolicy, WholeBodyTrackingPolicy):
        with pytest.raises(TypeError, match="get_current_obs_buffer_dict, rl_inference|rl_inference"):

            class _Teleop(alias):
                def rl_inference(self, robot_state_data):
                    return robot_state_data

        with pytest.raises(TypeError, match="get_current_obs_buffer_dict"):

            class _Obs(alias):
                def get_current_obs_buffer_dict(self, robot_state_data):
                    return {}

        class _Supported(alias):
            def transform_command(self, command, robot_state_data):
                return None


def test_close_stops_only_the_providers_the_runner_created(native_config, monkeypatch):
    from holosoma_inference.policies import transport
    from holosoma_inference.policies.native_runner import NativeLocomotionRunner

    config, _ = native_config
    injected, created = _RecordingVelocity(), _RecordingVelocity()
    monkeypatch.setattr(
        transport, "create_input", lambda _policy, source, _role: injected if source == "injected" else created
    )
    for state_input, created_stops in (("injected", 0), ("ros2", 1)):
        task = replace(config.task, velocity_input="injected", state_input=state_input)
        runner = object.__new__(NativeLocomotionRunner)
        runner._injected_velocity_input = runner._injected_command_provider = injected
        runner.__init__(replace(config, task=task), interface=_ScriptedInterface(_low_state()))
        runner.close()
        assert injected.stopped == 0
        assert created.stopped == created_stops


class _ScriptedCommands(_NoInput):
    """Operator commands by loop tick; a callable at a tick runs there instead (a signal, a broken state)."""

    def __init__(self, script):
        self.script = script
        self.tick = 0

    def poll_commands(self):
        action = self.script.get(self.tick)
        self.tick += 1
        if callable(action):
            action()
            return []
        return [action] if action is not None else []


def _exit_runner(tmp_path, kind, config, interface, inputs):
    from holosoma_inference.policies import native_runner
    from holosoma_inference.policies.dual_mode import DualModePolicy
    from holosoma_inference.policies.tracker import NativeTrackerRunner

    if kind == "wbt":
        path = files("holosoma_inference").joinpath("models/wbt/fastsac_g1_29dof_dancing.onnx")
        config = inference.get_config("g1-29dof-wbt")
        task = replace(config.task, model_path=str(path), use_sim_time=False, skip_stiff_prompt=True)
        config = replace(config, task=task, secondary=None)
    if kind == "tracker":
        from holosoma_inference.tracking.tests.helpers import make_clip, release_contract, write_tracker_onnx

        contract = release_contract("local")
        write_tracker_onnx(tmp_path / "tracker.onnx", contract.to_metadata(), contract.observation_dim)
        np.savez(tmp_path / "clip.npz", **make_clip(16, walking=False))
        config = inference.get_config("g1-29dof-holosoma-local")
        task = replace(
            config.task,
            model_path=str(tmp_path / "tracker.onnx"),
            ref_motion_path=str(tmp_path / "clip.npz"),
            skip_stiff_prompt=True,
        )
        config = replace(config, task=task, secondary=None)
    cls = {
        "locomotion": native_runner.NativeLocomotionRunner,
        "wbt": native_runner.NativeWbtRunner,
        "contextual": native_runner.NativeContextualRunner,
        "tracker": NativeTrackerRunner,
        "dual-mode": native_runner.NativeLocomotionRunner,
        "dual-mode-switched": native_runner.NativeLocomotionRunner,
    }[kind]

    class Runner(cls):
        def __init__(self, config, shared_hardware=None):
            if shared_hardware is not None:
                super().__init__(config, shared_hardware=shared_hardware)
            else:
                super().__init__(config, interface=interface, velocity_input=inputs, command_provider=inputs)

    if kind == "dual-mode":
        return DualModePolicy(config, config, policy_selector=lambda _config: Runner)
    if kind == "dual-mode-switched":
        # The secondary's own gain must not damp: the C++ runner holds one damping at the process-wide gain.
        secondary = replace(config, task=replace(config.task, damping_kd=2.0))
        return DualModePolicy(config, secondary, policy_selector=lambda _config: Runner)
    return Runner(config)


class _RecordingInterface(_ScriptedInterface):
    def send_low_command(self, cmd_q, *args, **kwargs):
        super().send_low_command(cmd_q=np.array(cmd_q, copy=True), **kwargs)


@pytest.mark.parametrize("kind", ["locomotion", "wbt", "contextual", "tracker", "dual-mode", "dual-mode-switched"])
@pytest.mark.parametrize(
    ("end", "outcome"),
    [
        ("kill command", "exit 0"),
        ("exception", "ValueError"),
        ("SIGINT", "returned"),
        ("SIGTERM", f"exit {128 + signal.SIGTERM}"),
    ],
)
def test_every_runner_holds_damping_on_every_exit_path(tmp_path, native_config, kind, end, outcome):
    """Like the C++ runner, every Python runner damps (kp = 0, kd = task.damping_kd) once, for 0.5 s, on exit."""
    from holosoma_inference.inputs.api.commands import StateCommand

    before = signal.getsignal(signal.SIGTERM)
    if end == "SIGTERM" and before != signal.SIG_DFL:
        pytest.skip("the test process already handles SIGTERM")
    config = _continuous_export_config(tmp_path) if kind == "contextual" else native_config[0]
    interface = _RecordingInterface(_low_state())
    ends = {
        "kill command": StateCommand.KILL,
        "exception": lambda: interface.states.__setitem__(0, _low_state(i7=np.nan)),
        "SIGINT": lambda: os.kill(os.getpid(), signal.SIGINT),
        "SIGTERM": lambda: os.kill(os.getpid(), signal.SIGTERM),
    }
    script = {1: StateCommand.START, 5: ends[end]}
    if kind == "dual-mode-switched":
        script[3] = StateCommand.SWITCH_MODE
    inputs = _ScriptedCommands(script)
    runner = _exit_runner(tmp_path, kind, config, interface, inputs)
    # Ctrl-C reaches the runner as KeyboardInterrupt, from Python's default SIGINT handler; a process started with
    # SIGINT ignored (a CI job, a background shell) has none, and the signal would be dropped.
    sigint = signal.signal(signal.SIGINT, signal.default_int_handler) if end == "SIGINT" else None
    try:
        runner.run()
        result = "returned"
    except SystemExit as exc:
        result = f"exit {exc.code}"
    except Exception as exc:
        result = type(exc).__name__
    finally:
        if sigint is not None:
            signal.signal(signal.SIGINT, sigint)
    assert result == outcome
    if kind == "dual-mode-switched":
        assert runner.active is runner.secondary and runner.secondary._commands_sent, "the secondary commanded"
    damped = [i for i, sent in enumerate(interface.sent) if not sent["kp_override"].any()]
    hold = len(interface.sent) - 25
    assert hold > 0 and damped == list(range(hold, len(interface.sent))), (
        "the last 25 commands (0.5 s at 50 Hz), and only they, damp"
    )
    for sent in interface.sent[hold:]:
        np.testing.assert_array_equal(sent["kd_override"], np.full(29, 5.0))
        assert np.isfinite(sent["cmd_q"]).all()
    assert signal.getsignal(signal.SIGTERM) == before, "the runner restores the SIGTERM handler"


def test_damping_kd_crosses_the_native_config_boundary_as_the_runtime_setting(native_config):
    from holosoma_inference.native import _native_config

    config, _ = native_config
    document = json.loads(_native_config(replace(config, task=replace(config.task, damping_kd=3.0))))
    assert document["runtime"]["damping_kd"] == 3.0
    assert "damping_kd" not in document["task"]
    with pytest.raises(ValueError, match="damping-kd"):
        replace(config.task, damping_kd=-1.0)


def test_stiff_hold_prompt_survives_a_closed_stdin(native_config, monkeypatch):
    from holosoma_inference.policies.native_runner import NativeLocomotionRunner

    class Runner(NativeLocomotionRunner):
        is_wbt = True

    prompts = []

    def closed_stdin(prompt):
        prompts.append(prompt)
        raise EOFError

    monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr("builtins.input", closed_stdin)
    config, _ = native_config
    inputs = _NoInput()
    Runner(config, interface=_ScriptedInterface(_low_state()), velocity_input=inputs, command_provider=inputs)
    assert len(prompts) == 1


@pytest.mark.parametrize(("platform", "expected"), [("darwin", "KeyboardInput"), ("linux", "UsbJoystickInput")])
def test_joystick_input_falls_back_to_keyboard_on_macos(native_config, monkeypatch, platform, expected):
    from holosoma_inference.inputs.impl import usb_joystick
    from holosoma_inference.policies import transport
    from holosoma_inference.policies.native_runner import NativeLocomotionRunner

    class _FakeUsbJoystick(_RecordingVelocity):
        def __init__(self, device_index=0):
            super().__init__()

        def start(self):
            pass

    _FakeUsbJoystick.__name__ = "UsbJoystickInput"
    monkeypatch.setattr(usb_joystick, "UsbJoystickInput", _FakeUsbJoystick)
    monkeypatch.setattr(transport.sys, "platform", platform)
    config, _ = native_config
    task = replace(config.task, velocity_input="joystick", state_input="joystick")
    runner = NativeLocomotionRunner(replace(config, task=task), interface=_ScriptedInterface(_low_state()))
    try:
        assert type(runner._velocity_input).__name__ == expected
        assert runner.use_joystick == (platform != "darwin")
    finally:
        runner.close()


def test_booster_command_sender_uses_joint_gains_when_the_config_has_none():
    from types import SimpleNamespace

    from holosoma_inference.config.config_values.robot import t1_29dof
    from holosoma_inference.sdk.booster.command_sender.base.basic_command_sender import BasicCommandSender

    class Sender(BasicCommandSender):
        def _init_sdk_components(self):
            pass

        def send_command(self, *args, **kwargs):
            pass

    config = replace(t1_29dof, motor_kp=None, motor_kd=None)
    sender = Sender(config)
    motors = [SimpleNamespace() for _ in range(config.num_motors)]
    n = config.num_joints
    kp, kd = np.arange(n) + 10.0, np.arange(n) + 1.0
    sender._fill_motor_commands(motors, np.zeros(n), np.zeros(n), np.zeros(n), kp_override=kp, kd_override=kd)
    for motor_id, joint_id in enumerate(config.motor2joint):
        if joint_id != -1:
            assert (motors[motor_id].kp, motors[motor_id].kd) == (kp[joint_id], kd[joint_id])
    with pytest.raises(ValueError, match="No KP gain"):
        sender._fill_motor_commands(motors, np.zeros(n), np.zeros(n), np.zeros(n))


def _live_wbt_command(tmp_path, gravity=None, **debug):
    from holosoma_inference.native import GeneralWBTPolicy

    checkpoint = _write_live_model(tmp_path, lookahead_layout="split", constant_action=1.0)
    config = inference.get_config("g1-29dof-loco")
    observation = replace(config.observation, obs_dict={"actor_obs": [], "actor_targets": []})
    task = replace(config.task, model_path=checkpoint, use_phase=False, debug=replace(config.task.debug, **debug))
    policy = GeneralWBTPolicy(replace(config, observation=observation, task=task, secondary=None))
    policy.set_reference(_split_window(0.0))
    state = np.zeros(71)
    state[3:7] = (np.cos(0.2), np.sin(0.2), 0.0, 0.0)  # rolled, so derived gravity is not straight down
    state[39:42] = (0.1, 0.2, 0.3)  # base_ang_vel
    if gravity is not None:
        state = np.concatenate([state, gravity])
    command = policy.step_state(state)
    # Stub frame layout: motion_command (58), motion_ref_ori_b (6), projected_gravity (3), base_ang_vel (3).
    obs = policy.last_observation
    return np.asarray(command.q), obs[64:67], obs[67:70]


def test_live_wbt_honours_debug_overrides_and_corrected_gravity(tmp_path):
    defaults = 0.01 * np.arange(29)  # the stub checkpoint's default pose
    q, gravity, ang_vel = _live_wbt_command(tmp_path)
    assert not np.allclose(q, defaults)
    assert not np.allclose(gravity, (0.0, 0.0, -1.0))
    np.testing.assert_allclose(ang_vel, (0.1, 0.2, 0.3), rtol=1e-6)

    q, _, _ = _live_wbt_command(tmp_path, force_zero_action=True)
    np.testing.assert_allclose(q, defaults, atol=1e-6)
    _, _, ang_vel = _live_wbt_command(tmp_path, force_zero_angular_velocity=True)
    np.testing.assert_allclose(ang_vel, 0.0)
    _, gravity, _ = _live_wbt_command(tmp_path, force_upright_imu=True)
    np.testing.assert_allclose(gravity, (0.0, 0.0, -1.0))
    _, gravity, _ = _live_wbt_command(tmp_path, gravity=(0.1, -0.2, -0.97))
    np.testing.assert_allclose(gravity, (0.1, -0.2, -0.97), rtol=1e-6)
