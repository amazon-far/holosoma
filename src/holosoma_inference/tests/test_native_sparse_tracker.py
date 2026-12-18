"""Sparse Global inputs match the training residuals at the public native API boundary."""

import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import holosoma_inference as inference
from holosoma_inference.tracking.tests.helpers import release_contract, write_tracker_onnx


def _policy(tmp_path, kind="global", legacy=False):
    contract = release_contract(kind)
    metadata = contract.to_metadata()
    if legacy:
        layout = json.loads(metadata["holosoma_tracker_observation_layout"])
        for group in layout:
            for term in group["terms"]:
                if term["kind"] in ("keypoint_poses", "keypoint_masks"):
                    term["name"] = "obs1_sparse_poses" if term["kind"] == "keypoint_poses" else "obs2_sparse_masks"
                    term["kind"] = "zeros"
                    del term["frames"]
                elif term["kind"] == "encoder_select":
                    term.update(name="obs3_encoder_select", kind="constant", value=[1.0, 0.0])
        metadata["holosoma_tracker_observation_layout"] = json.dumps(layout)
        metadata["observation_names"] = json.dumps([t["name"] for g in layout for t in g["terms"]])
    path = tmp_path / f"{kind}-{legacy}.onnx"
    write_tracker_onnx(path, metadata, contract.observation_dim)
    policy = inference.Policy.from_live_model(
        str(path), history_initialization="repeat_first_valid_obs" if kind == "local" else "zero_pad"
    )
    policy.set_control_interval(0.02)
    return policy


def _inputs():
    rng = np.random.default_rng(42)
    state = inference.RobotState()
    state.dof_pos = rng.uniform(-0.2, 0.2, 29)
    state.dof_vel = rng.uniform(-0.3, 0.3, 29)
    state.base_quat_wxyz = Rotation.from_euler("z", 0.7).as_quat(scalar_first=True)
    state.base_pos = [2, -3, 0.8]
    state.keypoint_pos_w = rng.uniform(-1, 1, (6, 3))
    state.keypoint_quat_wxyz = Rotation.random(6, random_state=rng).as_quat(scalar_first=True)
    window = inference.ReferenceWindow()
    window.q = np.tile(state.dof_pos, 5)
    window.dq = np.zeros(145)
    window.quat = [[1, 0, 0, 0]] * 5
    window.pos = [[0, 0, 0.78]] * 5
    window.tracking_mode = "three_point"
    # Distinct offsets and rotations catch temporal ordering, joint-local vs root-local
    # coordinates, WXYZ order and the row-major first-two-column rotation convention.
    window.keypoint_pos_w = rng.uniform(-1, 1, (30, 3))
    window.keypoint_quat_wxyz = Rotation.random(30, random_state=rng).as_quat(scalar_first=True)
    return state, window


def _expected_sparse(state, window, mode):
    visible = {"two_point": [4, 5], "three_point": [1, 4, 5], "five_point": [1, 2, 3, 4, 5]}[mode]
    result = np.zeros((5, 6, 9))
    mask = np.zeros((5, 6))
    current_pos = np.asarray(state.keypoint_pos_w, np.float32)
    target_pos = np.asarray(window.keypoint_pos_w, np.float32).reshape(5, 6, 3)
    current_rot = Rotation.from_quat(np.asarray(state.keypoint_quat_wxyz, np.float32), scalar_first=True)
    target_quat = np.asarray(window.keypoint_quat_wxyz, np.float32).reshape(5, 6, 4)
    for frame in range(5):
        for body in visible:
            target_rot = Rotation.from_quat(target_quat[frame, body], scalar_first=True)
            result[frame, body, :3] = current_rot[body].inv().apply(target_pos[frame, body] - current_pos[body])
            result[frame, body, 3:] = (current_rot[body].inv() * target_rot).as_matrix()[:, :2].ravel()
            mask[frame, body] = 1
    return np.concatenate([result.ravel(), mask.ravel(), [1, 1]])


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("kind", ["global", "global-pose-validity"])
@pytest.mark.parametrize("mode", ["two_point", "three_point", "five_point"])
def test_sparse_observation_matches_training_in_each_body_frame(tmp_path, legacy, kind, mode):
    policy = _policy(tmp_path, kind, legacy)
    assert set(policy.sparse_modes) == {"two_point", "three_point", "five_point"}
    state, window = _inputs()
    window.tracking_mode = mode
    policy.set_reference(window)
    command = policy.step(state)
    # 864 proprioception + 290 dense joints + 15 dense position + 30 dense orientation.
    np.testing.assert_allclose(policy.last_observation[1199:1501], _expected_sparse(state, window, mode), atol=1e-6)
    assert np.isfinite(command.q).all()
    # References are already world-aligned. Translating one target must survive the
    # native dense-reference alignment and update only that body's local residual.
    positions = np.asarray(window.keypoint_pos_w)
    positions[4, 0] += 0.05
    window.keypoint_pos_w = positions
    policy.step(state)
    np.testing.assert_allclose(policy.last_observation[1199:1501], _expected_sparse(state, window, mode), atol=1e-6)


@pytest.mark.parametrize("legacy", [False, True])
def test_dense_mode_preserves_released_zero_blocks_and_selector(tmp_path, legacy):
    policy = _policy(tmp_path, legacy=legacy)
    state, window = _inputs()
    window.tracking_mode = "full_body"
    policy.set_reference(window)
    first = policy.step(state)
    np.testing.assert_array_equal(policy.last_observation[1199:1499], np.zeros(300))
    np.testing.assert_array_equal(policy.last_observation[1499:1501], [1, 0])
    policy.reset()
    state.keypoint_pos_w = state.keypoint_quat_wxyz = []
    window.keypoint_pos_w = window.keypoint_quat_wxyz = []
    second = policy.step(state)
    np.testing.assert_array_equal(first.q, second.q)


def test_local_does_not_expose_a_sparse_mode(tmp_path):
    policy = _policy(tmp_path, "local")
    assert policy.sparse_modes == []
    state, window = _inputs()
    policy.set_reference(window)
    with pytest.raises(ValueError, match="does not support"):
        policy.step(state)


@pytest.mark.parametrize("failure", ["mode", "state_count", "target_count", "nan", "nonunit", "zeroquat"])
def test_invalid_sparse_input_does_not_advance_history(tmp_path, failure):
    policy = _policy(tmp_path)
    state, window = _inputs()
    policy.set_reference(window)
    expected = policy.step(state).q
    policy.reset()
    if failure == "mode":
        window.tracking_mode = "head_and_hands"
    elif failure == "state_count":
        state.keypoint_pos_w = state.keypoint_pos_w[:-1]
    elif failure == "target_count":
        window.keypoint_quat_wxyz = window.keypoint_quat_wxyz[:-1]
    elif failure == "nan":
        positions = np.asarray(window.keypoint_pos_w)
        positions[0, 0] = np.nan
        window.keypoint_pos_w = positions
    else:
        quats = np.asarray(state.keypoint_quat_wxyz)
        quats[0] *= 0 if failure == "zeroquat" else 2
        state.keypoint_quat_wxyz = quats
    message = {
        "mode": "does not support",
        "state_count": "six keypoint poses",
        "target_count": "six keypoint poses",
        "nan": "must be finite",
    }.get(failure, "unit WXYZ")
    with pytest.raises(ValueError, match=message):
        policy.step(state)
    state, window = _inputs()
    policy.set_reference(window)
    np.testing.assert_array_equal(policy.step(state).q, expected)
