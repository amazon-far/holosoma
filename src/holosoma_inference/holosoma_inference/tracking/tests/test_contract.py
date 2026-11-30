"""The tracker contract round-trips through ONNX metadata and rejects partial or inconsistent checkpoints."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import onnxruntime
import pytest

from holosoma_inference.tracking.contract import (
    KIND_KEY,
    LAYOUT_KEY,
    ROBOT_KEY,
    TRACKING_MODES_KEY,
    VERSION_KEY,
    load_tracker_contract,
    parse_tracker_contract,
)

from .helpers import export_record, release_contract, write_tracker_onnx


@pytest.mark.parametrize(
    ("kind", "width", "history_initialization"),
    [("local", 2267, "repeat_first"), ("global", 1501, "zero"), ("global-pose-validity", 1502, "zero")],
)
def test_release_contracts_match_the_exported_actor_widths(kind, width, history_initialization):
    contract = release_contract(kind)
    assert contract.observation_dim == width == export_record(kind)["onnx_obs_dim"]
    assert [group.history_length for group in contract.groups] == [9, 1]
    assert contract.history_initialization == history_initialization
    assert contract.action_clip == 20.0
    assert contract.anchor_body == "pelvis"
    assert contract.reference_joint_velocity == "forward_difference"
    assert parse_tracker_contract(contract.to_metadata(), observation_dim=width, action_dim=29) == contract


def test_release_action_scales_are_a_quarter_of_effort_over_stiffness():
    for kind in ("local", "global", "global-pose-validity"):
        contract = release_contract(kind)
        training = json.loads(export_record(kind)["metadata"]["experiment_config"])
        effort = np.asarray(training["robot"]["dof_effort_limit_list"])
        np.testing.assert_allclose(contract.action_scale, 0.25 * effort / np.asarray(contract.kp), rtol=1e-6)


def test_local_layout_reads_the_lookahead_targets_first():
    contract = release_contract("local")
    targets = contract.groups[1].terms
    assert [term.kind for term in targets[:3]] == ["ref_joint_pos", "ref_joint_vel", "ref_anchor_ori_6d"]
    assert all(term.frames == (0, 2, 4, 6, 8) for term in targets[:3])
    assert [term.dim for term in targets[:3]] == [145, 145, 30]
    assert targets[-1].kind == "constant"
    assert targets[-1].value == (1.0, 0.0, 0.0)


def test_global_layout_has_root_velocity_and_anchor_translation():
    contract = release_contract("global")
    assert contract.groups[0].terms[-1].kind == "base_lin_vel"
    assert [term.kind for term in contract.groups[1].terms] == [
        "ref_joint_pos_vel",
        "ref_anchor_pos_delta",
        "ref_anchor_ori_6d",
        "keypoint_poses",
        "keypoint_masks",
        "encoder_select",
    ]
    assert contract.tracking_modes == ("full_body", "five_point", "three_point", "two_point")


def test_pose_validity_layout_appends_one_input_to_the_global_layout():
    base, contract = release_contract("global"), release_contract("global-pose-validity")
    assert [term.kind for term in contract.terms[:-1]] == [term.kind for term in base.terms]
    assert contract.terms[-1].kind == "pose_validity"
    assert contract.terms[-1].dim == 1
    assert contract.groups[1].history_length == 1
    assert contract.observation_dim == base.observation_dim + 1


def _metadata(kind: str = "local") -> dict[str, str]:
    return release_contract(kind).to_metadata()


def test_missing_contract_points_at_the_restamp_tool():
    metadata = _metadata()
    del metadata[VERSION_KEY]
    with pytest.raises(ValueError, match="restamp_tracker_onnx"):
        parse_tracker_contract(metadata)


@pytest.mark.parametrize("key", ["kp", LAYOUT_KEY, "observation_names", "default_joint_pos"])
def test_incomplete_contract_is_rejected(key):
    metadata = _metadata()
    del metadata[key]
    with pytest.raises(ValueError, match="missing"):
        parse_tracker_contract(metadata)


def test_unknown_contract_key_is_rejected():
    metadata = _metadata()
    metadata["holosoma_tracker_extra"] = "1"
    with pytest.raises(ValueError, match="unknown contract keys"):
        parse_tracker_contract(metadata)


def test_observation_names_must_match_the_layout():
    metadata = _metadata()
    names = json.loads(metadata["observation_names"])
    metadata["observation_names"] = json.dumps(names[::-1])
    with pytest.raises(ValueError, match="do not match"):
        parse_tracker_contract(metadata)


def test_term_dims_must_match_their_kind():
    metadata = _metadata()
    layout = json.loads(metadata[LAYOUT_KEY])
    layout[1]["terms"][0]["dim"] += 1
    metadata[LAYOUT_KEY] = json.dumps(layout)
    with pytest.raises(ValueError, match="declares dim"):
        parse_tracker_contract(metadata)


def test_local_tracker_cannot_consume_a_root_pose():
    metadata = _metadata("global")
    metadata[KIND_KEY] = "local"
    del metadata[TRACKING_MODES_KEY]
    with pytest.raises(ValueError, match="only valid for a global tracker"):
        parse_tracker_contract(metadata)


def test_widths_are_checked_against_the_graph():
    with pytest.raises(ValueError, match="2267-D"):
        parse_tracker_contract(_metadata(), observation_dim=2266)
    with pytest.raises(ValueError, match="29 joints"):
        parse_tracker_contract(_metadata(), action_dim=23)


def test_non_finite_gains_are_rejected():
    metadata = _metadata()
    kp = json.loads(metadata["kp"])
    metadata["kp"] = json.dumps([float("nan"), *kp[1:]])
    with pytest.raises(ValueError, match="kp"):
        parse_tracker_contract(metadata)


def test_the_robot_plant_is_optional_and_validated():
    assert parse_tracker_contract(_metadata()).robot == ""
    metadata = replace(release_contract("local"), robot="g1_29dof").to_metadata()
    assert metadata[ROBOT_KEY] == "g1_29dof"
    assert parse_tracker_contract(metadata).robot == "g1_29dof"
    metadata[ROBOT_KEY] = "g1 29dof"
    with pytest.raises(ValueError, match="robot preset name"):
        parse_tracker_contract(metadata)


def test_load_from_a_session_checks_inputs_and_outputs(tmp_path):
    contract = release_contract("local")
    path = tmp_path / "local.onnx"
    write_tracker_onnx(path, contract.to_metadata(), contract.observation_dim)
    session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    assert load_tracker_contract(session) == contract

    narrow = tmp_path / "narrow.onnx"
    write_tracker_onnx(narrow, contract.to_metadata(), contract.observation_dim - 3)
    session = onnxruntime.InferenceSession(str(narrow), providers=["CPUExecutionProvider"])
    with pytest.raises(ValueError, match="ONNX obs input"):
        load_tracker_contract(session)
