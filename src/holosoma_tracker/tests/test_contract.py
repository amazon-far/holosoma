"""The tracker contract round-trips through ONNX metadata, rejects partial or inconsistent checkpoints, and loads in
the native inference core."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _contract import KINDS, export_record, release_contract, write_tracker_onnx

from holosoma_tracker.contract import (
    KIND_KEY,
    LAYOUT_KEY,
    ROBOT_KEY,
    TRACKING_MODES_KEY,
    VERSION_KEY,
    parse_tracker_contract,
)


@pytest.mark.parametrize(
    ("kind", "width", "history_initialization"),
    [("local", 2267, "repeat_first"), ("global", 1501, "zero"), ("global-pose-validity", 1502, "zero")],
)
def test_release_contracts_match_the_exported_actor_widths(kind: str, width: int, history_initialization: str) -> None:
    contract = release_contract(kind)
    assert contract.observation_dim == width == export_record(kind)["onnx_obs_dim"]
    assert [group.history_length for group in contract.groups] == [9, 1]
    assert contract.history_initialization == history_initialization
    assert contract.action_clip == 20.0
    assert contract.anchor_body == "pelvis"
    assert contract.reference_joint_velocity == "forward_difference"
    assert parse_tracker_contract(contract.to_metadata(), observation_dim=width, action_dim=29) == contract


def test_release_action_scales_are_a_quarter_of_effort_over_stiffness() -> None:
    for kind in KINDS:
        contract = release_contract(kind)
        training = json.loads(export_record(kind)["metadata"]["experiment_config"])
        effort = np.asarray(training["robot"]["dof_effort_limit_list"])
        np.testing.assert_allclose(contract.action_scale, 0.25 * effort / np.asarray(contract.kp), rtol=1e-6)


def test_local_layout_reads_the_lookahead_targets_first() -> None:
    contract = release_contract("local")
    targets = contract.groups[1].terms
    assert [term.kind for term in targets[:3]] == ["ref_joint_pos", "ref_joint_vel", "ref_anchor_ori_6d"]
    assert all(term.frames == (0, 2, 4, 6, 8) for term in targets[:3])
    assert [term.dim for term in targets[:3]] == [145, 145, 30]
    assert {term.kind for term in targets[3:-1]} == {"zeros"}
    assert targets[-1].kind == "constant"
    assert targets[-1].value == (1.0, 0.0, 0.0)


def test_global_layout_splits_the_reference_joints_and_fixes_the_sparse_inputs() -> None:
    contract = release_contract("global")
    assert contract.groups[0].terms[-1].kind == "base_lin_vel"
    targets = contract.groups[1].terms
    assert [(term.name, term.kind, term.dim) for term in targets] == [
        ("obs0a_dense_joints_pos", "ref_joint_pos", 145),
        ("obs0a_dense_joints_vel", "ref_joint_vel", 145),
        ("obs0b_dense_root_pos", "ref_anchor_pos_delta", 15),
        ("obs0c_dense_root_ori", "ref_anchor_ori_6d", 30),
        ("obs1_sparse_poses", "zeros", 270),
        ("obs2_sparse_masks", "zeros", 30),
        ("obs3_encoder_select", "constant", 2),
    ]
    assert targets[-1].value == (1.0, 0.0)
    assert contract.tracking_modes == ("full_body", "five_point", "three_point", "two_point")


def test_pose_validity_layout_appends_one_input_to_the_global_layout() -> None:
    base, contract = release_contract("global"), release_contract("global-pose-validity")
    assert [term.kind for term in contract.terms[:-1]] == [term.kind for term in base.terms]
    assert contract.terms[-1].kind == "pose_validity"
    assert contract.terms[-1].dim == 1
    assert contract.groups[1].history_length == 1
    assert contract.observation_dim == base.observation_dim + 1


def _metadata(kind: str = "local") -> dict[str, str]:
    return release_contract(kind).to_metadata()


def test_missing_contract_points_at_the_restamp_tool() -> None:
    metadata = _metadata()
    del metadata[VERSION_KEY]
    with pytest.raises(ValueError, match="restamp_tracker_onnx"):
        parse_tracker_contract(metadata)


@pytest.mark.parametrize("key", ["kp", LAYOUT_KEY, "observation_names", "default_joint_pos"])
def test_incomplete_contract_is_rejected(key: str) -> None:
    metadata = _metadata()
    del metadata[key]
    with pytest.raises(ValueError, match="missing"):
        parse_tracker_contract(metadata)


def test_unknown_contract_key_is_rejected() -> None:
    metadata = _metadata()
    metadata["holosoma_tracker_extra"] = "1"
    with pytest.raises(ValueError, match="unknown contract keys"):
        parse_tracker_contract(metadata)


def test_observation_names_must_match_the_layout() -> None:
    metadata = _metadata()
    names = json.loads(metadata["observation_names"])
    metadata["observation_names"] = json.dumps(names[::-1])
    with pytest.raises(ValueError, match="do not match"):
        parse_tracker_contract(metadata)


def test_term_dims_must_match_their_kind() -> None:
    metadata = _metadata()
    layout = json.loads(metadata[LAYOUT_KEY])
    layout[1]["terms"][0]["dim"] += 1
    metadata[LAYOUT_KEY] = json.dumps(layout)
    with pytest.raises(ValueError, match="declares dim"):
        parse_tracker_contract(metadata)


@pytest.mark.parametrize("kind", ["keypoint_poses", "encoder_select", "ref_joint_pos_vel"])
def test_the_earlier_term_kinds_are_rejected(kind: str) -> None:
    metadata = _metadata("global")
    layout = json.loads(metadata[LAYOUT_KEY])
    layout[1]["terms"][-1]["kind"] = kind
    metadata[LAYOUT_KEY] = json.dumps(layout)
    with pytest.raises(ValueError, match="unsupported kind"):
        parse_tracker_contract(metadata)


def test_reference_terms_share_one_frames_list() -> None:
    metadata = _metadata()
    layout = json.loads(metadata[LAYOUT_KEY])
    layout[1]["terms"][1]["frames"] = [0, 1, 2, 3, 4]
    metadata[LAYOUT_KEY] = json.dumps(layout)
    with pytest.raises(ValueError, match="share one frames list"):
        parse_tracker_contract(metadata)


def test_local_tracker_cannot_consume_a_root_pose() -> None:
    metadata = _metadata("global")
    metadata[KIND_KEY] = "local"
    del metadata[TRACKING_MODES_KEY]
    with pytest.raises(ValueError, match="only valid for a global tracker"):
        parse_tracker_contract(metadata)


def test_tracking_modes_are_optional_and_validated() -> None:
    metadata = _metadata("global")
    del metadata[TRACKING_MODES_KEY]
    assert parse_tracker_contract(metadata).tracking_modes == ()
    metadata[TRACKING_MODES_KEY] = json.dumps(["five_point"])
    with pytest.raises(ValueError, match="full_body"):
        parse_tracker_contract(metadata)
    local = _metadata()
    local[TRACKING_MODES_KEY] = json.dumps(["full_body"])
    with pytest.raises(ValueError, match="local tracker"):
        parse_tracker_contract(local)


def test_widths_are_checked_against_the_graph() -> None:
    with pytest.raises(ValueError, match="2267-D"):
        parse_tracker_contract(_metadata(), observation_dim=2266)
    with pytest.raises(ValueError, match="29 joints"):
        parse_tracker_contract(_metadata(), action_dim=23)


def test_non_finite_gains_are_rejected() -> None:
    metadata = _metadata()
    kp = json.loads(metadata["kp"])
    metadata["kp"] = json.dumps([float("nan"), *kp[1:]])
    with pytest.raises(ValueError, match="kp"):
        parse_tracker_contract(metadata)


def test_the_robot_plant_is_optional_and_validated() -> None:
    assert parse_tracker_contract(_metadata()).robot == ""
    metadata = replace(release_contract("local"), robot="g1-29dof-model15").to_metadata()
    assert metadata[ROBOT_KEY] == "g1-29dof-model15"
    assert parse_tracker_contract(metadata).robot == "g1-29dof-model15"
    metadata[ROBOT_KEY] = "g1 29dof"
    with pytest.raises(ValueError, match="robot preset name"):
        parse_tracker_contract(metadata)


@pytest.mark.parametrize("kind", KINDS)
def test_the_native_core_runs_the_contract(tmp_path: Path, kind: str) -> None:
    native = pytest.importorskip("holosoma_inference._native", reason="needs the holosoma_inference native build")
    contract = replace(release_contract(kind), robot="g1-29dof-model15")
    path = tmp_path / f"{kind}.onnx"
    write_tracker_onnx(path, contract.to_metadata(), contract.observation_dim)

    policy = native.Policy.from_live_model(str(path))
    assert policy.tracker_contract["kind"] == contract.kind
    assert policy.tracker_contract["observation_dim"] == contract.observation_dim
    assert policy.tracker_contract["uses_pose_validity"] == contract.uses("pose_validity")
    assert list(policy.lookahead_offsets) == [0, 2, 4, 6, 8]
