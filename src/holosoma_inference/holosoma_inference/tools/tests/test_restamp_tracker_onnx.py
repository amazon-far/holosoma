"""Restamping replaces a tracker checkpoint's metadata with the release contract and leaves its graph untouched."""

from __future__ import annotations

import copy
import json

import numpy as np
import onnx
import onnxruntime
import pytest

from holosoma_inference.tools.restamp_tracker_onnx import build_contract, main, restamp_tracker_onnx
from holosoma_inference.tools.tracker_specs import SPECS
from holosoma_inference.tracking.contract import HISTORY_INITIALIZATION_KEY, parse_tracker_contract
from holosoma_inference.tracking.tests.helpers import export_record, write_tracker_onnx

PROVENANCE = {
    "experiment_config": None,  # replaced by the export record's training config
    "wandb_run_path": "entity/project/run",
    "run_path": "runs/run",
    "iteration": "1000",
    "robot_urdf": "<robot/>",
    "joint_stiffness": "[1.0]",
}


def _uncontracted_export(tmp_path, kind: str, **overrides):
    record = export_record(kind)
    metadata = dict(record["metadata"])
    metadata.update({key: value for key, value in PROVENANCE.items() if value is not None})
    metadata.update(overrides)
    path = tmp_path / f"uncontracted_{kind}.onnx"
    write_tracker_onnx(path, metadata, record["onnx_obs_dim"])
    model = onnx.load(str(path))
    model.doc_string = "trained on a private cluster"
    onnx.save(model, str(path))
    return path, record["onnx_obs_dim"]


def _run(path, obs_dim, seed=0):
    session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    obs = np.random.default_rng(seed).standard_normal((1, obs_dim)).astype(np.float32)
    return session.run(["actions"], {"obs": obs, "time_step": np.zeros((1, 1), dtype=np.float32)})[0]


@pytest.mark.parametrize("kind", ["local", "global", "global-pose-validity"])
def test_restamp_keeps_the_graph_and_writes_only_the_contract(tmp_path, kind):
    source, obs_dim = _uncontracted_export(tmp_path, kind)
    destination = tmp_path / f"holosoma_{kind}.onnx"

    report = restamp_tracker_onnx(source, destination, SPECS[f"holosoma-{kind}"])

    before, after = onnx.load(str(source)), onnx.load(str(destination))
    assert after.graph.SerializeToString() == before.graph.SerializeToString()
    assert after.opset_import == before.opset_import and after.ir_version == before.ir_version
    np.testing.assert_array_equal(_run(destination, obs_dim), _run(source, obs_dim))

    metadata = {entry.key: entry.value for entry in after.metadata_props}
    contract = parse_tracker_contract(metadata, observation_dim=obs_dim, action_dim=29)
    assert set(metadata) == set(contract.to_metadata())
    assert after.doc_string == ""
    for key in (*PROVENANCE, "wbt_history_initialization", "anchor_body_name"):
        assert key not in metadata
    assert set(report["removed_metadata_keys"]) >= set(PROVENANCE)
    assert report["kind"] == kind.split("-")[0] and report["observation_dim"] == obs_dim
    history_initialization = "repeat_first" if kind == "local" else "zero"
    assert metadata[HISTORY_INITIALIZATION_KEY] == report["history_initialization"] == history_initialization


def test_restamp_refuses_a_spec_the_training_config_contradicts(tmp_path):
    source, _ = _uncontracted_export(tmp_path, "local")
    spec = copy.deepcopy(SPECS["holosoma-local"])
    spec["groups"][0]["history_length"] = 4
    with pytest.raises(ValueError, match="history"):
        restamp_tracker_onnx(source, tmp_path / "out.onnx", spec)

    spec = copy.deepcopy(SPECS["holosoma-local"])
    spec["action_clip"] = 100.0
    with pytest.raises(ValueError, match="action clip"):
        restamp_tracker_onnx(source, tmp_path / "out.onnx", spec)


def test_restamp_refuses_a_spec_for_another_tracker(tmp_path):
    source, _ = _uncontracted_export(tmp_path, "local")
    with pytest.raises(ValueError, match="observation terms"):
        restamp_tracker_onnx(source, tmp_path / "out.onnx", SPECS["holosoma-global"])
    # The pose-validity layout has one more term than the 1501-D export, and the 1501-D layout one fewer.
    source, _ = _uncontracted_export(tmp_path, "global")
    with pytest.raises(ValueError, match="observation terms"):
        restamp_tracker_onnx(source, tmp_path / "out.onnx", SPECS["holosoma-global-pose-validity"])
    source, _ = _uncontracted_export(tmp_path, "global-pose-validity")
    with pytest.raises(ValueError, match="observation terms"):
        restamp_tracker_onnx(source, tmp_path / "out.onnx", SPECS["holosoma-global"])


def test_restamp_checks_the_recorded_history_initialization(tmp_path):
    source, _ = _uncontracted_export(tmp_path, "local", wbt_history_initialization="zero")
    with pytest.raises(ValueError, match="history initialization"):
        restamp_tracker_onnx(source, tmp_path / "out.onnx", SPECS["holosoma-local"])


def test_restamp_records_a_history_initialization_other_than_the_specs(tmp_path, capsys):
    source, _ = _uncontracted_export(tmp_path, "global", wbt_history_initialization="repeat_first")
    with pytest.raises(ValueError, match="history initialization"):
        restamp_tracker_onnx(source, tmp_path / "out.onnx", SPECS["holosoma-global"])

    destination = tmp_path / "holosoma_global.onnx"
    main([str(source), str(destination), "--spec", "holosoma-global", "--history-initialization", "repeat_first"])
    assert json.loads(capsys.readouterr().out)["history_initialization"] == "repeat_first"
    metadata = {entry.key: entry.value for entry in onnx.load(str(destination)).metadata_props}
    assert metadata[HISTORY_INITIALIZATION_KEY] == "repeat_first"
    assert "wbt_history_initialization" not in metadata


def test_restamp_never_overwrites_silently(tmp_path):
    source, _ = _uncontracted_export(tmp_path, "local")
    destination = tmp_path / "holosoma_local.onnx"
    restamp_tracker_onnx(source, destination, SPECS["holosoma-local"])
    with pytest.raises(FileExistsError):
        restamp_tracker_onnx(source, destination, SPECS["holosoma-local"])
    restamp_tracker_onnx(source, destination, SPECS["holosoma-local"], replace=True)
    with pytest.raises(ValueError, match="differ"):
        restamp_tracker_onnx(source, source, SPECS["holosoma-local"], replace=True)


def test_cli_accepts_a_spec_file(tmp_path, capsys):
    source, _ = _uncontracted_export(tmp_path, "global")
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(SPECS["holosoma-global"]))
    main([str(source), str(tmp_path / "out.onnx"), "--spec", str(spec_path)])
    report = json.loads(capsys.readouterr().out)
    assert report["kind"] == "global" and report["robot"] == ""


def test_restamp_records_the_robot_plant(tmp_path, capsys):
    source, _ = _uncontracted_export(tmp_path, "local")
    destination = tmp_path / "holosoma_local.onnx"
    main([str(source), str(destination), "--spec", "holosoma-local", "--robot", "g1_29dof"])
    assert json.loads(capsys.readouterr().out)["robot"] == "g1_29dof"
    metadata = {entry.key: entry.value for entry in onnx.load(str(destination)).metadata_props}
    assert parse_tracker_contract(metadata).robot == "g1_29dof"


def _permuted_export() -> tuple[dict[str, str], list[str], dict[str, float]]:
    """An export whose simulator joint order (joint_names) is the reverse of its action order (dof_names)."""
    metadata = dict(export_record("local")["metadata"])
    dof_names = json.loads(metadata["dof_names"])
    defaults = dict(zip(dof_names, json.loads(metadata["default_joint_pos"]), strict=False))
    joint_names = dof_names[::-1]
    metadata["joint_names"] = json.dumps(joint_names)
    metadata["default_joint_pos"] = json.dumps([defaults[name] for name in joint_names])
    return metadata, dof_names, defaults


def test_the_default_pose_is_reordered_from_joint_names_to_dof_names():
    metadata, dof_names, defaults = _permuted_export()
    contract = build_contract(metadata, SPECS["holosoma-local"])
    assert contract.default_joint_pos == tuple(defaults[name] for name in dof_names)
    assert contract.kp == tuple(json.loads(metadata["kp"]))


def test_a_default_pose_labeled_with_the_wrong_joint_order_is_rejected():
    metadata, dof_names, defaults = _permuted_export()
    metadata["default_joint_pos"] = json.dumps([defaults[name] for name in dof_names])
    with pytest.raises(ValueError, match="default pose"):
        build_contract(metadata, SPECS["holosoma-local"])


def test_joint_names_must_name_the_same_joints_as_dof_names():
    metadata, dof_names, _defaults = _permuted_export()
    metadata["joint_names"] = json.dumps(["unknown_joint", *dof_names[1:]])
    with pytest.raises(ValueError, match="permutation"):
        build_contract(metadata, SPECS["holosoma-local"])
