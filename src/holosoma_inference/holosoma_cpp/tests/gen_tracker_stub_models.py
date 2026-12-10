#!/usr/bin/env python3
"""Emit small Holosoma tracker-contract ONNX models for the C++ tracker tests."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gen_live_stub_models import ACTION_DIM, DOF_NAMES

# The Holosoma tracker contract (tracker_contract.cpp) of the flat 0p2s stub layout.
CONTRACT_FRAMES = [0, 2, 4, 6, 8]
# The checkpoint joint order of the released trackers.
TRACKER_ORDER = tuple(
    DOF_NAMES[i]
    for i in (0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 22, 4, 10, 16, 23, 5, 11, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28)
)


def _contract_layout() -> list[dict]:
    proprio = [
        {"name": f"obs{i}_{name}", "kind": kind, "dim": dim, "scale": 1.0}
        for i, (name, kind, dim) in enumerate(
            (
                ("projected_gravity", "projected_gravity", 3),
                ("base_ang_vel", "base_ang_vel", 3),
                ("dof_pos", "joint_pos", ACTION_DIM),
                ("dof_vel", "joint_vel", ACTION_DIM),
                ("actions", "last_action", ACTION_DIM),
            )
        )
    ]
    targets = [
        {
            "name": "obs05_target",
            "kind": "ref_joint_pos",
            "dim": 5 * ACTION_DIM,
            "scale": 1.0,
            "frames": CONTRACT_FRAMES,
        },
        {
            "name": "obs06_target",
            "kind": "ref_joint_vel",
            "dim": 5 * ACTION_DIM,
            "scale": 1.0,
            "frames": CONTRACT_FRAMES,
        },
        {"name": "obs07_target", "kind": "ref_anchor_ori_6d", "dim": 30, "scale": 1.0, "frames": CONTRACT_FRAMES},
    ]
    for i, dim in enumerate((240, 9, 12, 6, 720, 60, 60), 8):
        targets.append({"name": f"obs{i:02d}_target", "kind": "zeros", "dim": dim, "scale": 1.0})
    targets.append({"name": "obs15_target", "kind": "constant", "dim": 3, "scale": 1.0, "value": [1.0, 0.0, 0.0]})
    return [
        {"name": "actor_obs", "history_length": 9, "terms": proprio},
        {"name": "actor_targets", "history_length": 1, "terms": targets},
    ]


def _global_contract_layout(pose_validity: bool, legacy_kinds: bool = False) -> list[dict]:
    """The released global layout: root linear velocity, [pos frames, vel frames], root translation, then the
    full-body mode's inactive keypoint targets (zeros) and encoder selector (a constant); ``legacy_kinds`` spells
    those three as earlier exports did."""
    layout = _contract_layout()
    layout[0]["terms"].append({"name": "obs5_base_lin_vel", "kind": "base_lin_vel", "dim": 3, "scale": 1.0})
    targets = [
        ("obs0a_dense_joints", "ref_joint_pos_vel", 10 * ACTION_DIM),
        ("obs0b_dense_root_pos", "ref_anchor_pos_delta", 15),
        ("obs0c_dense_root_ori", "ref_anchor_ori_6d", 30),
    ]
    layout[1]["terms"] = [
        {"name": name, "kind": kind, "dim": dim, "scale": 1.0, "frames": CONTRACT_FRAMES} for name, kind, dim in targets
    ]
    keypoints = [("obs1_sparse_poses", "keypoint_poses", 270), ("obs2_sparse_masks", "keypoint_masks", 30)]
    if legacy_kinds:
        layout[1]["terms"] += [
            {"name": name, "kind": kind, "dim": dim, "scale": 1.0, "frames": CONTRACT_FRAMES}
            for name, kind, dim in keypoints
        ]
        layout[1]["terms"].append({"name": "obs3_encoder_select", "kind": "encoder_select", "dim": 2, "scale": 1.0})
    else:
        layout[1]["terms"] += [{"name": name, "kind": "zeros", "dim": dim, "scale": 1.0} for name, _, dim in keypoints]
        layout[1]["terms"].append(
            {"name": "obs3_encoder_select", "kind": "constant", "dim": 2, "scale": 1.0, "value": [1.0, 0.0]}
        )
    if pose_validity:
        layout[1]["terms"].append({"name": "obs4_pose_validity", "kind": "pose_validity", "dim": 1, "scale": 1.0})
    return layout


def _layout_width(layout: list[dict]) -> int:
    return sum(group["history_length"] * sum(term["dim"] for term in group["terms"]) for group in layout)


def _contract_metadata(dof_names: tuple[str, ...], layout: list[dict] | None = None) -> dict[str, str]:
    """The joint values of the flat 0p2s stub, by joint name, in ``dof_names`` order; a global layout if given."""
    global_kind = layout is not None
    layout = _contract_layout() if layout is None else layout
    index = [DOF_NAMES.index(name) for name in dof_names]
    metadata = {
        "holosoma_tracker_contract_version": "1",
        "holosoma_tracker_kind": "global" if global_kind else "local",
        "holosoma_tracker_observation_layout": json.dumps(layout, separators=(",", ":")),
        "holosoma_tracker_observation_clip": "100.0",
        "holosoma_tracker_action_clip": "20.0",
        "holosoma_tracker_history_initialization": "zero" if global_kind else "repeat_first",
        "holosoma_tracker_anchor_body": "pelvis",
        "holosoma_tracker_reference_joint_velocity": "forward_difference",
        "holosoma_tracker_control_rate_hz": "50.0",
        "holosoma_tracker_robot": "g1_29dof",
        "dof_names": json.dumps(list(dof_names)),
        "kp": json.dumps([40.0 + i for i in index]),
        "kd": json.dumps([4.0 + 0.1 * i for i in index]),
        "action_scale": json.dumps([1.0] * ACTION_DIM),
        "default_joint_pos": json.dumps([0.01 * i for i in index]),
        "observation_names": json.dumps([term["name"] for group in layout for term in group["terms"]]),
    }
    if global_kind:
        metadata["holosoma_tracker_tracking_modes"] = json.dumps(
            ["full_body", "five_point", "three_point", "two_point"]
        )
    return metadata


def _write_contract_model(
    path: Path,
    *,
    dof_names: tuple[str, ...] = DOF_NAMES,
    time_step: bool = False,
    edits: dict[str, str | None] | None = None,
    layout_edit=None,
    global_layout: list[dict] | None = None,
) -> None:
    """A tracker-contract stub: actions = obs[:29], with an obs input and optionally an unused time_step."""
    width = _layout_width(_contract_layout() if global_layout is None else global_layout)
    inputs = [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, width])]
    if time_step:
        inputs.append(helper.make_tensor_value_info("time_step", TensorProto.FLOAT, [1, 1]))
    actions = helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, ACTION_DIM])
    indices = numpy_helper.from_array(np.arange(ACTION_DIM, dtype=np.int64), name="indices")
    gather = helper.make_node("Gather", ["obs", "indices"], ["actions"], axis=1)
    model = helper.make_model(
        helper.make_graph([gather], "tracker_stub", inputs, [actions], initializer=[indices]),
        opset_imports=[helper.make_opsetid("", 17)],
    )
    model.ir_version = 9
    metadata = _contract_metadata(dof_names, global_layout)
    if layout_edit is not None:
        layout = json.loads(metadata["holosoma_tracker_observation_layout"])
        layout_edit(layout)
        metadata["holosoma_tracker_observation_layout"] = json.dumps(layout)
    for key, value in (edits or {}).items():
        if value is None:
            metadata.pop(key)
        else:
            metadata[key] = value
    for key, value in metadata.items():
        item = model.metadata_props.add()
        item.key = key
        item.value = value
    onnx.checker.check_model(model)
    onnx.save(model, path)


def _set_term(group: int, term: int, **fields):
    def edit(layout: list[dict]) -> None:
        layout[group]["terms"][term].update(fields)

    return edit


def _write_contract_models(output: Path) -> None:
    _write_contract_model(output / "tracker_contract.onnx")
    _write_contract_model(output / "tracker_contract_time_step.onnx", time_step=True)
    _write_contract_model(output / "tracker_contract_ordered.onnx", dof_names=TRACKER_ORDER)
    _write_contract_model(output / "tracker_contract_clip_small.onnx", edits={"holosoma_tracker_action_clip": "0.05"})
    bad = {
        "version": {"edits": {"holosoma_tracker_contract_version": "2"}},
        "unknown_key": {"edits": {"holosoma_tracker_future": "1"}},
        "missing_rate": {"edits": {"holosoma_tracker_control_rate_hz": None}},
        "anchor": {"edits": {"holosoma_tracker_anchor_body": "torso_link"}},
        "names": {"edits": {"observation_names": json.dumps(["obs0_projected_gravity"])}},
        "lin_vel": {"layout_edit": _set_term(0, 1, kind="base_lin_vel")},
        "frames": {"layout_edit": _set_term(1, 1, frames=[0, 1, 2, 3, 4])},
        "dim": {"layout_edit": _set_term(1, 0, dim=144)},
        "frame_order": {"layout_edit": _set_term(1, 0, frames=[0, 4, 2, 6, 8])},
    }
    for name, kwargs in bad.items():
        _write_contract_model(output / f"tracker_bad_{name}.onnx", **kwargs)
    _write_contract_model(output / "tracker_global.onnx", global_layout=_global_contract_layout(False))
    _write_contract_model(output / "tracker_global_pose_validity.onnx", global_layout=_global_contract_layout(True))
    legacy = _global_contract_layout(False, legacy_kinds=True)
    _write_contract_model(output / "tracker_global_legacy_kinds.onnx", global_layout=legacy)
    global_variants = {
        "global_no_modes": {"edits": {"holosoma_tracker_tracking_modes": None}},
        "global_other_modes": {"edits": {"holosoma_tracker_tracking_modes": json.dumps(["five_point"])}},
        "bad_global_local": {"edits": {"holosoma_tracker_kind": "local", "holosoma_tracker_tracking_modes": None}},
        "bad_global_legacy_encoder_value": {"global_layout": legacy, "layout_edit": _set_term(1, 5, value=[0.0, 1.0])},
    }
    for name, variant in global_variants.items():
        _write_contract_model(
            output / f"tracker_{name}.onnx", **{"global_layout": _global_contract_layout(False), **variant}
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    _write_contract_models(output)


if __name__ == "__main__":
    main()
