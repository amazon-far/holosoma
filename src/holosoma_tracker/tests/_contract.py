"""Shared builders of the contract tests: the presets' release contracts and stub tracker ONNX files."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper

from holosoma_tracker.config_values.experiment import holosoma_global, holosoma_global_superodom, holosoma_local
from holosoma_tracker.contract import TrackerContract, parse_tracker_contract
from holosoma_tracker.export import configured_action_scales, export_tracker_onnx, tracker_contract_metadata
from holosoma_tracker.networks import local
from holosoma_tracker.networks.local import NUM_DOFS

KINDS = ("local", "global", "global-pose-validity")
ROBOT_PRESET = "g1-29dof-model15"
"""The robot preset of the released exports."""
_PRESETS = {
    "local": (holosoma_local, "holosoma-local"),
    "global": (holosoma_global, "holosoma-global"),
    "global-pose-validity": (holosoma_global_superodom, "holosoma-global-pose-validity"),
}


def release_metadata(kind: str, *, robot_preset: str = "", observation: Any = None) -> dict[str, str]:
    """The contract metadata an export of ``kind``'s preset carries, with ``robot_preset`` and ``observation``
    (default: the preset's)."""
    experiment, spec_name = _PRESETS[kind]
    observation = observation or experiment.observation
    assert experiment.action is not None and observation is not None
    return tracker_contract_metadata(
        spec_name=spec_name,
        robot_preset=robot_preset,
        robot=experiment.robot,
        action=experiment.action,
        observation=observation,
        actor_obs_keys=cast("Any", experiment.algo.config).module_dict.actor.input_dim,
        action_scale=configured_action_scales(experiment.robot, experiment.action),
    )


def release_contract(kind: str) -> TrackerContract:
    """The contract an export of ``kind``'s preset carries, without a robot preset."""
    return parse_tracker_contract(release_metadata(kind))


def local_export_env() -> Any:
    """The stand-in environment a learner's ``_export_metadata`` reads, with the Holosoma-Local preset."""
    assert holosoma_local.action is not None
    return SimpleNamespace(
        robot_config=holosoma_local.robot,
        action_scales=torch.tensor(configured_action_scales(holosoma_local.robot, holosoma_local.action)),
        action_manager=SimpleNamespace(cfg=holosoma_local.action),
        observation_manager=SimpleNamespace(cfg=holosoma_local.observation),
    )


def local_export(tmp_path: Path) -> Path:
    """``export_tracker_onnx`` of ``HolosomaLocalActor(OBS_DIM, 29)`` seeded with 0, with the Local release contract."""
    torch.manual_seed(0)
    actor = local.HolosomaLocalActor(local.OBS_DIM, 29).eval()
    path = tmp_path / "release.onnx"
    metadata = release_metadata("local", robot_preset=ROBOT_PRESET)
    export_tracker_onnx(actor, path, metadata, observation_dim=local.OBS_DIM, action_dim=29)
    return path


def write_tracker_onnx(
    path: Path, metadata: dict[str, str], obs_dim: int, *, action_dim: int = NUM_DOFS, time_step: bool = True
) -> Path:
    """A linear stub actor ``actions = obs @ W`` with the export's input and output names (``time_step``: the unused
    second input of the global exports), carrying ``metadata``."""
    i = np.arange(obs_dim, dtype=np.float64)[:, None]
    j = np.arange(action_dim, dtype=np.float64)[None, :]
    weight = (0.02 * np.sin(0.7 * i + 1.3 * j)).astype(np.float32)
    inputs = [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, obs_dim])]
    if time_step:
        inputs.append(helper.make_tensor_value_info("time_step", TensorProto.FLOAT, [1, 1]))
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["obs", "W"], ["actions"])],
        "tracker_stub",
        inputs,
        [helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, action_dim])],
        initializer=[numpy_helper.from_array(weight, "W")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    for key, value in metadata.items():
        model.metadata_props.append(onnx.StringStringEntryProto(key=key, value=value))
    onnx.save(model, str(path))
    return path
