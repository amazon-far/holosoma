"""Exports carry the full tracker contract, the same one ``restamp_tracker_onnx`` gives an export without it."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import onnx
import pytest
import torch

from holosoma_inference.tools.restamp_tracker_onnx import restamp_tracker_onnx
from holosoma_inference.tools.tracker_specs import SPECS
from holosoma_inference.tracking.contract import parse_tracker_contract
from holosoma_tracker.agents.config import TrackerPPOConfig
from holosoma_tracker.agents.ppo import TrackerPPO
from holosoma_tracker.config_values.experiment import holosoma_local
from holosoma_tracker.config_values.recipe import holosoma_local_action
from holosoma_tracker.export import configured_action_scales, export_tracker_onnx, tracker_contract_metadata
from holosoma_tracker.networks import local

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "holosoma_local_actor_contract.json"
ROBOT_PRESET = "g1-29dof-model15"
assert holosoma_local.observation is not None
OBSERVATION = holosoma_local.observation


def _config() -> TrackerPPOConfig:
    config = holosoma_local.algo.config
    assert isinstance(config, TrackerPPOConfig)
    return config


def _action_scales() -> list[float]:
    return configured_action_scales(holosoma_local.robot, holosoma_local_action)


def _contract_metadata(observation: Any = OBSERVATION) -> dict[str, str]:
    return tracker_contract_metadata(
        spec_name=_config().export_spec,
        robot_preset=_config().export_robot,
        robot=holosoma_local.robot,
        action=holosoma_local_action,
        observation=observation,
        actor_obs_keys=_config().module_dict.actor.input_dim,
        action_scale=_action_scales(),
    )


def _metadata(path: Path) -> dict[str, str]:
    return {entry.key: entry.value for entry in onnx.load(str(path)).metadata_props}


def _export(tmp_path: Path) -> Path:
    torch.manual_seed(0)
    actor = local.HolosomaLocalActor(local.OBS_DIM, 29).eval()
    path = tmp_path / "release.onnx"
    export_tracker_onnx(actor, path, _contract_metadata(), observation_dim=local.OBS_DIM, action_dim=29)
    return path


def test_export_carries_the_contract_the_restamp_tool_writes(tmp_path: Path) -> None:
    helpers = pytest.importorskip("holosoma_inference.tracking.tests.helpers")
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    training_metadata = {**fixture["metadata"], "experiment_config": json.dumps(fixture["experiment_config"])}
    training = tmp_path / "training.onnx"
    helpers.write_tracker_onnx(training, training_metadata, fixture["onnx_obs_dim"])
    restamped = tmp_path / "restamped.onnx"
    restamp_tracker_onnx(training, restamped, SPECS["holosoma-local"], robot=ROBOT_PRESET)

    ours = _export(tmp_path)
    assert _metadata(ours) == _metadata(restamped)
    contract = parse_tracker_contract(_metadata(ours), observation_dim=local.OBS_DIM, action_dim=29)
    assert (contract.kind, contract.robot, contract.history_initialization) == ("local", ROBOT_PRESET, "repeat_first")
    assert contract.observation_dim == local.OBS_DIM
    assert {value.name for value in onnx.load(str(ours)).graph.input} == {"obs"}


def test_export_records_the_configured_history_initialization() -> None:
    groups = dict(OBSERVATION.groups)
    groups["actor_obs"] = replace(groups["actor_obs"], history_initialization="zero")
    metadata = _contract_metadata(replace(OBSERVATION, groups=groups))
    assert metadata["holosoma_tracker_history_initialization"] == "zero"


def test_tracker_ppo_exports_the_contract_of_its_environment() -> None:
    env = SimpleNamespace(
        robot_config=holosoma_local.robot,
        action_scales=torch.tensor(_action_scales(), dtype=torch.float32),
        action_manager=SimpleNamespace(cfg=holosoma_local_action),
        observation_manager=SimpleNamespace(cfg=OBSERVATION),
    )
    ppo: Any = SimpleNamespace(env=env, config=_config(), actor_obs_keys=_config().module_dict.actor.input_dim)
    assert TrackerPPO._export_metadata(ppo) == _contract_metadata()
