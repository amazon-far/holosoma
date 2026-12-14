"""Exports carry the full tracker contract, with the released Holosoma-Local policy's interface."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import onnx
import torch
from _helpers import local_contract_metadata, local_export

from holosoma_tracker.agents.config import TrackerPPOConfig
from holosoma_tracker.agents.ppo import TrackerPPO
from holosoma_tracker.config_values.experiment import holosoma_local
from holosoma_tracker.config_values.recipe import holosoma_local_action
from holosoma_tracker.contract import parse_tracker_contract
from holosoma_tracker.export import configured_action_scales
from holosoma_tracker.networks import local

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "holosoma_local_actor_contract.json"
ROBOT_PRESET = "g1-29dof-model15"
assert holosoma_local.observation is not None
OBSERVATION = holosoma_local.observation


def _config() -> TrackerPPOConfig:
    config = holosoma_local.algo.config
    assert isinstance(config, TrackerPPOConfig)
    return config


def test_export_records_the_released_policy_interface(tmp_path: Path) -> None:
    released = json.loads(FIXTURE.read_text(encoding="utf-8"))["metadata"]
    path = local_export(tmp_path)
    metadata = {entry.key: entry.value for entry in onnx.load(str(path)).metadata_props}
    contract = parse_tracker_contract(metadata, observation_dim=local.OBS_DIM, action_dim=29)
    for key in ("dof_names", "kp", "kd", "action_scale"):
        assert list(getattr(contract, key)) == json.loads(released[key])
    defaults = dict(zip(json.loads(released["joint_names"]), json.loads(released["default_joint_pos"]), strict=True))
    assert list(contract.default_joint_pos) == [defaults[name] for name in contract.dof_names]
    assert (contract.kind, contract.robot, contract.history_initialization) == ("local", ROBOT_PRESET, "repeat_first")
    assert {value.name for value in onnx.load(str(path)).graph.input} == {"obs"}


def test_export_records_the_configured_history_initialization() -> None:
    groups = dict(OBSERVATION.groups)
    groups["actor_obs"] = replace(groups["actor_obs"], history_initialization="zero_pad")
    metadata = local_contract_metadata(replace(OBSERVATION, groups=groups))
    assert metadata["holosoma_tracker_history_initialization"] == "zero"


def test_tracker_ppo_exports_the_contract_of_its_environment() -> None:
    env = SimpleNamespace(
        robot_config=holosoma_local.robot,
        action_scales=torch.tensor(configured_action_scales(holosoma_local.robot, holosoma_local_action)),
        action_manager=SimpleNamespace(cfg=holosoma_local_action),
        observation_manager=SimpleNamespace(cfg=OBSERVATION),
    )
    ppo: Any = SimpleNamespace(env=env, config=_config(), actor_obs_keys=_config().module_dict.actor.input_dim)
    assert TrackerPPO._export_metadata(ppo) == local_contract_metadata()
