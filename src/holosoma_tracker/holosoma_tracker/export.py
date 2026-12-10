"""ONNX export of the Holosoma trackers with the release tracker contract.

An export carries the ``holosoma_tracker_*`` contract of ``holosoma_tracker.contract``: the checkpoint-
independent part from a deploy spec (``holosoma_tracker.tools.tracker_specs``) and the robot preset the policy
trained on, and the policy's joint order, gains, action scales, default pose and observation term names from its
training config (the robot and the joint action term's controller, scale and clip). The contract builder checks the
spec against that config, so the deploy runtimes accept an export as it is.

Per-joint numbers are written as training used them. The default pose and the action scales lived in float32 tensors,
so they are written float32-rounded (``-0.312`` is written as ``-0.31200000643730164``). The gains are written as
configured: the plant file authors them, and the deploy runtimes apply them as given.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import torch
from torch import nn

from holosoma.config_types.action import ActionManagerCfg, ActionTermCfg
from holosoma.config_types.observation import ObservationManagerCfg
from holosoma.config_types.robot import RobotConfig
from holosoma.utils.robot_properties import resolve_dof_properties
from holosoma_tracker.contract import parse_tracker_contract
from holosoma_tracker.tools.restamp_tracker_onnx import build_contract
from holosoma_tracker.tools.tracker_specs import SPECS

OPSET_VERSION = 13


CONTRACT_HISTORY_INITIALIZATION = {"repeat_first_valid_obs": "repeat_first", "zero_pad": "zero"}
"""The tracker contract's name for each ``ObsGroupCfg.history_initialization``."""


def history_initialization(observation: ObservationManagerCfg, actor_obs_keys: Sequence[str]) -> str:
    """How the actor's history groups are filled after a reset, as the tracker contract names it; they must agree."""
    modes = {
        observation.groups[key].history_initialization
        for key in actor_obs_keys
        if observation.groups[key].history_length > 1
    }
    if len(modes) != 1:
        raise ValueError(f"The actor's history groups must share one history initialization, got {sorted(modes)}")
    return CONTRACT_HISTORY_INITIALIZATION[modes.pop()]


def _float32(value: float) -> float:
    return float(np.float32(value))


def joint_control_term(action: ActionManagerCfg) -> ActionTermCfg:
    """The action term with the joint controller: the term whose gains, scale and clip a tracker export records."""
    terms = [term for term in action.terms.values() if term.controller is not None]
    if len(terms) != 1:
        raise ValueError(f"A tracker export needs exactly one action term with a joint controller, got {len(terms)}")
    return terms[0]


def configured_action_scales(robot: RobotConfig, action: ActionManagerCfg) -> list[float]:
    """Per-joint action scales exactly as the joint action term computes them in training: ``scale * effort / kp``
    with float32 ``scale`` and ``kp`` when ``action_scales_by_effort_limit_over_p_gain``, else ``scale``."""
    term = joint_control_term(action)
    assert term.controller is not None
    names = robot.dof_names
    base = list(term.scale) if isinstance(term.scale, tuple) else [term.scale] * len(names)
    if not term.controller.action_scales_by_effort_limit_over_p_gain:
        return [_float32(value) for value in base]
    kp, _ = term.controller.resolve_gains(robot)
    efforts = resolve_dof_properties(robot).effort
    scales = []
    for name, scale, gain in zip(names, base, kp, strict=True):
        # The same expression as the action term, on its float32 scale and gain tensors.
        stiffness = torch.tensor(gain, dtype=torch.float32)
        value = torch.tensor(scale, dtype=torch.float32) * _float32(efforts[name]) / stiffness
        scales.append(0.0 if gain == 0.0 else float(value))
    return scales


def _default_joint_angles(robot: RobotConfig) -> dict[str, float]:
    """The default pose by joint name, in the order the robot config lists it (then the remaining joints)."""
    defaults = robot.default_dof_positions()
    listed = [name for name in robot.init_state.default_joint_positions if name in defaults]
    return {name: defaults[name] for name in [*listed, *(name for name in robot.dof_names if name not in listed)]}


def _training_config(
    robot: RobotConfig, action: ActionManagerCfg, observation: ObservationManagerCfg, keys: Sequence[str]
) -> dict[str, Any]:
    """The training config fields the contract builder checks the spec against."""
    groups = {
        key: {
            "history_length": observation.groups[key].history_length,
            "terms": {
                name: {"scale": term.scale, "clip": term.clip} for name, term in observation.groups[key].terms.items()
            },
        }
        for key in keys
    }
    clip = joint_control_term(action).clip
    if clip is None or clip[0] != -clip[1]:
        raise ValueError(f"A tracker export needs a symmetric action clip, got {clip}")
    return {
        "observation": {"clip_observations": observation.clip_observations, "groups": groups},
        "robot": {
            "dof_names": list(robot.dof_names),
            "control": {"action_clip_value": clip[1]},
            "init_state": {"default_joint_angles": _default_joint_angles(robot)},
        },
    }


def tracker_contract_metadata(
    *,
    spec_name: str,
    robot_preset: str,
    robot: RobotConfig,
    action: ActionManagerCfg,
    observation: ObservationManagerCfg,
    actor_obs_keys: Sequence[str],
    action_scale: Sequence[float],
) -> dict[str, str]:
    """The ONNX metadata of a tracker export: the release contract of ``spec_name`` for this policy.

    ``action_scale`` is the per-joint scale training applied (``configured_action_scales`` without an environment).
    """
    if spec_name not in SPECS:
        raise ValueError(f"Unknown tracker spec {spec_name!r}; expected one of {sorted(SPECS)}")
    controller = joint_control_term(action).controller
    assert controller is not None
    kp, kd = controller.resolve_gains(robot)
    if len(action_scale) != len(robot.dof_names):
        raise ValueError(f"{len(action_scale)} action scales for {len(robot.dof_names)} joints")
    names = [name for key in actor_obs_keys for name in sorted(observation.groups[key].terms)]
    policy = {
        "dof_names": json.dumps(list(robot.dof_names)),
        "kp": json.dumps(kp),
        "kd": json.dumps(kd),
        "action_scale": json.dumps([_float32(value) for value in action_scale]),
        "default_joint_pos": json.dumps([_float32(value) for value in robot.default_dof_positions().values()]),
        "observation_names": json.dumps(names),
        "experiment_config": json.dumps(_training_config(robot, action, observation, actor_obs_keys)),
    }
    spec = {
        **SPECS[spec_name],
        "robot": robot_preset,
        "history_initialization": history_initialization(observation, actor_obs_keys),
    }
    metadata: dict[str, str] = build_contract(policy, spec).to_metadata()
    return metadata


def environment_contract_metadata(
    env: Any, actor_obs_keys: Sequence[str], *, spec_name: str, robot_preset: str
) -> dict[str, str]:
    """``tracker_contract_metadata`` of the policy a training environment runs: its robot, action and observation
    configs and the per-joint action scales its action term applies."""
    robot = env.robot_config
    action = env.action_manager.cfg
    action_scales = getattr(env, "action_scales", None)
    if action_scales is None:
        scales = configured_action_scales(robot, action)
    else:
        scales = [float(value) for value in action_scales.detach().cpu().reshape(-1).tolist()]
    return tracker_contract_metadata(
        spec_name=spec_name,
        robot_preset=robot_preset,
        robot=robot,
        action=action,
        observation=env.observation_manager.cfg,
        actor_obs_keys=actor_obs_keys,
        action_scale=scales,
    )


def export_tracker_onnx(
    actor: Callable[[torch.Tensor], torch.Tensor] | nn.Module,
    path: str | Path,
    metadata: dict[str, str],
    *,
    observation_dim: int,
    action_dim: int,
    device: str | torch.device = "cpu",
) -> None:
    """Write ``actor`` (``obs`` -> ``actions``) to ``path`` with ``metadata`` (a tracker contract) as its only
    metadata; the contract is validated against the exported widths."""
    parse_tracker_contract(metadata, observation_dim=observation_dim, action_dim=action_dim)

    class _Actor(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.actor = actor

        def forward(self, obs: torch.Tensor) -> torch.Tensor:
            actions: torch.Tensor = self.actor(obs)
            return actions

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        _Actor(),
        torch.zeros(1, observation_dim, device=device),
        str(path),
        input_names=["obs"],
        output_names=["actions"],
        opset_version=OPSET_VERSION,
        dynamo=False,
    )
    model = onnx.load(str(path))
    del model.metadata_props[:]
    for key in sorted(metadata):
        model.metadata_props.append(onnx.StringStringEntryProto(key=key, value=metadata[key]))
    onnx.save(model, str(path))


__all__ = [
    "CONTRACT_HISTORY_INITIALIZATION",
    "OPSET_VERSION",
    "configured_action_scales",
    "environment_contract_metadata",
    "export_tracker_onnx",
    "history_initialization",
    "joint_control_term",
    "tracker_contract_metadata",
]
