"""ONNX export of the Holosoma trackers with the release tracker contract.

An export carries the ``holosoma_tracker_*`` contract of ``holosoma_tracker.contract``: the checkpoint-
independent part from a deploy spec (``SPECS``) and the robot preset the policy trained on, and the policy's joint
order, gains, action scales, default pose and observation term names from its training config (the robot and the
joint action term's controller, scale and clip). ``build_contract`` checks the spec against that config, so the
deploy runtimes accept an export as it is.

Per-joint numbers are written as training used them. The default pose and the action scales lived in float32 tensors,
so they are written float32-rounded (``-0.312`` is written as ``-0.31200000643730164``). The gains are written as
configured: the plant file authors them, and the deploy runtimes apply them as given.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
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
from holosoma_tracker.contract import (
    ObservationGroup,
    ObservationTerm,
    TrackerContract,
    parse_tracker_contract,
    term_width,
)

OPSET_VERSION = 13

# Deploy specs: the checkpoint-independent part of a tracker contract (the tracker kind, the clip and history
# settings, and the observation layout as groups of term kinds). Each spec term stands for one observation term of the
# policy, in order; a term with ``parts`` splits it into consecutive contract terms named ``<name><suffix>``. All
# released trackers read the reference 0.2 s ahead: five frames at 25 Hz of a 50 Hz clip.
FUTURE_FRAMES_0P2S = [0, 2, 4, 6, 8]

_PROPRIOCEPTION = [
    {"kind": "projected_gravity"},
    {"kind": "base_ang_vel"},
    {"kind": "joint_pos"},
    {"kind": "joint_vel"},
    {"kind": "last_action"},
]

_COMMON: dict[str, Any] = {
    "anchor_body": "pelvis",
    "control_rate_hz": 50.0,
    "observation_clip": 100.0,
    "action_clip": 20.0,
    "reference_joint_velocity": "forward_difference",
}

# Holosoma-Local: 2267-D. The reference joint, joint-velocity and anchor-orientation targets drive the actor; the
# remaining target inputs are unused by the deployed full-body tracker and fixed. Its training filled the observation
# history with the first frame after each reset.
HOLOSOMA_LOCAL: dict[str, Any] = {
    "kind": "local",
    **_COMMON,
    "history_initialization": "repeat_first",
    "groups": [
        {"name": "actor_obs", "history_length": 9, "terms": _PROPRIOCEPTION},
        {
            "name": "actor_targets",
            "history_length": 1,
            "terms": [
                {"kind": "ref_joint_pos", "frames": FUTURE_FRAMES_0P2S},
                {"kind": "ref_joint_vel", "frames": FUTURE_FRAMES_0P2S},
                {"kind": "ref_anchor_ori_6d", "frames": FUTURE_FRAMES_0P2S},
                {"kind": "zeros", "dim": 240},
                {"kind": "zeros", "dim": 9},
                {"kind": "zeros", "dim": 12},
                {"kind": "zeros", "dim": 6},
                {"kind": "zeros", "dim": 720},
                {"kind": "zeros", "dim": 60},
                {"kind": "zeros", "dim": 60},
                {"kind": "constant", "value": [1.0, 0.0, 0.0]},
            ],
        },
    ],
}

# Holosoma-Global: 1501-D encoder-decoder tracker with the root linear velocity in its proprioception and the
# reference anchor translation in its targets. Its reference joint term holds the joint positions of every frame, then
# their velocities. The deployed tracker runs in its full-body mode: the sparse key-point poses (9 values for each of
# six key points and five frames) and their masks read zero, and the encoder select reads [1, 0], the dense encoder
# alone. Its training zero-filled the observation history after each reset.
HOLOSOMA_GLOBAL: dict[str, Any] = {
    "kind": "global",
    **_COMMON,
    "history_initialization": "zero",
    "tracking_modes": ["full_body", "five_point", "three_point", "two_point"],
    "groups": [
        {"name": "actor_obs", "history_length": 9, "terms": [*_PROPRIOCEPTION, {"kind": "base_lin_vel"}]},
        {
            "name": "actor_targets",
            "history_length": 1,
            "terms": [
                {
                    "parts": [
                        {"suffix": "_pos", "kind": "ref_joint_pos", "frames": FUTURE_FRAMES_0P2S},
                        {"suffix": "_vel", "kind": "ref_joint_vel", "frames": FUTURE_FRAMES_0P2S},
                    ]
                },
                {"kind": "ref_anchor_pos_delta", "frames": FUTURE_FRAMES_0P2S},
                {"kind": "ref_anchor_ori_6d", "frames": FUTURE_FRAMES_0P2S},
                {"kind": "zeros", "dim": 270},
                {"kind": "zeros", "dim": 30},
                {"kind": "constant", "value": [1.0, 0.0]},
            ],
        },
    ],
}

# Holosoma-Global with a pose-validity input: 1502-D, the 1501-D layout plus one trailing target that reads 1 while a
# world root pose is consumed and 0 without one. Its training dropped the root pose at random, so the same checkpoint
# tracks with a root pose source and without one.
HOLOSOMA_GLOBAL_POSE_VALIDITY: dict[str, Any] = {
    **HOLOSOMA_GLOBAL,
    "groups": [
        HOLOSOMA_GLOBAL["groups"][0],
        {
            **HOLOSOMA_GLOBAL["groups"][1],
            "terms": [*HOLOSOMA_GLOBAL["groups"][1]["terms"], {"kind": "pose_validity"}],
        },
    ],
}

SPECS: dict[str, dict[str, Any]] = {
    "holosoma-local": HOLOSOMA_LOCAL,
    "holosoma-global": HOLOSOMA_GLOBAL,
    "holosoma-global-pose-validity": HOLOSOMA_GLOBAL_POSE_VALIDITY,
}


def _json_list(metadata: Mapping[str, str], key: str) -> list[Any]:
    if key not in metadata:
        raise ValueError(f"Source checkpoint metadata is missing {key!r}")
    try:
        value = json.loads(metadata[key])
    except json.JSONDecodeError as exc:
        raise ValueError(f"Source checkpoint metadata {key!r} is not a JSON list") from exc
    if not isinstance(value, list):
        raise ValueError(f"Source checkpoint metadata {key!r} is not a JSON list")
    return value


def _same(a: float, b: float) -> bool:
    return math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=1e-9)


# Per observation group, the checkpoint's own terms the spec terms stand for: (name, scale).
_SourceTerms = dict[str, list[tuple[str, float]]]


def _build_groups(
    spec: Mapping[str, Any], names: Sequence[str], num_dofs: int
) -> tuple[tuple[ObservationGroup, ...], _SourceTerms]:
    spec_terms = [term for group in spec["groups"] for term in group["terms"]]
    if len(spec_terms) != len(names):
        raise ValueError(f"The spec has {len(spec_terms)} observation terms but the checkpoint names {len(names)}")
    groups = []
    sources: _SourceTerms = {}
    index = 0
    for group in spec["groups"]:
        terms = []
        sources[group["name"]] = []
        for term in group["terms"]:
            name, scale = names[index], float(term.get("scale", 1.0))
            sources[group["name"]].append((name, scale))
            for part in term.get("parts", [term]):
                value = tuple(float(v) for v in part.get("value", ()))
                frames = tuple(int(f) for f in part.get("frames", ()))
                dim = term_width(part["kind"], num_dofs=num_dofs, frames=frames, dim=len(value) or part.get("dim"))
                terms.append(
                    ObservationTerm(
                        name=name + part.get("suffix", ""),
                        kind=part["kind"],
                        dim=dim,
                        scale=scale,
                        frames=frames,
                        value=value,
                    )
                )
            index += 1
        groups.append(
            ObservationGroup(name=group["name"], history_length=int(group["history_length"]), terms=tuple(terms))
        )
    return tuple(groups), sources


def _check_training_config(raw: str, contract: TrackerContract, sources: _SourceTerms) -> None:
    """Compare the spec against the structure a serialized training config records."""
    try:
        config = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("Source checkpoint has an experiment_config that is not valid JSON") from exc
    observation = config.get("observation", {})
    groups = observation.get("groups", {})
    for group in contract.groups:
        recorded = groups.get(group.name)
        if not isinstance(recorded, dict):
            raise ValueError(f"The training config has no observation group {group.name!r}")
        if int(recorded.get("history_length", 1)) != group.history_length:
            raise ValueError(
                f"Group {group.name!r}: the spec history is {group.history_length}, "
                f"training used {recorded.get('history_length')}"
            )
        recorded_terms = recorded.get("terms", {})
        names = [name for name, _ in sources[group.name]]
        if sorted(recorded_terms) != names:
            raise ValueError(f"Group {group.name!r}: the training terms {sorted(recorded_terms)} differ from {names}")
        for name, scale in sources[group.name]:
            if not _same(recorded_terms[name].get("scale", 1.0), scale):
                raise ValueError(f"Term {name!r}: the spec scale {scale} differs from training")
            if recorded_terms[name].get("clip") is not None:
                raise ValueError(f"Term {name!r} was clipped per term in training, which the tracker does not do")
    if "clip_observations" in observation and not _same(observation["clip_observations"], contract.observation_clip):
        raise ValueError("The spec observation clip differs from training")
    robot = config.get("robot", {})
    defaults = robot.get("init_state", {}).get("default_joint_angles")
    if isinstance(defaults, dict):
        for name, value in zip(contract.dof_names, contract.default_joint_pos, strict=False):
            # Exports store the simulator's float32 defaults; training configs store the authored values.
            if name not in defaults or not math.isclose(float(defaults[name]), value, rel_tol=0.0, abs_tol=1e-6):
                raise ValueError(f"default_joint_pos for {name!r} differs from the training config's default pose")
    action_clip = robot.get("control", {}).get("action_clip_value")
    if action_clip is not None and not _same(action_clip, contract.action_clip):
        raise ValueError(f"The spec action clip {contract.action_clip} differs from training ({action_clip})")
    if "dof_names" in robot and tuple(robot["dof_names"]) != contract.dof_names:
        raise ValueError("The training config joint order differs from the checkpoint dof_names")


def _default_joint_pos(metadata: Mapping[str, str], dof_names: tuple[str, ...]) -> tuple[float, ...]:
    """The default joint positions in ``dof_names`` order.

    Exports write ``default_joint_pos`` in the simulator's ``joint_names`` order, while ``kp``, ``kd`` and
    ``action_scale`` follow ``dof_names``, the policy's action order; reorder by name.
    """
    values = [float(v) for v in _json_list(metadata, "default_joint_pos")]
    joint_names = [str(name) for name in _json_list(metadata, "joint_names")] if "joint_names" in metadata else None
    if joint_names is None:
        return tuple(values)
    if len(joint_names) != len(values) or sorted(joint_names) != sorted(dof_names):
        raise ValueError(
            "The checkpoint's joint_names are not a permutation of its dof_names, so default_joint_pos cannot be "
            "ordered by joint"
        )
    by_name = dict(zip(joint_names, values, strict=False))
    return tuple(by_name[name] for name in dof_names)


def build_contract(metadata: Mapping[str, str], spec: Mapping[str, Any]) -> TrackerContract:
    """The release contract for a checkpoint: the spec plus the checkpoint's per-joint values and names."""
    dof_names = tuple(str(name) for name in _json_list(metadata, "dof_names"))
    names = [str(name) for name in _json_list(metadata, "observation_names")]
    groups, sources = _build_groups(spec, names, len(dof_names))
    contract = TrackerContract(
        kind=spec["kind"],
        dof_names=dof_names,
        kp=tuple(float(v) for v in _json_list(metadata, "kp")),
        kd=tuple(float(v) for v in _json_list(metadata, "kd")),
        action_scale=tuple(float(v) for v in _json_list(metadata, "action_scale")),
        default_joint_pos=_default_joint_pos(metadata, dof_names),
        groups=groups,
        observation_clip=float(spec["observation_clip"]),
        action_clip=float(spec["action_clip"]),
        history_initialization=spec["history_initialization"],
        anchor_body=spec["anchor_body"],
        reference_joint_velocity=spec["reference_joint_velocity"],
        control_rate_hz=float(spec["control_rate_hz"]),
        tracking_modes=tuple(spec.get("tracking_modes", ())),
        robot=str(spec.get("robot", "")),
    )
    recorded_history = metadata.get("wbt_history_initialization")
    if recorded_history is not None and recorded_history.strip() != contract.history_initialization:
        raise ValueError(f"The checkpoint records history initialization {recorded_history!r}, the spec does not")
    recorded_anchor = metadata.get("anchor_body_name")
    if recorded_anchor is not None and recorded_anchor.strip() != contract.anchor_body:
        raise ValueError(f"The checkpoint records anchor body {recorded_anchor!r}, the spec does not")
    if "experiment_config" in metadata:
        _check_training_config(metadata["experiment_config"], contract, sources)
    return contract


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
    "SPECS",
    "build_contract",
    "configured_action_scales",
    "environment_contract_metadata",
    "export_tracker_onnx",
    "history_initialization",
    "joint_control_term",
    "tracker_contract_metadata",
]
