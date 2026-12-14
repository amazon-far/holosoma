"""ONNX export of the Holosoma trackers with the release tracker contract.

An export carries the ``holosoma_tracker_*`` contract of ``holosoma_tracker.contract``: the checkpoint-
independent part from a deploy spec (``SPECS``) and the robot preset the policy trained on, and the policy's joint
order, gains, action scales, default pose and observation term names from its training config (the robot and the
joint action term's controller, scale and clip). The export checks the spec against that config, so the deploy
runtimes accept an export as it is.

Per-joint numbers are written as training used them. The default pose and the action scales lived in float32 tensors,
so they are written float32-rounded (``-0.312`` is written as ``-0.31200000643730164``). The gains are written as
configured: the plant file authors them, and the deploy runtimes apply them as given.
"""

from __future__ import annotations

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
from holosoma_tracker.terms.observation import FUTURE_FRAMES

OPSET_VERSION = 13

# Deploy specs: the checkpoint-independent part of a tracker contract (the tracker kind, the clip and history
# settings, and the observation layout as groups of term kinds). Each spec term stands for one observation term of the
# policy, in order; a term with ``parts`` splits it into consecutive contract terms named ``<name><suffix>``. All
# released trackers read the reference 0.2 s ahead: five frames at 25 Hz of a 50 Hz clip.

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
                {"kind": "ref_joint_pos", "frames": list(FUTURE_FRAMES)},
                {"kind": "ref_joint_vel", "frames": list(FUTURE_FRAMES)},
                {"kind": "ref_anchor_ori_6d", "frames": list(FUTURE_FRAMES)},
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
                        {"suffix": "_pos", "kind": "ref_joint_pos", "frames": list(FUTURE_FRAMES)},
                        {"suffix": "_vel", "kind": "ref_joint_vel", "frames": list(FUTURE_FRAMES)},
                    ]
                },
                {"kind": "ref_anchor_pos_delta", "frames": list(FUTURE_FRAMES)},
                {"kind": "ref_anchor_ori_6d", "frames": list(FUTURE_FRAMES)},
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
    spec = SPECS[spec_name]
    term = joint_control_term(action)
    assert term.controller is not None
    kp, kd = term.controller.resolve_gains(robot)
    if len(action_scale) != len(robot.dof_names):
        raise ValueError(f"{len(action_scale)} action scales for {len(robot.dof_names)} joints")
    if term.clip is None or term.clip[0] != -term.clip[1] or not _same(term.clip[1], spec["action_clip"]):
        raise ValueError(f"The joint action clip {term.clip} is not the spec's +-{spec['action_clip']}")
    if not _same(observation.clip_observations, spec["observation_clip"]):
        raise ValueError("The spec observation clip differs from the observation config")
    names = [name for key in actor_obs_keys for name in sorted(observation.groups[key].terms)]
    groups, sources = _build_groups(spec, names, len(robot.dof_names))
    for group in groups:
        configured = observation.groups[group.name]
        if configured.history_length != group.history_length:
            raise ValueError(
                f"Group {group.name!r}: the spec history is {group.history_length}, the config's is "
                f"{configured.history_length}"
            )
        if sorted(configured.terms) != [name for name, _ in sources[group.name]]:
            raise ValueError(f"Group {group.name!r}: the config's terms {sorted(configured.terms)} are not the spec's")
        for name, scale in sources[group.name]:
            term_scale = configured.terms[name].scale
            if not isinstance(term_scale, (int, float)) or not _same(term_scale, scale):
                raise ValueError(f"Term {name!r}: the spec scale {scale} differs from the config's")
            if configured.terms[name].clip is not None:
                raise ValueError(f"Term {name!r} is clipped per term, which the tracker contract does not record")
    contract = TrackerContract(
        kind=spec["kind"],
        dof_names=tuple(robot.dof_names),
        kp=tuple(float(v) for v in kp),
        kd=tuple(float(v) for v in kd),
        action_scale=tuple(_float32(v) for v in action_scale),
        default_joint_pos=tuple(_float32(v) for v in robot.default_dof_positions().values()),
        groups=groups,
        observation_clip=float(spec["observation_clip"]),
        action_clip=float(spec["action_clip"]),
        history_initialization=history_initialization(observation, actor_obs_keys),
        anchor_body=spec["anchor_body"],
        reference_joint_velocity=spec["reference_joint_velocity"],
        control_rate_hz=float(spec["control_rate_hz"]),
        tracking_modes=tuple(spec.get("tracking_modes", ())),
        robot=robot_preset,
    )
    return contract.to_metadata()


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


def export_learner_onnx(
    learner: Any,
    onnx_file_path: str,
    metadata: dict[str, str],
    *,
    observation_dim: int,
    action_dim: int,
    device: str | torch.device = "cpu",
) -> None:
    """Export ``learner.actor_onnx_wrapper`` in evaluation mode with ``metadata``, upload it to the learner's logger,
    then restore training mode if the actor was training."""
    was_training = learner.actor.training
    learner._eval_mode()
    export_tracker_onnx(
        learner.actor_onnx_wrapper,
        onnx_file_path,
        metadata,
        observation_dim=observation_dim,
        action_dim=action_dim,
        device=device,
    )
    learner.logging_helper.save_to_wandb(onnx_file_path)
    if was_training:
        learner._train_mode()


__all__ = [
    "CONTRACT_HISTORY_INITIALIZATION",
    "OPSET_VERSION",
    "SPECS",
    "configured_action_scales",
    "environment_contract_metadata",
    "export_learner_onnx",
    "export_tracker_onnx",
    "history_initialization",
    "joint_control_term",
    "tracker_contract_metadata",
]
