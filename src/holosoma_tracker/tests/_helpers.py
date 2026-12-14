"""Helpers shared by the tracker tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from holosoma_tracker.agents.config import GlobalPPOConfig, TrackerPPOConfig
from holosoma_tracker.agents.global_ppo import GlobalPPO
from holosoma_tracker.config_values.experiment import holosoma_local
from holosoma_tracker.config_values.recipe import holosoma_local_action
from holosoma_tracker.export import configured_action_scales, export_tracker_onnx, tracker_contract_metadata
from holosoma_tracker.networks import local


def config_differences(left: Any, right: Any, path: str = "") -> list[str]:
    """Dotted paths at which two serialized configs differ (a key on one side only is one path)."""
    if isinstance(left, dict) and isinstance(right, dict):
        found: list[str] = []
        for key in sorted(set(left) | set(right)):
            child = f"{path}.{key}" if path else key
            if key not in left or key not in right:
                found.append(child)
            else:
                found.extend(config_differences(left[key], right[key], child))
        return found
    return [] if left == right else [path]


def bare_global_ppo(
    config: GlobalPPOConfig,
    modules: dict[str, nn.Module],
    learning_rates: tuple[float, float] | None = None,
) -> Any:
    """A ``GlobalPPO`` with the state its ``load`` reads and no environment: the ``actor``, ``critic``,
    ``actor_norm`` and ``critic_norm`` of ``modules`` and Adam optimizers at ``learning_rates`` (default: the
    config's)."""
    actor_lr, critic_lr = learning_rates or (config.actor_learning_rate, config.critic_learning_rate)
    ppo: Any = object.__new__(GlobalPPO)
    ppo.config = config
    ppo.device = "cpu"
    ppo.actor, ppo.critic = modules["actor"], modules["critic"]
    ppo.actor_obs_normalizer, ppo.critic_obs_normalizer = modules["actor_norm"], modules["critic_norm"]
    ppo.empirical_normalization = True
    ppo.actor_learning_rate, ppo.critic_learning_rate = actor_lr, critic_lr
    ppo.actor_optimizer = torch.optim.Adam(ppo.actor.parameters(), lr=actor_lr)
    ppo.critic_optimizer = torch.optim.Adam(ppo.critic.parameters(), lr=critic_lr)
    ppo.current_learning_iteration = 0
    return ppo


__all__ = ["bare_global_ppo", "config_differences"]


def local_contract_metadata(observation: Any = None) -> dict[str, str]:
    """The contract metadata of a Holosoma-Local export (``observation`` defaults to the preset's)."""
    config = holosoma_local.algo.config
    assert isinstance(config, TrackerPPOConfig)
    observation = observation or holosoma_local.observation
    assert observation is not None
    return tracker_contract_metadata(
        spec_name=config.export_spec,
        robot_preset=config.export_robot,
        robot=holosoma_local.robot,
        action=holosoma_local_action,
        observation=observation,
        actor_obs_keys=config.module_dict.actor.input_dim,
        action_scale=configured_action_scales(holosoma_local.robot, holosoma_local_action),
    )


def local_export(tmp_path: Path) -> Path:
    """``export_tracker_onnx`` of ``HolosomaLocalActor(OBS_DIM, 29)`` seeded with 0."""
    torch.manual_seed(0)
    actor = local.HolosomaLocalActor(local.OBS_DIM, 29).eval()
    path = tmp_path / "release.onnx"
    export_tracker_onnx(actor, path, local_contract_metadata(), observation_dim=local.OBS_DIM, action_dim=29)
    return path
