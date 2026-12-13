"""Helpers shared by the tracker tests."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from holosoma_tracker.agents.config import GlobalPPOConfig
from holosoma_tracker.agents.global_ppo import GlobalPPO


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
