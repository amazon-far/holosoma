"""Learner building blocks' options: ``EmpiricalNormalization`` clip and prebuilt PPO actor and critic networks (no
sim)."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from holosoma.agents.modules.normalization import EmpiricalNormalization
from holosoma.agents.modules.ppo_modules import PPOActor, PPOCritic
from holosoma.config_types.algo import ModuleConfig

pytestmark = pytest.mark.no_sim


def test_clip_bounds_the_output_but_not_the_statistics() -> None:
    normalizer = EmpiricalNormalization(shape=2, device="cpu", clip=1.0)
    batch = torch.tensor([[0.0, 0.0], [0.0, 10.0], [0.0, 20.0], [100.0, 30.0]])
    out = normalizer(batch)
    assert float(out.abs().max()) == 1.0
    torch.testing.assert_close(normalizer.mean, batch.mean(0))


def test_ppo_actor_and_critic_take_prebuilt_networks() -> None:
    network = nn.Linear(4, 3)
    actor = PPOActor(
        {}, ModuleConfig(type="custom", output_dim=[3], min_noise_std=0.01), 3, 0.5, {}, actor_module=network
    )
    assert list(actor.state_dict()) == ["std", "actor_module.weight", "actor_module.bias"]
    critic = PPOCritic({}, ModuleConfig(type="custom"), {}, critic_module=nn.Linear(4, 1))
    assert list(critic.state_dict()) == ["critic_module.weight", "critic_module.bias"]
