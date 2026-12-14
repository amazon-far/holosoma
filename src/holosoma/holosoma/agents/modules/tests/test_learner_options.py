"""Learner building blocks' options: ``EmpiricalNormalization`` clip and pass-through tail, prebuilt PPO actor and
critic networks, and a replay buffer whose subclass allocates its own storage (no sim)."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from holosoma.agents.fast_sac.fast_sac_utils import SimpleReplayBuffer
from holosoma.agents.modules.normalization import EmpiricalNormalization
from holosoma.agents.modules.ppo_modules import PPOActor, PPOCritic
from holosoma.config_types.algo import ModuleConfig

pytestmark = pytest.mark.no_sim


def test_default_normalization_is_unclipped_and_has_the_core_buffers() -> None:
    normalizer = EmpiricalNormalization(shape=3, device="cpu")
    data = torch.randn(64, 3) * 50.0
    out = normalizer(data)
    torch.testing.assert_close(out, (data - normalizer._mean) / (normalizer._std + normalizer.eps))
    assert list(normalizer.state_dict()) == ["_mean", "_var", "_std", "count"]


def test_clip_bounds_the_output_but_not_the_statistics() -> None:
    normalizer = EmpiricalNormalization(shape=2, device="cpu", clip=1.0)
    batch = torch.tensor([[0.0, 0.0], [0.0, 10.0], [0.0, 20.0], [100.0, 30.0]])
    out = normalizer(batch)
    assert float(out.abs().max()) == 1.0
    torch.testing.assert_close(normalizer.mean, batch.mean(0))


def test_passthrough_tail_returns_its_features_raw_and_tracks_them() -> None:
    normalizer = EmpiricalNormalization(shape=5, device="cpu", passthrough_tail=2)
    data = torch.randn(64, 5) * 3.0 + 7.0
    out = normalizer(data)
    torch.testing.assert_close(out[:, -2:], data[:, -2:])
    reference = EmpiricalNormalization(shape=5, device="cpu")
    torch.testing.assert_close(out[:, :3], reference(data)[:, :3], rtol=0.0, atol=0.0)
    torch.testing.assert_close(normalizer.mean, reference.mean)
    assert list(normalizer.state_dict()) == ["_mean", "_var", "_std", "count", "_keep_raw"]
    with pytest.raises(ValueError, match="passthrough_tail"):
        EmpiricalNormalization(shape=5, device="cpu", passthrough_tail=6)


def test_ppo_actor_and_critic_take_prebuilt_networks() -> None:
    network = nn.Linear(4, 3)
    actor = PPOActor(
        {}, ModuleConfig(type="custom", output_dim=[3], min_noise_std=0.01), 3, 0.5, {}, actor_module=network
    )
    assert list(actor.state_dict()) == ["std", "actor_module.weight", "actor_module.bias"]
    critic = PPOCritic({}, ModuleConfig(type="custom"), {}, critic_module=nn.Linear(4, 1))
    assert list(critic.state_dict()) == ["critic_module.weight", "critic_module.bias"]


def test_replay_buffer_can_leave_its_storage_to_a_subclass() -> None:
    assert not hasattr(SimpleReplayBuffer(2, 5, 3, 1, 4, device="cpu", allocate=False), "observations")
