from __future__ import annotations

import dataclasses
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn
from torch.distributions import Normal, kl_divergence

from holosoma_tracker.agents.config import TrackerPPOConfig
from holosoma_tracker.agents.modules import RunningMeanStd, TrackerActor
from holosoma_tracker.agents.ppo import TrackerPPO, build_actor_network, build_critic_network
from holosoma_tracker.config_values.algo import holosoma_local_ppo
from holosoma_tracker.networks import local


def test_running_mean_std_merges_batches_with_a_unit_prior() -> None:
    normalizer = RunningMeanStd(2)
    normalizer.train()
    batch = torch.tensor([[1.0, 2.0], [3.0, 6.0], [5.0, 10.0]])
    normalizer(batch)
    n = 3.0
    mean = batch.mean(dim=0)
    var = batch.var(dim=0)
    total = 1.0 + n
    expected_mean = mean * n / total
    expected_var = (1.0 + var * n + mean.square() * n / total) / total
    torch.testing.assert_close(normalizer.running_mean, expected_mean)
    torch.testing.assert_close(normalizer.running_var, expected_var)
    assert float(normalizer.count) == total


def test_running_mean_std_is_frozen_in_eval_mode_and_clips() -> None:
    normalizer = RunningMeanStd(1)
    normalizer.eval()
    out = normalizer(torch.tensor([[100.0], [-100.0]]))
    torch.testing.assert_close(out, torch.tensor([[5.0], [-5.0]]))
    assert float(normalizer.count) == 1.0
    normalizer.train()
    normalizer(torch.tensor([[1.0], [2.0]]), update=False)
    assert float(normalizer.count) == 1.0


def _tracker_actor(min_std: float | None = 0.001, max_std: float | None = 0.5) -> TrackerActor:
    torch.manual_seed(0)
    network = local.HolosomaLocalActor(local.OBS_DIM, 29)
    return TrackerActor(network, 29, init_noise_std=1.0, min_noise_std=min_std, max_noise_std=max_std)


def test_tracker_actor_clamps_the_std_parameter_in_place() -> None:
    actor = _tracker_actor()
    actor.update_distribution(torch.zeros(2, local.OBS_DIM))
    assert torch.all(actor.std == 0.5)
    assert torch.all(actor.action_std == 0.5)
    with torch.no_grad():
        actor.std.fill_(1e-6)
    actor.update_distribution(torch.zeros(2, local.OBS_DIM))
    assert torch.all(actor.std == 0.001)
    unbounded = _tracker_actor(None, None)
    unbounded.update_distribution(torch.zeros(2, local.OBS_DIM))
    assert torch.all(unbounded.std == 1.0)


def test_tracker_actor_returns_the_requested_auxiliary_losses_once() -> None:
    actor = _tracker_actor()
    obs = torch.randn(3, local.OBS_DIM)
    actor.request_aux_losses()
    actor.update_distribution(obs)
    losses = actor.take_aux_losses()
    assert set(losses) == {"reconstruction"}
    with pytest.raises(RuntimeError, match="not evaluated"):
        actor.take_aux_losses()
    torch.testing.assert_close(actor.act_inference({"actor_obs": obs}), actor.actor_module(obs))


def test_kl_is_the_gaussian_kl_summed_over_actions() -> None:
    torch.manual_seed(0)
    old_mu, mu = torch.randn(16, 29), torch.randn(16, 29)
    old_sigma, sigma = torch.rand(16, 29) + 0.1, torch.rand(16, 29) + 0.1
    kl = TrackerPPO._compute_kl_div(
        SimpleNamespace(is_multi_gpu=False),  # type: ignore[arg-type]
        old_mu,
        old_sigma,
        mu,
        sigma,
    )
    expected = kl_divergence(Normal(old_mu, old_sigma), Normal(mu, sigma)).sum(-1).mean()
    torch.testing.assert_close(kl, expected, rtol=1e-3, atol=1e-3)


def test_learning_rate_adapts_both_networks_together() -> None:
    parameter = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.AdamW([parameter], lr=1e-3)
    ppo: Any = SimpleNamespace(
        actor_learning_rate=1e-3,
        critic_learning_rate=1e-3,
        min_actor_learning_rate=1e-5,
        max_actor_learning_rate=1e-2,
        min_critic_learning_rate=1e-5,
        max_critic_learning_rate=1e-2,
        actor_optimizer=optimizer,
        critic_optimizer=optimizer,
        config=SimpleNamespace(desired_kl=0.01),
    )
    TrackerPPO._update_learning_rate(ppo, torch.tensor(0.05))
    assert ppo.actor_learning_rate == ppo.critic_learning_rate == pytest.approx(1e-3 / 1.5)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(1e-3 / 1.5)
    TrackerPPO._update_learning_rate(ppo, torch.tensor(0.001))
    assert ppo.actor_learning_rate == pytest.approx(1e-3)
    TrackerPPO._update_learning_rate(ppo, torch.tensor(0.0))
    assert ppo.actor_learning_rate == pytest.approx(1e-3)


def test_preset_passes_the_config_checks_and_builds_its_networks() -> None:
    config = holosoma_local_ppo.config
    assert isinstance(config, TrackerPPOConfig)
    TrackerPPO._validate_config(config)
    actor = build_actor_network(config.module_dict.actor, local.OBS_DIM, 29)
    assert type(actor) is local.HolosomaLocalActor
    critic = build_critic_network(config.module_dict.critic, 640)
    assert isinstance(critic, local.HolosomaLocalCritic)


def test_config_checks_reject_split_optimizers() -> None:
    config = holosoma_local_ppo.config
    with pytest.raises(ValueError, match="critic_learning_rate"):
        TrackerPPO._validate_config(dataclasses.replace(config, critic_learning_rate=config.actor_learning_rate * 2))
    with pytest.raises(ValueError, match="empirical_normalization"):
        TrackerPPO._validate_config(dataclasses.replace(config, empirical_normalization=False))


def test_multi_gpu_reduce_zeroes_non_finite_gradient_elements(monkeypatch: pytest.MonkeyPatch) -> None:
    ppo: Any = object.__new__(TrackerPPO)
    ppo.actor, ppo.critic, ppo.gpu_world_size = nn.Linear(2, 1), nn.Linear(2, 1), 2
    ppo._trained_parameters = [*ppo.actor.parameters(), *ppo.critic.parameters()]
    for parameter in ppo._trained_parameters:
        parameter.grad = torch.full_like(parameter, 3.0)
    ppo.actor.weight.grad[0, 0] = float("nan")
    # The other rank contributes gradients of 1.
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda tensor, **_: tensor.add_(1.0))
    TrackerPPO._reduce_parameters(ppo)
    assert ppo.actor.weight.grad.tolist() == [[0.5, 2.0]]
    assert all(bool(torch.isfinite(parameter.grad).all()) for parameter in ppo._trained_parameters)
