"""PPO policy and value wrappers of the tracker networks, and their observation normalizers."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import nn
from torch.distributions import Normal

from holosoma.agents.modules.ppo_modules import PPOActor, PPOCritic
from holosoma.config_types.algo import ModuleConfig
from holosoma_tracker import distributed


class TrackerActor(PPOActor):
    """Gaussian policy around a tracker network's actions, with a learned per-joint standard deviation.

    The standard deviation parameter is clamped in place to ``[min_noise_std, max_noise_std]`` before every policy
    evaluation. While the policy trains, ``request_aux_losses`` asks the next evaluation to also return the network's
    auxiliary losses, which ``take_aux_losses`` hands back.
    """

    def __init__(
        self,
        network: nn.Module,
        num_actions: int,
        *,
        init_noise_std: float,
        min_noise_std: float | None,
        max_noise_std: float | None,
    ) -> None:
        module = ModuleConfig(type=type(network).__name__, output_dim=[num_actions], min_noise_std=min_noise_std)
        super().__init__({}, module, num_actions, init_noise_std, {}, actor_module=network)
        self.max_noise_std = max_noise_std
        self._aux_requested = False
        self._aux_losses: dict[str, torch.Tensor] | None = None

    def _bounded_std(self) -> torch.Tensor:
        if self.min_noise_std is None and self.max_noise_std is None:
            return self.std
        with torch.no_grad():
            self.std.clamp_(min=self.min_noise_std, max=self.max_noise_std)
        return self.std

    def update_distribution(self, actor_obs: torch.Tensor) -> None:
        if self._aux_requested:
            self._aux_requested = False
            mean, self._aux_losses = self.actor_module.forward_with_aux(actor_obs)
        else:
            mean = self.actor_module(actor_obs)
        self.distribution = self._distribution(mean)

    def _distribution(self, mean: torch.Tensor) -> Normal:
        return Normal(mean, self._bounded_std().expand_as(mean))

    def act_inference(self, policy_state_dict: dict[str, torch.Tensor]) -> torch.Tensor:
        actions: torch.Tensor = self.actor_module(policy_state_dict["actor_obs"])
        return actions

    def request_aux_losses(self) -> None:
        self._aux_requested = True
        self._aux_losses = None

    def take_aux_losses(self) -> dict[str, torch.Tensor]:
        losses = self._aux_losses
        self._aux_requested = False
        self._aux_losses = None
        if losses is None:
            raise RuntimeError("auxiliary losses were requested but the policy was not evaluated")
        return losses

    def losses_with_aux(self, compute_losses: Callable[[], dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        """``compute_losses()`` with the auxiliary losses of the policy evaluation inside it added to ``actor_loss``,
        each logged as ``aux_<name>`` and their sum as ``aux_loss``."""
        self.request_aux_losses()
        losses = compute_losses()
        aux = self.take_aux_losses()
        aux_loss = torch.stack(list(aux.values())).sum()
        return {
            **{f"aux_{name}": value for name, value in aux.items()},
            "aux_loss": aux_loss,
            **losses,
            "actor_loss": losses["actor_loss"] + aux_loss,
        }


class TrackerCritic(PPOCritic):
    """Value function around a tracker critic network."""

    def __init__(self, network: nn.Module) -> None:
        super().__init__({}, ModuleConfig(type=type(network).__name__), {}, critic_module=network)


class PassThroughNormalizer(nn.Module):
    """Leaves observations unnormalized; the tracker actor reads raw observations."""

    def forward(self, observations: torch.Tensor, update: bool = True) -> torch.Tensor:
        return observations


class RunningMeanStd(nn.Module):
    """Running mean and variance normalizer clipped to +-``clip``.

    Statistics update only in training mode and when asked (the tracker updates them on every PPO minibatch, not
    during rollouts). Across ranks the means and variances are averaged after each iteration's learning step.
    """

    def __init__(self, shape: int, *, epsilon: float = 1e-5, clip: float = 5.0) -> None:
        super().__init__()
        self.epsilon = epsilon
        self.clip = clip
        self.register_buffer("running_mean", torch.zeros(shape, dtype=torch.float32))
        self.register_buffer("running_var", torch.ones(shape, dtype=torch.float32))
        self.register_buffer("count", torch.ones((), dtype=torch.float32))

    @torch.no_grad()
    def forward(self, observations: torch.Tensor, update: bool = True) -> torch.Tensor:
        if observations.shape[-1:] != self.running_mean.shape:
            raise ValueError(
                f"expected observations ending in {tuple(self.running_mean.shape)}, got {observations.shape}"
            )
        normalized = (observations - self.running_mean) / torch.sqrt(self.running_var + self.epsilon)
        normalized = normalized.clamp(-self.clip, self.clip)
        if self.training and update:
            self.update(observations)
        return normalized

    @torch.no_grad()
    def update(self, observations: torch.Tensor) -> None:
        observations = observations.reshape(-1, observations.shape[-1])
        batch_mean = observations.mean(dim=0)
        batch_var = observations.var(dim=0)
        batch_count = float(observations.shape[0])
        total = self.count + batch_count
        delta = batch_mean - self.running_mean
        new_mean = self.running_mean + delta * batch_count / total
        merged = (
            self.running_var * self.count + batch_var * batch_count + delta.square() * self.count * batch_count / total
        )
        self.running_mean.copy_(new_mean)
        self.running_var.copy_(merged / total)
        self.count.copy_(total)

    @torch.no_grad()
    def sync_across_ranks(self) -> None:
        """Average the means and the variances across ranks."""
        if not distributed.is_distributed():
            return
        packed = distributed.mean_across_ranks(torch.cat((self.running_mean, self.running_var)))
        features = self.running_mean.numel()
        self.running_mean.copy_(packed[:features])
        self.running_var.copy_(packed[features:])


__all__ = ["PassThroughNormalizer", "RunningMeanStd", "TrackerActor", "TrackerCritic"]
