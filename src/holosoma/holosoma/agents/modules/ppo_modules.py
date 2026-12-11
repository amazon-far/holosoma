from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from loguru import logger
from torch import nn
from torch.distributions import Normal

from holosoma.config_types.algo import ModuleConfig

from .modules import BaseModule


def _encode_input(
    module: BaseModule, obs: torch.Tensor, encoder_input_name: str, module_input_name: Sequence[str], label: str
) -> torch.Tensor:
    """Concatenate the encoded ``encoder_input_name`` slice of ``obs`` with its ``module_input_name`` slices."""
    if obs.shape[-1] != module.input_dim:
        raise ValueError(f"{label} Obs must be {module.input_dim}, got {obs.shape[-1]}")
    encoder_obs = obs[..., module.input_indices_dict[encoder_input_name]]
    if module.encoder is not None:
        encoder_obs = module.encoder(encoder_obs)
    state_obs = torch.cat([obs[..., module.input_indices_dict[name]] for name in module_input_name], -1)
    return torch.cat((encoder_obs, state_obs), dim=-1)


class PPOActor(nn.Module):
    def __init__(
        self,
        obs_dim_dict: dict[str, Any],
        module_config_dict: ModuleConfig,
        num_actions: int,
        init_noise_std: float,
        history_length: dict[str, int],
    ) -> None:
        super().__init__()

        module_config_dict = self._process_module_config(module_config_dict, num_actions)

        self.actor_module = BaseModule(obs_dim_dict, module_config_dict, history_length)

        self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        self.min_noise_std = module_config_dict.min_noise_std
        self.min_mean_noise_std = module_config_dict.min_mean_noise_std
        self.distribution: Normal | None = None
        # disable args validation for speedup
        Normal.set_default_validate_args(False)
        logger.info(f"Actor Module: {self.actor_module.module}")

    def _process_module_config(self, module_config_dict: ModuleConfig, num_actions: int) -> ModuleConfig:
        for idx, output_dim in enumerate(module_config_dict.output_dim):
            if output_dim == "robot_action_dim":
                module_config_dict.output_dim[idx] = num_actions
        return module_config_dict

    @property
    def actor(self) -> BaseModule:
        return self.actor_module

    def reset(self, dones: torch.Tensor | None = None) -> None:
        pass

    def forward(self) -> None:
        raise NotImplementedError

    @property
    def action_mean(self) -> torch.Tensor:
        assert self.distribution is not None
        return self.distribution.mean

    @property
    def action_std(self) -> torch.Tensor:
        assert self.distribution is not None
        return self.distribution.stddev

    @property
    def entropy(self) -> torch.Tensor:
        assert self.distribution is not None
        return self.distribution.entropy().sum(dim=-1)

    def update_distribution(self, actor_obs: torch.Tensor) -> None:
        mean = self.actor(actor_obs)
        if self.min_noise_std:
            clamped_std = torch.clamp(self.std, min=self.min_noise_std)
            self.distribution = Normal(mean, mean * 0.0 + clamped_std)
        elif self.min_mean_noise_std:
            current_mean = self.std.mean()
            if current_mean < self.min_mean_noise_std:
                scale_up = self.min_mean_noise_std / (current_mean + 1e-6)
                clamped_std = self.std * scale_up
            else:
                clamped_std = self.std
            self.distribution = Normal(mean, mean * 0.0 + clamped_std)
        else:
            self.distribution = Normal(mean, mean * 0.0 + self.std)

    def act(self, policy_state_dict: dict[str, torch.Tensor]) -> torch.Tensor:
        self.update_distribution(policy_state_dict["actor_obs"])
        assert self.distribution is not None
        return self.distribution.sample()

    def get_actions_log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        assert self.distribution is not None
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act_inference(self, policy_state_dict: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.actor(policy_state_dict["actor_obs"])


class PPOCritic(nn.Module):
    def __init__(
        self,
        obs_dim_dict: dict[str, Any],
        module_config_dict: ModuleConfig,
        history_length: dict[str, int],
    ) -> None:
        super().__init__()
        self.critic_module = BaseModule(obs_dim_dict, module_config_dict, history_length)
        logger.info(f"Critic Module: {self.critic_module.module}")

    @property
    def critic(self) -> BaseModule:
        return self.critic_module

    def reset(self, dones: torch.Tensor | None = None) -> None:
        pass

    def evaluate(self, policy_state_dict: dict[str, torch.Tensor]) -> torch.Tensor:
        critic_obs = policy_state_dict["critic_obs"]
        return self.critic(critic_obs)


class PPOActorEncoder(PPOActor):
    def __init__(
        self,
        obs_dim_dict: dict[str, Any],
        module_config_dict: ModuleConfig,
        num_actions: int,
        init_noise_std: float,
        history_length: dict[str, int],
    ) -> None:
        super().__init__(obs_dim_dict, module_config_dict, num_actions, init_noise_std, history_length)
        self.module_input_name = module_config_dict.layer_config.module_input_name
        self.encoder_input_name = module_config_dict.layer_config.encoder_input_name

    def _get_input(self, actor_obs: torch.Tensor) -> torch.Tensor:
        return _encode_input(self.actor_module, actor_obs, self.encoder_input_name, self.module_input_name, "Actor")

    def act(self, policy_state_dict: dict[str, torch.Tensor]) -> torch.Tensor:
        actor_obs = policy_state_dict["actor_obs"]
        input_actor = self._get_input(actor_obs)
        return super().act({"actor_obs": input_actor})

    def act_inference(self, policy_state_dict: dict[str, torch.Tensor]) -> torch.Tensor:
        actor_obs = policy_state_dict["actor_obs"]
        input_actor = self._get_input(actor_obs)
        return super().act_inference({"actor_obs": input_actor})


class PPOCriticEncoder(PPOCritic):
    def __init__(
        self,
        obs_dim_dict: dict[str, Any],
        module_config_dict: ModuleConfig,
        history_length: dict[str, int],
    ) -> None:
        super().__init__(obs_dim_dict, module_config_dict, history_length)
        self.module_input_name = module_config_dict.layer_config.module_input_name
        self.encoder_input_name = module_config_dict.layer_config.encoder_input_name

    def _get_input(self, critic_obs: torch.Tensor) -> torch.Tensor:
        return _encode_input(self.critic_module, critic_obs, self.encoder_input_name, self.module_input_name, "Critic")

    def evaluate(self, policy_state_dict: dict[str, torch.Tensor]) -> torch.Tensor:
        critic_obs = policy_state_dict["critic_obs"]
        input_critic = self._get_input(critic_obs)
        return super().evaluate({"critic_obs": input_critic})
