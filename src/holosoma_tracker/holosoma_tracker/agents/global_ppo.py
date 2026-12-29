"""PPO of Holosoma-Global.

The core PPO, with:

- the Holosoma-Global networks (``holosoma_tracker.networks.global_tracker``): the transformer actor of
  ``config.transformer`` with the action head of ``module_dict.actor.layer_config``, and the MLP critic of
  ``module_dict.critic.layer_config``;
- the actor's auxiliary losses (reference reconstruction, sparse-to-dense alignment) added to the policy loss;
- an actor observation normalizer that leaves the tracking-mode bits (and the pose-validity flag) at the end of the
  observation as they are;
- ``checkpoint_load_mode="warm_start"``, which starts a new run from a checkpoint (``GlobalPPOConfig``);
- a ``FloatingPointError`` naming the environments whose rollout observations are not finite, and one for a
  non-finite or non-positive action std, raised before actions are sampled from them;
- ONNX exports of the policy alone (the reference motion is not embedded) with the Holosoma tracker contract of the
  ``holosoma-global`` deploy spec (``holosoma-global-pose-validity`` with the pose-validity input).
"""

from __future__ import annotations

from functools import partial
from typing import Any, cast

import torch
from loguru import logger

from holosoma.agents.modules.normalization import EmpiricalNormalization
from holosoma.agents.modules.ppo_modules import PPOActor, PPOCritic
from holosoma.agents.ppo.ppo import PPO, Minibatch
from holosoma.config_types.algo import PPOConfig
from holosoma.envs.policy_task import PolicyTask
from holosoma_tracker.agents.config import GlobalPPOConfig
from holosoma_tracker.agents.modules import TrackerCritic
from holosoma_tracker.config_values.robot import ROBOT_PRESET
from holosoma_tracker.export import environment_contract_metadata, export_learner_onnx
from holosoma_tracker.finite_check import raise_if_non_finite
from holosoma_tracker.networks.global_tracker import HolosomaGlobalActor, HolosomaGlobalCritic, HolosomaGlobalPPOActor

ACTOR_NETWORK = "HolosomaGlobal"
CRITIC_NETWORK = "HolosomaGlobalCritic"
EXPORT_SPEC = "holosoma-global"
EXPORT_SPEC_POSE_VALIDITY = "holosoma-global-pose-validity"


def check_finite_observations(obs: torch.Tensor, group: str) -> None:
    """Raise a ``FloatingPointError`` naming the environments whose ``group`` observations are not finite."""
    raise_if_non_finite(
        obs,
        f"{group} observations",
        hint="the simulation produced NaN or inf states, usually a physics blow-up. Check the physics settings, the "
        "domain randomization ranges and the terrain.",
    )


def check_action_std(actor: Any) -> None:
    """Raise a ``FloatingPointError`` when the learned action std is not finite or not positive."""
    std = actor.std
    if bool((~torch.isfinite(std) | (std <= 0)).any()):
        raise FloatingPointError(
            f"The policy's action std is not finite or not positive (first values {std.flatten()[:8].tolist()}). Lower "
            "the learning rate, or check the rewards and observations for non-finite values."
        )


class RawTailNormalization(EmpiricalNormalization):
    """``EmpiricalNormalization`` that returns the last ``raw_tail`` features as they are; their statistics are still
    tracked."""

    _keep_raw: torch.Tensor

    def __init__(self, shape: int, device: torch.device | str, raw_tail: int) -> None:
        super().__init__(shape, device)
        if not 0 < raw_tail <= shape:
            raise ValueError(f"raw_tail must be in (0, {shape}], got {raw_tail}")
        keep_raw = torch.zeros_like(self._mean, dtype=torch.bool)
        keep_raw[..., -raw_tail:] = True
        self.register_buffer("_keep_raw", keep_raw)

    @torch.no_grad()
    def forward(self, x: torch.Tensor, center: bool = True, update: bool = True) -> torch.Tensor:
        return torch.where(self._keep_raw, x, super().forward(x, center=center, update=update))


class GlobalPPO(PPO):
    """The core PPO with the Holosoma-Global networks, auxiliary losses, warm starts and export (module docstring)."""

    config: GlobalPPOConfig

    def __init__(
        self,
        env: PolicyTask,
        config: PPOConfig,
        log_dir: str,
        device: torch.device | str = "cpu",
        multi_gpu_cfg: dict[str, int] | None = None,
    ) -> None:
        if not isinstance(config, GlobalPPOConfig):
            raise TypeError(f"GlobalPPO needs a GlobalPPOConfig, got {type(config).__name__}")
        if config.use_symmetry:
            raise ValueError("GlobalPPO does not support use_symmetry")
        modules = config.module_dict
        if (modules.actor.type, modules.critic.type) != (ACTOR_NETWORK, CRITIC_NETWORK):
            raise ValueError(f"GlobalPPO trains the {ACTOR_NETWORK} actor and the {CRITIC_NETWORK} critic")
        super().__init__(env, config, log_dir, device=device, multi_gpu_cfg=multi_gpu_cfg)

    def _build_actor_critic(self) -> tuple[PPOActor, PPOCritic]:
        actor_layers = self.config.module_dict.actor.layer_config
        critic_layers = self.config.module_dict.critic.layer_config
        network = HolosomaGlobalActor(
            self._get_obs_dim(self.actor_obs_keys),
            self.num_act,
            self.config.transformer,
            list(actor_layers.hidden_dims),
            actor_layers.activation,
        )
        actor = HolosomaGlobalPPOActor(network, self.num_act, init_noise_std=self.config.init_noise_std).to(self.device)
        critic = TrackerCritic(
            HolosomaGlobalCritic(
                self._get_obs_dim(self.critic_obs_keys), list(critic_layers.hidden_dims), critic_layers.activation
            )
        ).to(self.device)
        return actor, critic

    def _setup_models_and_optimizer(self) -> None:
        super()._setup_models_and_optimizer()
        if self.empirical_normalization:
            # The tracking-mode bits and the pose-validity flag are categorical.
            layout = cast("HolosomaGlobalActor", self.actor.actor_module).layout
            raw_tail = int(layout.mode_select_dim + layout.pose_validity_dim)
            obs_dim = self._get_obs_dim(self.actor_obs_keys)
            self.actor_obs_normalizer = RawTailNormalization(obs_dim, self.device, raw_tail)

    def _rollout_step(self, obs_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        check_action_std(self.actor)
        return super()._rollout_step(obs_dict)

    def _normalize_actor_obs(self, actor_obs: torch.Tensor, update: bool = True) -> torch.Tensor:
        if update:  # a rollout step's observations
            check_finite_observations(actor_obs, "actor")
        return super()._normalize_actor_obs(actor_obs, update=update)

    def _normalize_critic_obs(self, critic_obs: torch.Tensor, update: bool = True) -> torch.Tensor:
        if update:
            check_finite_observations(critic_obs, "critic")
        return super()._normalize_critic_obs(critic_obs, update=update)

    def _compute_ppo_loss(self, minibatch: Minibatch) -> dict[str, torch.Tensor]:
        return cast("HolosomaGlobalPPOActor", self.actor).losses_with_aux(partial(super()._compute_ppo_loss, minibatch))

    def load(self, ckpt_path: str | None) -> dict[str, Any] | None:  # type: ignore[override]
        if ckpt_path is None or self.config.checkpoint_load_mode == "resume":
            return super().load(ckpt_path)
        logger.info(f"Warm start from {ckpt_path}")
        loaded = torch.load(ckpt_path, map_location=self.device)
        self.actor.load_state_dict(loaded["actor_model_state_dict"])
        self.critic.load_state_dict(loaded["critic_model_state_dict"])
        for name, normalizer in (("actor", self.actor_obs_normalizer), ("critic", self.critic_obs_normalizer)):
            state = loaded.get(f"{name}_obs_normalizer_state_dict")
            if self.empirical_normalization and state is not None:
                normalizer.load_state_dict(state)
        if self.config.load_optimizer:
            self.actor_optimizer.load_state_dict(loaded["actor_optimizer_state_dict"])
            self.critic_optimizer.load_state_dict(loaded["critic_optimizer_state_dict"])
            # The optimizer moments carry over; this run trains at its configured learning rates.
            for group in self.actor_optimizer.param_groups:
                group["lr"] = self.actor_learning_rate
            for group in self.critic_optimizer.param_groups:
                group["lr"] = self.critic_learning_rate
            logger.info("Optimizer loaded from checkpoint")
        logger.info(f"Warm start from iteration {loaded['iter']}; iterations restart at 0")
        self.current_learning_iteration = 0
        return cast("dict[str, Any] | None", loaded.get("infos"))

    def export(self, onnx_file_path: str) -> None:
        """Write the policy (``obs`` -> ``actions``, observation normalizer included) as ONNX carrying the
        ``holosoma-global`` tracker contract, so the deploy runtimes load it as exported."""
        spec = EXPORT_SPEC_POSE_VALIDITY if self.config.transformer.pose_validity_input else EXPORT_SPEC
        export_learner_onnx(
            self,
            onnx_file_path,
            environment_contract_metadata(self.env, self.actor_obs_keys, spec_name=spec, robot_preset=ROBOT_PRESET),
            observation_dim=self._get_obs_dim(self.actor_obs_keys),
            action_dim=self.num_act,
            device=self.device,
        )


__all__ = [
    "ACTOR_NETWORK",
    "CRITIC_NETWORK",
    "GlobalPPO",
    "RawTailNormalization",
    "check_action_std",
    "check_finite_observations",
]
