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
  non-finite (or, unclamped, non-positive) action std, instead of a CUDA device-side assert when sampling actions;
- ONNX exports of the policy alone (the reference motion is not embedded) with the Holosoma tracker contract of the
  ``holosoma-global`` deploy spec (``holosoma-global-pose-validity`` with the pose-validity input).
"""

from __future__ import annotations

import dataclasses
from typing import Any, cast

import torch
from loguru import logger
from torch import nn

from holosoma.agents.ppo.ppo import PPO, Minibatch
from holosoma.config_types.algo import PPOConfig
from holosoma.envs.policy_task import PolicyTask
from holosoma.utils.helpers import instantiate
from holosoma_tracker.agents.config import GlobalPPOConfig
from holosoma_tracker.agents.modules import TrackerCritic
from holosoma_tracker.agents.normalization import ClampedEmpiricalNormalization
from holosoma_tracker.export import environment_contract_metadata, export_tracker_onnx
from holosoma_tracker.networks.global_tracker import HolosomaGlobalActor, HolosomaGlobalCritic, HolosomaGlobalPPOActor
from holosoma_tracker.robots.scenes import ROBOT_PRESET

ACTOR_NETWORK = "HolosomaGlobal"
CRITIC_NETWORK = "HolosomaGlobalCritic"
EXPORT_SPEC = "holosoma-global"
EXPORT_SPEC_POSE_VALIDITY = "holosoma-global-pose-validity"
EXPORT_ROBOT = ROBOT_PRESET


class PassthroughTailNormalization(ClampedEmpiricalNormalization):
    """``ClampedEmpiricalNormalization`` returning its last ``passthrough_tail`` features unnormalized (still
    tracked)."""

    _keep_raw: torch.Tensor

    def __init__(self, shape: int, device: torch.device | str, passthrough_tail: int) -> None:
        super().__init__(shape=shape, device=device)
        if not 0 < passthrough_tail <= shape:
            raise ValueError(f"passthrough_tail must be in (0, {shape}], got {passthrough_tail}")
        keep_raw = torch.zeros((1, shape), dtype=torch.bool, device=device)
        keep_raw[..., -passthrough_tail:] = True
        self.register_buffer("_keep_raw", keep_raw)

    @torch.no_grad()
    def forward(self, x: torch.Tensor, center: bool = True, update: bool = True) -> torch.Tensor:
        return torch.where(self._keep_raw, x, super().forward(x, center=center, update=update))


_MANAGER_STATE_KEYS = {"command": "command_manager", "randomization": "randomization_manager"}
"""Checkpoint ``env_state`` keys of the command and randomization terms' state, by environment manager attribute."""


def manager_term_states(env: Any) -> dict[str, dict[str, Any]]:
    """The non-empty ``state_dict()`` of the environment's class-based command and randomization terms, by term name.

    Holosoma-Global's motion command keeps its sampler counters there and the Super Odometry randomization its
    cross-fade position; the core task checkpoints only the curriculum.
    """
    states: dict[str, dict[str, Any]] = {}
    for key, attribute in _MANAGER_STATE_KEYS.items():
        manager = getattr(env, attribute, None)
        if manager is None:
            continue
        term_states: dict[str, Any] = {}
        for stage in ("setup_terms", "reset_terms", "step_terms"):
            for name in getattr(manager.cfg, stage, {}) or {}:
                term = manager.get_state(name)
                state_dict = getattr(term, "state_dict", None)
                if name not in term_states and callable(state_dict) and (state := state_dict()):
                    term_states[name] = state
        if term_states:
            states[key] = term_states
    return states


def load_manager_term_states(env: Any, env_state: dict[str, Any]) -> None:
    """Restore the term states ``manager_term_states`` saved; a state for a term the environment lacks is ignored."""
    for key, attribute in _MANAGER_STATE_KEYS.items():
        manager = getattr(env, attribute, None)
        for name, state in (env_state.get(key) or {}).items():
            term = None if manager is None else manager.get_state(name)
            if term is None or not callable(getattr(term, "load_state_dict", None)):
                logger.warning(f"Checkpoint has {key} state for unknown term '{name}'; ignoring it.")
                continue
            term.load_state_dict(state)


def check_finite_observations(obs: torch.Tensor, group: str) -> None:
    """Raise a ``FloatingPointError`` naming the environments whose ``group`` observations are not finite."""
    finite = torch.isfinite(obs).all(dim=1)
    if bool(finite.all()):
        return
    env_ids = torch.nonzero(~finite).flatten()
    shown = env_ids[:10].tolist()
    more = "" if env_ids.numel() <= len(shown) else f" (and {env_ids.numel() - len(shown)} more)"
    raise FloatingPointError(
        f"Non-finite {group} observations in envs {shown}{more}: the simulation produced NaN or inf states, usually "
        "a physics blow-up. Check the physics settings, the domain randomization ranges and the terrain."
    )


def check_action_std(actor: Any, min_noise_std: float | None) -> None:
    """Raise a ``FloatingPointError`` when the learned action std is not finite, or not positive and unclamped."""
    std = getattr(actor, "std", None)
    if not isinstance(std, torch.Tensor):
        return
    with torch.no_grad():
        bad = ~torch.isfinite(std) if min_noise_std else ~torch.isfinite(std) | (std <= 0)
        if not bool(bad.any()):
            return
        values = std.detach().flatten()[:8].tolist()
    raise FloatingPointError(
        f"The policy's action std is not finite or not positive (first values {values}). Clamp it with "
        "--algo.config.module-dict.actor.min-noise-std, lower the learning rate, or check the rewards and "
        "observations for non-finite values."
    )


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
            # A core PPOConfig (a saved run reloads as GlobalPPOConfig, eval_utils): keep its PPOConfig fields; the
            # Global-only fields (transformer, checkpoint_load_mode) take their defaults.
            config = GlobalPPOConfig(**{f.name: getattr(config, f.name) for f in dataclasses.fields(PPOConfig)})
        if config.use_symmetry:
            raise ValueError("GlobalPPO does not support use_symmetry")
        modules = config.module_dict
        if (modules.actor.type, modules.critic.type) != (ACTOR_NETWORK, CRITIC_NETWORK):
            raise ValueError(f"GlobalPPO trains the {ACTOR_NETWORK} actor and the {CRITIC_NETWORK} critic")
        super().__init__(env, config, log_dir, device=device, multi_gpu_cfg=multi_gpu_cfg)

    def _setup_models_and_optimizer(self) -> None:
        actor_obs_dim = self._get_obs_dim(self.actor_obs_keys)
        critic_obs_dim = self._get_obs_dim(self.critic_obs_keys)
        actor_layers = self.config.module_dict.actor.layer_config
        critic_layers = self.config.module_dict.critic.layer_config
        network = HolosomaGlobalActor(
            actor_obs_dim,
            self.num_act,
            self.config.transformer,
            list(actor_layers.hidden_dims),
            actor_layers.activation,
        )
        self.actor = HolosomaGlobalPPOActor(network, self.num_act, init_noise_std=self.config.init_noise_std).to(
            self.device
        )
        self.critic = TrackerCritic(
            HolosomaGlobalCritic(critic_obs_dim, list(critic_layers.hidden_dims), critic_layers.activation)
        ).to(self.device)
        if self.empirical_normalization:
            # The tracking-mode bits and the pose-validity flag are categorical.
            categorical = network.layout.mode_select_dim + network.layout.pose_validity_dim
            self.actor_obs_normalizer: nn.Module = PassthroughTailNormalization(actor_obs_dim, self.device, categorical)
            self.critic_obs_normalizer: nn.Module = ClampedEmpiricalNormalization(
                shape=critic_obs_dim, device=self.device
            )
        else:
            self.actor_obs_normalizer = nn.Identity()
            self.critic_obs_normalizer = nn.Identity()
        if self.is_multi_gpu:
            self._synchronize_model_weights()
        self.actor_optimizer = instantiate(
            self.config.actor_optimizer, params=self.actor.parameters(), lr=self.actor_learning_rate
        )
        self.critic_optimizer = instantiate(
            self.config.critic_optimizer, params=self.critic.parameters(), lr=self.critic_learning_rate
        )

    def _rollout_step(self, obs_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        check_action_std(self.actor, getattr(self.actor, "min_noise_std", None))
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
        actor = cast("HolosomaGlobalPPOActor", self.actor)
        actor.request_aux_losses()
        losses = super()._compute_ppo_loss(minibatch)
        aux = actor.take_aux_losses()
        aux_loss = torch.stack(list(aux.values())).sum()
        return {
            **{f"aux_{name}": value for name, value in aux.items()},
            "aux_loss": aux_loss,
            **losses,
            "actor_loss": losses["actor_loss"] + aux_loss,
        }

    def _collect_env_state(self) -> dict[str, Any]:
        return {**super()._collect_env_state(), **manager_term_states(self._unwrap_env())}

    def _restore_env_state(self, env_state: dict[str, Any] | None) -> None:
        if not env_state:
            return
        load_manager_term_states(self._unwrap_env(), env_state)
        super()._restore_env_state({key: value for key, value in env_state.items() if key not in _MANAGER_STATE_KEYS})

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
        was_training = self.actor.training
        self._eval_mode()
        spec = EXPORT_SPEC_POSE_VALIDITY if self.config.transformer.pose_validity_input else EXPORT_SPEC
        metadata = environment_contract_metadata(
            self.env, self.actor_obs_keys, spec_name=spec, robot_preset=EXPORT_ROBOT
        )
        export_tracker_onnx(
            self.actor_onnx_wrapper,
            onnx_file_path,
            metadata,
            observation_dim=self._get_obs_dim(self.actor_obs_keys),
            action_dim=self.num_act,
            device=self.device,
        )
        self.logging_helper.save_to_wandb(onnx_file_path)
        if was_training:
            self._train_mode()


__all__ = [
    "ACTOR_NETWORK",
    "CRITIC_NETWORK",
    "GlobalPPO",
    "PassthroughTailNormalization",
    "check_action_std",
    "check_finite_observations",
]
