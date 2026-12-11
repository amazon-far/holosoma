"""FastSAC for the Holosoma trackers.

The core FastSAC with the learner of the tracker's off-policy recipe (``exp:holosoma-local-fastsac``); the environment,
rewards, randomization, motion sampler and observations are those of the PPO recipe. Relative to the core FastSAC:

- the actor and critic observations are normalized by running statistics and clipped to ``+-obs_norm_clip``;
- rewards are scaled at loss time by the inverse running root mean square of the discounted return over all
  environments and ranks, so the categorical critic's fixed support covers the scaled returns;
- an exploration noise draw is held for a Zeta-distributed number of steps (at most ``zeta_max``) and redrawn when its
  episode ends;
- the learning rates warm up linearly for ``lr_warmup_steps`` iterations, then follow a cosine to ``lr_end_factor`` at
  ``lr_schedule_iterations`` (by default ``num_learning_iterations``);
- the tanh bound of a joint reaches its furthest position limit through the joint's action scale, as in the core,
  plus ``effort / kp`` on the hip (pitch, roll, yaw), knee and ankle-pitch joints with ``leg_torque_headroom``;
- the replay buffer stores every observation once, in ``replay_dtype``, without the reserved actor inputs
  (``holosoma_tracker.agents.replay``);
- every ``sampler_env_steps`` environment steps the environment does its end-of-iteration work
  (``TrackerManager.end_learning_iteration``), at the rate of the PPO recipe's 24-step iterations;
- timed-out transitions bootstrap from their terminal observations;
- checkpoints carry the return statistics and the motion sampler counters; exports carry the release tracker contract.

The environment is a ``TrackerManager`` in the configured frame order; see ``holosoma_tracker.envs.tracker_manager``.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Sequence
from typing import Any, cast

import torch
import torch.distributed as dist
from loguru import logger
from torch import nn

from holosoma.agents.fast_sac.fast_sac_agent import FastSACAgent, FastSACEnv
from holosoma.agents.fast_sac.fast_sac_utils import EmpiricalNormalization
from holosoma.config_types.algo import FastSACConfig
from holosoma.envs.policy_task import PolicyTask
from holosoma.utils.inference_helpers import get_action_scales_from_env
from holosoma_tracker.agents.config import TrackerFastSACConfig
from holosoma_tracker.agents.normalization import clamped_variance_update
from holosoma_tracker.agents.replay import CompactReplayBuffer, constant_actor_columns
from holosoma_tracker.envs.tracker_manager import TrackerManager
from holosoma_tracker.export import export_tracker_onnx, tracker_contract_metadata
from holosoma_tracker.hooks import warn_unless_prepared

LEG_HEADROOM_JOINTS = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch")
REPLAY_DTYPES = {"float16": torch.float16, "float32": torch.float32}


def tanh_bound(
    dof_names: Sequence[str],
    dof_pos_limits: torch.Tensor,
    default_positions: Sequence[float],
    action_scales: torch.Tensor,
    effort_limits: Sequence[float],
    stiffness: Sequence[float],
    leg_torque_headroom: bool,
) -> torch.Tensor:
    """Per-joint actor output at tanh = 1: the furthest position limit (``dof_pos_limits``, lower and upper per joint)
    from the default pose (plus ``effort / kp`` on the leg joints with ``leg_torque_headroom``), in units of the joint's
    action scale."""
    names = list(dof_names)
    limits = dof_pos_limits.detach().to(device="cpu", dtype=torch.float).reshape(len(names), 2)
    default = torch.tensor([float(value) for value in default_positions])
    reach = torch.maximum((limits[:, 0] - default).abs(), (limits[:, 1] - default).abs())
    if leg_torque_headroom:
        headroom = [
            float(effort) / float(gain) if any(joint in name for joint in LEG_HEADROOM_JOINTS) else 0.0
            for name, effort, gain in zip(names, effort_limits, stiffness, strict=True)
        ]
        reach = reach + torch.tensor(headroom, dtype=torch.float)
    scales = action_scales.detach().to(device="cpu", dtype=torch.float).reshape(-1)
    if scales.numel() != len(names) or not bool((scales > 0).all()):
        raise ValueError(f"the tanh bound needs {len(names)} positive action scales, got {scales.tolist()}")
    return reach / scales


def warmup_cosine(step: int, warmup_steps: int, total_steps: int, end_factor: float) -> float:
    """Learning-rate factor: linear from 0 to 1 over ``warmup_steps``, then a cosine to ``end_factor`` at
    ``total_steps``, constant afterwards."""
    if step < warmup_steps:
        return step / max(1, warmup_steps)
    if step >= total_steps:
        return end_factor
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return end_factor + (1.0 - end_factor) * 0.5 * (1.0 + math.cos(math.pi * progress))


class ClippedNormalization(EmpiricalNormalization):
    """The core running normalization with its output clipped to ``+-clip``; the statistics see the unclipped input."""

    def __init__(self, shape: int, device: torch.device | str, clip: float) -> None:
        super().__init__(shape=shape, device=device)
        self.clip = clip

    @torch.no_grad()
    def forward(self, x: torch.Tensor, center: bool = True, update: bool = True) -> torch.Tensor:
        return super().forward(x, center=center, update=update).clamp(-self.clip, self.clip)

    @torch.jit.unused
    @torch.compiler.disable
    def update(self, x: torch.Tensor) -> None:
        # Eager: compiled, the multi-GPU all-reduce of a concatenated intermediate fails on the first update.
        clamped_variance_update(self, x)


class ReturnScale(nn.Module):
    """Inverse running root mean square of the per-environment discounted return ``G = gamma * G + r`` (zeroed when
    an episode ends), over all environments and ranks: ``scale = 1 / (rms + eps)``."""

    returns: torch.Tensor
    mean_square: torch.Tensor
    count: torch.Tensor
    scale: torch.Tensor

    def __init__(self, num_envs: int, gamma: float, eps: float, device: torch.device | str) -> None:
        super().__init__()
        self.gamma, self.eps = gamma, eps
        self.register_buffer("returns", torch.zeros(num_envs, device=device), persistent=False)
        self.register_buffer("mean_square", torch.zeros((), device=device))
        self.register_buffer("count", torch.zeros((), dtype=torch.long, device=device))
        self.register_buffer("scale", torch.ones((), device=device))

    @torch.no_grad()
    def update(self, rewards: torch.Tensor, dones: torch.Tensor) -> None:
        self.returns.mul_(self.gamma).add_(torch.nan_to_num(rewards.float(), nan=0.0, posinf=0.0, neginf=0.0))
        stats = torch.stack([self.returns.square().sum(), self.returns.new_tensor(float(self.returns.numel()))])
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        count = self.count + stats[1].long()
        self.mean_square.copy_(((self.mean_square * self.count + stats[0]) / count.clamp_min(1)).clamp_min(0.0))
        self.count.copy_(count)
        self.scale.copy_(1.0 / (self.mean_square.sqrt() + self.eps))
        self.returns.mul_(1.0 - dones.float())


class HeldNoise:
    """Per-environment standard normal action noise, each draw held for ``N`` steps with ``P(N = k) ~ k^-mu`` on
    ``1..max_steps``."""

    def __init__(self, num_envs: int, num_actions: int, mu: float, max_steps: int, device: torch.device | str) -> None:
        weights = torch.arange(1, max_steps + 1, dtype=torch.float, device=device).pow(-mu)
        self.cdf = (weights / weights.sum()).cumsum(0)
        self.noise = torch.randn(num_envs, num_actions, device=device)
        self.steps_left = self._holds(num_envs)

    def _holds(self, count: int) -> torch.Tensor:
        draws = torch.searchsorted(self.cdf, torch.rand(count, device=self.cdf.device))
        return draws.clamp(max=self.cdf.numel() - 1) + 1

    def redraw(self, envs: torch.Tensor) -> None:
        envs = envs.bool()
        self.noise = torch.where(envs.unsqueeze(-1), torch.randn_like(self.noise), self.noise)
        self.steps_left = torch.where(envs, self._holds(envs.numel()), self.steps_left)

    def step(self) -> torch.Tensor:
        self.steps_left = self.steps_left - 1
        self.redraw(self.steps_left <= 0)
        return self.noise


def joint_stiffness(env: PolicyTask) -> list[float]:
    """PD stiffness per DOF (``dof_names`` order) as the joint controller's config gives it, before the action term
    stores it in float32."""
    for _, term in env.action_manager.iter_terms():
        controller = getattr(term, "controller", None)
        if controller is not None:
            stiffness, _ = controller.resolve_gains(env.robot_config)
            return [float(value) for value in stiffness]
    raise ValueError("the leg torque headroom needs a joint action term with a PD controller")


class TrackerFastSACEnv(FastSACEnv):
    """``FastSACEnv`` with the tracker's tanh bound, calling ``on_step(rewards, dones)`` after every step."""

    def __init__(
        self, env: PolicyTask, config: TrackerFastSACConfig, on_step: Callable[[torch.Tensor, torch.Tensor], None]
    ) -> None:
        self._config = config
        self._on_step = on_step
        super().__init__(env, config.actor_obs_keys, config.critic_obs_keys)

    def _compute_action_boundaries(self) -> torch.Tensor:
        env = self._env
        robot = env.robot_config
        if list(env.dof_names) != list(robot.dof_names):
            raise ValueError("the tanh bound needs the simulator DOFs in the robot config's dof_names order")
        bound = tanh_bound(
            robot.dof_names,
            env.dof_pos_limits,
            list(robot.default_dof_positions().values()),
            get_action_scales_from_env(env),
            env.torque_limits.tolist(),
            joint_stiffness(env) if self._config.leg_torque_headroom else [0.0] * len(robot.dof_names),
            self._config.leg_torque_headroom,
        )
        logger.info(f"FastSAC tanh bound (action units): {[round(value, 4) for value in bound.tolist()]}")
        return bound.to(self._env.device)

    def step(self, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        out = super().step(actions)
        self._on_step(out[1], out[2])
        return out


class TrackerFastSAC(FastSACAgent):
    """FastSAC with the tracker recipe's learner (module docstring)."""

    config: TrackerFastSACConfig

    def __init__(
        self,
        env: PolicyTask,
        config: FastSACConfig,
        device: str,
        log_dir: str,
        multi_gpu_cfg: dict[str, Any] | None = None,
    ) -> None:
        if not isinstance(config, TrackerFastSACConfig):
            # A config reloaded from a saved run is validated as the core FastSACConfig: keep its fields; the tracker
            # fields take their defaults.
            config = TrackerFastSACConfig(
                **{f.name: getattr(config, f.name) for f in dataclasses.fields(FastSACConfig)}
            )
        if config.replay_dtype not in REPLAY_DTYPES:
            raise ValueError(f"replay_dtype must be one of {sorted(REPLAY_DTYPES)}, got {config.replay_dtype!r}")
        if config.sampler_env_steps <= 0 or config.zeta_max < 1:
            raise ValueError("sampler_env_steps and zeta_max must be positive")
        if not isinstance(env, TrackerManager):
            raise TypeError(f"TrackerFastSAC trains a TrackerManager environment, got {type(env).__name__}")
        env.set_frame_order(config.frame_order)
        env.enable_terminal_observations()
        super().__init__(env, config, device, log_dir, multi_gpu_cfg)
        self.env = TrackerFastSACEnv(env, config, self._after_env_step)
        self._training = False

    def setup(self) -> None:  # type: ignore[override]
        config = self.config
        # The core builds a full-width replay buffer of buffer_size steps; build a one-step one and replace it below.
        self.config = TrackerFastSACConfig(**(dataclasses.asdict(config) | {"buffer_size": 1}))
        try:
            super().setup()
        finally:
            self.config = config
        critic_dim = sum(index["size"] for index in self.critic_obs_indices.values())
        if config.obs_normalization:
            self.obs_normalizer = ClippedNormalization(self.actor_obs_dim, self.device, config.obs_norm_clip)
            self.critic_obs_normalizer = ClippedNormalization(critic_dim, self.device, config.obs_norm_clip)
        columns, values, noise = constant_actor_columns(self.unwrapped_env.observation_manager, config.actor_obs_keys)
        self.rb = CompactReplayBuffer(
            n_env=self.env.num_envs,
            buffer_size=config.buffer_size,
            n_obs=self.actor_obs_dim,
            n_act=self.actor.n_act,
            n_critic_obs=critic_dim,
            constant_columns=columns,
            constant_values=values,
            constant_noise=noise,
            n_steps=config.num_steps,
            gamma=config.gamma,
            dtype=REPLAY_DTYPES[config.replay_dtype],
            device=self.device,
        )
        stored = sum(t.numel() * t.element_size() for t in (self.rb.observations, self.rb.critic_observations))
        logger.info(
            f"FastSAC replay: {config.buffer_size} steps x {self.env.num_envs} envs on this rank, "
            f"{config.buffer_size * self.env.num_envs * self.gpu_world_size} transitions over {self.gpu_world_size} "
            f"ranks; {config.replay_dtype} observations with {self.actor_obs_dim - columns.numel()} of "
            f"{self.actor_obs_dim} actor columns stored, {stored / 2**30:.2f} GiB"
        )
        self.return_scale = ReturnScale(self.env.num_envs, config.gamma, config.reward_norm_eps, self.device)
        self.held_noise = HeldNoise(self.env.num_envs, self.actor.n_act, config.zeta_mu, config.zeta_max, self.device)

        def explore(obs: torch.Tensor, dones: torch.Tensor | None = None, deterministic: bool = False) -> torch.Tensor:
            return self._explore(obs, deterministic)

        # A closure, so torch.compile of the policy keeps ``self``; the noise itself runs eagerly.
        self.policy = explore

    @torch.compiler.disable
    @torch.no_grad()
    def _explore(self, obs: torch.Tensor, deterministic: bool) -> torch.Tensor:
        action, mean, log_std = self.actor(obs)
        if deterministic:
            return action
        raw = mean + log_std.exp() * self.held_noise.step()
        if not self.actor.use_tanh:
            return raw
        return torch.tanh(raw) * self.actor.action_scale + self.actor.action_bias

    def _after_env_step(self, rewards: torch.Tensor, dones: torch.Tensor) -> None:
        if not self._training:
            return
        config = self.config
        self.return_scale.update(rewards, dones)
        self.held_noise.redraw(dones)
        horizon = config.lr_schedule_iterations or config.num_learning_iterations
        factor = warmup_cosine(self.global_step, config.lr_warmup_steps, horizon, config.lr_end_factor)
        for optimizer, learning_rate in (
            (self.actor_optimizer, config.actor_learning_rate),
            (self.q_optimizer, config.critic_learning_rate),
            (self.alpha_optimizer, config.alpha_learning_rate),
        ):
            for group in optimizer.param_groups:
                group["lr"] = learning_rate * factor
        steps = self.global_step + 1
        if steps % config.sampler_env_steps == 0:
            cast("TrackerManager", self.unwrapped_env).end_learning_iteration(steps // config.sampler_env_steps - 1)

    def _update_main(self, data: Any) -> Any:
        data["next"]["rewards"] = data["next"]["rewards"] * self.return_scale.scale
        return super()._update_main(data)

    def learn(self) -> None:  # type: ignore[override]
        warn_unless_prepared()
        self._training = True
        try:
            super().learn()
        finally:
            self._training = False

    def _checkpoint_metadata(self, iteration: int | None = None) -> dict[str, Any]:
        metadata = super()._checkpoint_metadata(iteration=iteration)
        metadata["return_scale_state"] = {
            "mean_square": float(self.return_scale.mean_square),
            "count": int(self.return_scale.count),
        }
        return metadata

    def load(self, ckpt_path: str | None) -> None:  # type: ignore[override]
        super().load(ckpt_path)
        if not ckpt_path:
            return
        state = torch.load(ckpt_path, map_location="cpu", weights_only=False).get("return_scale_state")
        if state is None:
            logger.warning("The checkpoint carries no return statistics; the reward scale starts from 1")
        else:
            self.return_scale.mean_square.fill_(float(state["mean_square"]))
            self.return_scale.count.fill_(int(state["count"]))
            self.return_scale.scale.copy_(1.0 / (self.return_scale.mean_square.sqrt() + self.return_scale.eps))
        completed = (int(self.global_step) + 1) // self.config.sampler_env_steps - 1
        cast("TrackerManager", self.unwrapped_env).resume_after_iteration(completed)
        logger.info(f"Resuming at global step {self.global_step}")

    def export(self, onnx_file_path: str) -> None:
        """Write the deterministic actor with its normalizer baked in (``obs`` -> ``actions``) as ONNX carrying the
        release tracker contract (see ``holosoma_tracker.export``)."""
        was_training = self.actor.training
        self._eval_mode()
        export_tracker_onnx(
            self.actor_onnx_wrapper,
            onnx_file_path,
            self._export_metadata(),
            observation_dim=self.actor_obs_dim,
            action_dim=self.actor.n_act,
        )
        self.logging_helper.save_to_wandb(onnx_file_path)
        if was_training:
            self.actor.train()
            self.obs_normalizer.train()

    def _export_metadata(self) -> dict[str, str]:
        env = self.unwrapped_env
        robot = env.robot_config
        scales = [float(value) for value in get_action_scales_from_env(env).detach().cpu().reshape(-1).tolist()]
        return tracker_contract_metadata(
            spec_name=self.config.export_spec,
            robot_preset=self.config.export_robot,
            robot=robot,
            action=env.action_manager.cfg,
            observation=env.observation_manager.cfg,
            actor_obs_keys=self.config.actor_obs_keys,
            action_scale=scales,
        )


__all__ = [
    "ClippedNormalization",
    "HeldNoise",
    "ReturnScale",
    "TrackerFastSAC",
    "TrackerFastSACEnv",
    "joint_stiffness",
    "tanh_bound",
    "warmup_cosine",
]
