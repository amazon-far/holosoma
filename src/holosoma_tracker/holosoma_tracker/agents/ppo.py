"""PPO for the Holosoma trackers.

Differences from the core PPO, all part of the recipe the trackers were trained with:

- one AdamW optimizer over the actor and the critic, with one adaptive learning rate and one gradient-norm clip;
- the actor reads raw observations; the critic's observations are normalized by a running mean and variance
  (clipped to +-5) that updates on every PPO minibatch, stays frozen during rollouts and is averaged across ranks after
  each learning step; rollouts store raw critic observations;
- rollouts run with the networks in evaluation mode;
- advantages are standardized with the mean and unbiased variance of all ranks' samples, on one GPU as well;
- a timed-out transition bootstraps from the value of the state it timed out in;
- minibatches hold whole environment trajectories (environments are shuffled, not transitions);
- the policy standard deviation is clamped to ``[min_noise_std, max_noise_std]``;
- the actor's auxiliary losses (latent reconstruction) are added to the policy loss;
- non-finite gradients, parameters or optimizer state abort training at the end of the iteration;
- resuming from a checkpoint continues at the iteration after it, and checkpoints carry the motion sampler counters;
- ``frame_order`` selects the environment's control-frame order before the constructor's reset (``"tracker"`` in the
  Holosoma-Local preset).

The environment is a ``TrackerManager``; see ``holosoma_tracker.envs.tracker_manager``.
"""

from __future__ import annotations

import dataclasses
import os
from collections.abc import Iterator
from typing import Any, cast

import torch
import torch.distributed as dist
from loguru import logger
from torch import nn

from holosoma.agents.modules.advantages import compute_gae_returns
from holosoma.agents.ppo.ppo import PPO, Minibatch
from holosoma.config_types.algo import ModuleConfig, PPOConfig
from holosoma.envs.policy_task import PolicyTask
from holosoma_tracker import distributed
from holosoma_tracker.agents.config import TrackerPPOConfig
from holosoma_tracker.agents.modules import PassThroughNormalizer, RunningMeanStd, TrackerActor, TrackerCritic
from holosoma_tracker.envs.tracker_manager import FRAME_ORDERS, TrackerManager
from holosoma_tracker.export import environment_contract_metadata, export_tracker_onnx
from holosoma_tracker.hooks import warn_unless_prepared
from holosoma_tracker.networks.local import HolosomaLocalActor, HolosomaLocalCritic

ACTOR_NETWORKS = ("HolosomaLocal",)
CRITIC_NETWORKS = ("HolosomaLocalCritic",)
_MINIBATCH_KEYS = (
    "actor_obs",
    "critic_obs",
    "actions",
    "rewards",
    "dones",
    "values",
    "returns",
    "advantages",
    "actions_log_prob",
    "action_mean",
    "action_sigma",
)
_LOSS_NAMES = {"value_loss": "Value", "surrogate_loss": "Surrogate", "entropy_loss": "Entropy", "kl_mean": "KL"}


def build_actor_network(module: ModuleConfig, obs_dim: int, num_actions: int) -> nn.Module:
    layers = module.layer_config
    if module.type == "HolosomaLocal":
        return HolosomaLocalActor(
            obs_dim, num_actions, decoder_hidden=tuple(layers.hidden_dims), activation=layers.activation
        )
    raise ValueError(f"Unknown tracker actor type {module.type!r}; expected one of {ACTOR_NETWORKS}")


def build_critic_network(module: ModuleConfig, obs_dim: int) -> nn.Module:
    if module.type == "HolosomaLocalCritic":
        layers = module.layer_config
        return HolosomaLocalCritic(obs_dim, hidden=tuple(layers.hidden_dims), activation=layers.activation)
    raise ValueError(f"Unknown tracker critic type {module.type!r}; expected one of {CRITIC_NETWORKS}")


class TrackerPPO(PPO):
    """PPO with the tracker recipe's optimizer, normalization, rollout and update rules (module docstring)."""

    config: TrackerPPOConfig
    actor_learning_rate: float
    current_learning_iteration: int

    def __init__(
        self,
        env: PolicyTask,
        config: PPOConfig,
        log_dir: str,
        device: torch.device | str = "cpu",
        multi_gpu_cfg: dict[str, int] | None = None,
    ) -> None:
        if not isinstance(config, TrackerPPOConfig):
            # A core PPOConfig (a saved run reloads as TrackerPPOConfig, eval_utils): keep its PPOConfig fields; the
            # tracker-only fields (frame_order, export_*, allow_tf32, max_noise_std) take their defaults.
            config = TrackerPPOConfig(**{f.name: getattr(config, f.name) for f in dataclasses.fields(PPOConfig)})
        self._validate_config(config)
        # Before the constructor's reset, which already runs in the configured order.
        set_frame_order = getattr(env, "set_frame_order", None)
        if set_frame_order is None:
            raise TypeError(f"TrackerPPO trains a TrackerManager environment, got {type(env).__name__}")
        set_frame_order(config.frame_order)
        super().__init__(env, config, log_dir, device=device, multi_gpu_cfg=multi_gpu_cfg)

    @staticmethod
    def _validate_config(config: TrackerPPOConfig) -> None:
        problems = []
        for name in ("actor_optimizer", "critic_optimizer"):
            optimizer = getattr(config, name)
            if optimizer._target_ != "torch.optim.AdamW":
                problems.append(f"{name} must be torch.optim.AdamW (one optimizer trains actor and critic)")
        if config.actor_optimizer != config.critic_optimizer:
            problems.append("actor_optimizer and critic_optimizer must be equal")
        for actor_name, critic_name in (
            ("actor_learning_rate", "critic_learning_rate"),
            ("min_actor_learning_rate", "min_critic_learning_rate"),
            ("max_actor_learning_rate", "max_critic_learning_rate"),
        ):
            if getattr(config, actor_name) != getattr(config, critic_name):
                problems.append(f"{actor_name} must equal {critic_name}")
        if not config.empirical_normalization:
            problems.append("empirical_normalization must be True (it enables the critic's normalizer)")
        if config.use_symmetry:
            problems.append("use_symmetry is not supported")
        if config.frame_order not in FRAME_ORDERS:
            problems.append(f"frame_order must be one of {FRAME_ORDERS}")
        if problems:
            raise ValueError("TrackerPPO config: " + "; ".join(problems))

    # ------------------------------------------------------------------ setup

    def setup(self) -> None:  # type: ignore[override]
        super().setup()
        # Models are built (and synchronized) from the same stream on every rank; environment randomness continues
        # from each rank's own seed, the environment's: training.seed plus the rank.
        rank = int(getattr(self, "gpu_global_rank", 0)) if self.is_multi_gpu else 0
        torch.manual_seed(int(self.env.training_config.seed) + rank)

    def _setup_models_and_optimizer(self) -> None:
        actor_obs_dim = self._get_obs_dim(self.actor_obs_keys)
        critic_obs_dim = self._get_obs_dim(self.critic_obs_keys)
        actor_module = self.config.module_dict.actor
        self.actor = TrackerActor(
            build_actor_network(actor_module, actor_obs_dim, self.num_act),
            self.num_act,
            init_noise_std=self.config.init_noise_std,
            min_noise_std=actor_module.min_noise_std,
            max_noise_std=self.config.max_noise_std,
        ).to(self.device)
        self.critic = TrackerCritic(build_critic_network(self.config.module_dict.critic, critic_obs_dim)).to(
            self.device
        )
        self.actor_obs_normalizer = PassThroughNormalizer()
        self.critic_obs_normalizer = RunningMeanStd(critic_obs_dim).to(self.device)
        if self.is_multi_gpu:
            self._synchronize_model_weights()
        parameters = [*self.actor.parameters(), *self.critic.parameters()]
        self._trained_parameters = parameters
        optimizer = torch.optim.AdamW(
            parameters,
            lr=self.actor_learning_rate,
            weight_decay=self.config.actor_optimizer.weight_decay,
            fused=all(parameter.is_cuda for parameter in parameters),
        )
        self.actor_optimizer = optimizer
        self.critic_optimizer = optimizer
        self._nonfinite = torch.zeros(3, dtype=torch.int64, device=self.device)

    # ------------------------------------------------------------------ learning loop

    def learn(self) -> None:  # type: ignore[override]
        warn_unless_prepared()
        env = self._tracker_env()
        self._train_mode()
        obs_dict = env.reset_all()
        if self.config.init_at_random_ep_len:
            env.episode_length_buf = torch.randint_like(env.episode_length_buf, high=int(env.max_episode_length))
        obs_dict = {key: value.to(self.device) for key, value in obs_dict.items()}

        start = self.current_learning_iteration
        stop = start + self.config.num_learning_iterations
        self.logging_helper.num_learning_iterations = stop
        saved_iteration: int | None = None
        for iteration in range(start, stop):
            self.current_learning_iteration = iteration
            self._eval_mode()
            with self.logging_helper.record_collection_time():
                obs_dict = self._rollout_step(obs_dict)
            self._train_mode()
            with self.logging_helper.record_learn_time():
                loss_dict = self._training_step()
            env.end_learning_iteration(iteration)
            if self.is_main_process:
                self._post_epoch_logging(iteration, loss_dict)
            if iteration % self.config.save_interval == 0:
                self._write_checkpoint(iteration)
                saved_iteration = iteration
        if saved_iteration != self.current_learning_iteration:
            self._write_checkpoint(self.current_learning_iteration)

    def _tracker_env(self) -> TrackerManager:
        if not isinstance(self.env, TrackerManager):
            raise TypeError(f"TrackerPPO trains a TrackerManager environment, got {type(self.env).__name__}")
        return self.env

    def _write_checkpoint(self, iteration: int) -> None:
        error: Exception | None = None
        if self.is_main_process:
            try:
                self.save(os.path.join(self.log_dir, f"model_{iteration:05d}.pt"))
                self.export(onnx_file_path=os.path.join(self.log_dir, f"model_{iteration:05d}.onnx"))
            except Exception as caught:
                error = caught
        distributed.raise_collective_error(error, self.device, f"Checkpoint {iteration} write")

    # ------------------------------------------------------------------ rollout

    def _rollout_step(self, obs_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        with torch.inference_mode():
            for _ in range(self.config.num_steps_per_env):
                actor_obs = torch.cat([obs_dict[key] for key in self.actor_obs_keys], dim=1)
                critic_obs_raw = torch.cat([obs_dict[key] for key in self.critic_obs_keys], dim=1)
                critic_obs = self.critic_obs_normalizer(critic_obs_raw, update=False)
                actions = self.actor.act({"actor_obs": actor_obs})
                values = self.critic.evaluate({"critic_obs": critic_obs}).detach()

                obs_dict, rewards, dones, infos = self.env.step({"actions": actions})
                obs_dict = {key: value.to(self.device) for key, value in obs_dict.items()}
                rewards, dones = rewards.to(self.device), dones.to(self.device)
                time_outs = infos["time_outs"].to(device=self.device, dtype=rewards.dtype).view_as(rewards)
                bootstrap = self.config.gamma * time_outs * values.view_as(rewards)

                self.storage.add(
                    actor_obs=actor_obs,
                    critic_obs=critic_obs_raw,
                    actions=actions,
                    values=values,
                    actions_log_prob=self.actor.get_actions_log_prob(actions).detach().unsqueeze(1),
                    action_mean=self.actor.action_mean.detach(),
                    action_sigma=self.actor.action_std.detach(),
                    rewards=(rewards + bootstrap).view(-1, 1),
                    dones=dones.view(-1, 1),
                )
                self.actor.reset(dones)
                self.critic.reset(dones)
                if self.log_dir is not None:
                    self.logging_helper.update_episode_stats(rewards, dones, infos)

            last_critic_obs = torch.cat([obs_dict[key] for key in self.critic_obs_keys], dim=1)
            last_values = self.critic.evaluate(
                {"critic_obs": self.critic_obs_normalizer(last_critic_obs, update=False)}
            )
            returns, advantages = self._compute_returns_and_advantages(
                last_values.detach(), self.storage["values"], self.storage["dones"], self.storage["rewards"]
            )
            self.storage["returns"] = returns
            self.storage["advantages"] = advantages
        return obs_dict

    def _compute_returns_and_advantages(
        self,
        last_values: torch.Tensor,
        values: torch.Tensor,
        dones: torch.Tensor,
        rewards: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        returns = compute_gae_returns(last_values, values, dones, rewards, self.config.gamma, self.config.lam)
        return returns, self._normalize_advantages(returns - values)

    def _normalize_advantages(self, advantages: torch.Tensor) -> torch.Tensor:
        """Standardize with the mean and the unbiased variance of every rank's samples."""
        stats = torch.stack(
            [advantages.sum(), advantages.square().sum(), advantages.new_tensor(float(advantages.numel()))]
        )
        if self.is_multi_gpu:
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        count = stats[2]
        mean = stats[0] / count.clamp_min(1.0)
        variance = (stats[1] - count * mean.square()) / (count - 1.0).clamp_min(1.0)
        return (advantages - mean) / (variance.clamp_min(0.0).sqrt() + 1e-8)

    # ------------------------------------------------------------------ learning step

    def _environment_minibatches(self) -> Iterator[Minibatch]:
        num_envs = self.storage.num_envs
        if num_envs % self.config.num_mini_batches:
            raise ValueError(f"{num_envs} environments do not split into {self.config.num_mini_batches} minibatches")
        envs_per_batch = num_envs // self.config.num_mini_batches
        by_env = {key: self.storage[key].transpose(0, 1) for key in _MINIBATCH_KEYS}
        for _ in range(self.config.num_learning_epochs):
            order = torch.randperm(num_envs, device=self.storage.device)
            for start in range(0, num_envs, envs_per_batch):
                envs = order[start : start + envs_per_batch]
                yield cast(
                    "Minibatch", {key: value.index_select(0, envs).flatten(0, 1) for key, value in by_env.items()}
                )

    def _training_step(self) -> dict[str, float]:
        totals: dict[str, torch.Tensor] = {}
        updates = 0
        for minibatch in self._environment_minibatches():
            self._update_minibatch(minibatch, totals)
            updates += 1
        names = tuple(totals)
        means = (torch.stack([totals[name] for name in names]) / updates).tolist() if names else []
        self.critic_obs_normalizer.sync_across_ranks()
        self.storage.clear()
        self._raise_on_nonfinite()
        return {_LOSS_NAMES.get(name, name): float(value) for name, value in zip(names, means, strict=False)}

    def _update_minibatch(self, minibatch: Minibatch, totals: dict[str, torch.Tensor]) -> None:
        normalized = dict(minibatch)
        normalized["critic_obs"] = self.critic_obs_normalizer(minibatch["critic_obs"], update=True)
        losses = self._compute_ppo_loss(cast("Minibatch", normalized))
        if self.config.desired_kl is not None and self.config.schedule == "adaptive":  # type: ignore[redundant-expr]
            # The core PPO loss no longer steps the adaptive schedule; the update that applies the gradients does.
            self._update_learning_rate(losses["kl_mean"])
        self.actor_optimizer.zero_grad()
        (losses["actor_loss"] + losses["critic_loss"]).backward()
        if self.is_multi_gpu:
            self._reduce_parameters()
        grads = [parameter.grad for parameter in self._trained_parameters if parameter.grad is not None]
        self._nonfinite[0] += _nonfinite_tensors(grads)
        nn.utils.clip_grad_norm_(self._trained_parameters, self.config.max_grad_norm)
        self.actor_optimizer.step()
        self._nonfinite[1] += _nonfinite_tensors(self._trained_parameters)
        self._nonfinite[2] += _nonfinite_tensors(
            [value for state in self.actor_optimizer.state.values() for value in state.values()]
        )
        for name, value in losses.items():
            if name in ("actor_loss", "critic_loss"):
                continue
            detached = value.detach() if torch.is_tensor(value) else torch.as_tensor(value, device=self.device)
            totals[name] = detached.clone() if name not in totals else totals[name] + detached

    def _compute_ppo_loss(self, minibatch: Minibatch) -> dict[str, torch.Tensor]:
        actor = cast("TrackerActor", self.actor)
        actor.request_aux_losses()
        losses = super()._compute_ppo_loss(minibatch)
        aux = actor.take_aux_losses()
        for name, value in aux.items():
            losses["actor_loss"] = losses["actor_loss"] + value
            losses[f"aux_{name}"] = value
        return losses

    def _compute_kl_div(
        self,
        old_mu_batch: torch.Tensor,
        old_sigma_batch: torch.Tensor,
        mu_batch: torch.Tensor,
        sigma_batch: torch.Tensor,
    ) -> torch.Tensor:
        with torch.inference_mode():
            scale = torch.log(sigma_batch / old_sigma_batch + 1e-5) + old_sigma_batch.square() / (
                2.0 * sigma_batch.square()
            )
            kl = (scale - 0.5 + (old_mu_batch - mu_batch).square() / (2.0 * sigma_batch.square())).sum(-1).mean()
            if self.is_multi_gpu and self.config.frame_order == "tracker":
                # The KL is reduced with a rank weight: a fixed tensor layout and summation order.
                weight = kl.new_ones(())
                weighted = torch.stack([kl * weight, weight])
                dist.all_reduce(weighted, op=dist.ReduceOp.SUM)
                kl = weighted[0] / weighted[1].clamp_min(torch.finfo(weighted.dtype).tiny)
            elif self.is_multi_gpu:
                dist.all_reduce(kl, op=dist.ReduceOp.SUM)
                kl /= self.gpu_world_size
        return kl

    def _update_learning_rate(self, kl_mean: torch.Tensor) -> None:
        kl = float(kl_mean)
        learning_rate = self.actor_learning_rate
        if kl > self.config.desired_kl * 2.0:
            learning_rate = max(self.min_actor_learning_rate, learning_rate / 1.5)
        elif 0.0 < kl < self.config.desired_kl / 2.0:
            learning_rate = min(self.max_actor_learning_rate, learning_rate * 1.5)
        self.actor_learning_rate = learning_rate
        self.critic_learning_rate = learning_rate
        for group in self.actor_optimizer.param_groups:
            group["lr"] = learning_rate

    def _reduce_parameters(self) -> None:
        if self.config.frame_order == "tracker":
            self._reduce_parameters_bucketed()
            return
        with_grad = [parameter for parameter in self._trained_parameters if parameter.grad is not None]
        if not with_grad:
            return
        flat = torch.cat([parameter.grad.reshape(-1) for parameter in with_grad])
        dist.all_reduce(flat, op=dist.ReduceOp.SUM)
        flat /= self.gpu_world_size
        offset = 0
        for parameter in with_grad:
            count = parameter.numel()
            parameter.grad.copy_(flat[offset : offset + count].view_as(parameter.grad))
            offset += count

    def _reduce_parameters_bucketed(self) -> None:
        """Average the gradients across ranks in fixed buckets, so that every element is summed in the same order on any
        number of ranks.

        One buffer holds every gradient (zeros for a parameter without one), a has-gradient flag per parameter and
        three counter slots. The first update of a process reduces the whole buffer at once; every later update
        reduces the gradients in buckets of ``GRADIENT_BUCKET_BYTES``, filled from the last parameter backwards,
        then the flags and counters. Non-finite gradients are zeroed before the sum.
        """
        parameters = self._trained_parameters
        numels = [parameter.numel() for parameter in parameters]
        total, count = sum(numels), len(parameters)
        buffer = getattr(self, "_gradient_buffer", None)
        bucketed = buffer is not None
        if buffer is None:
            buffer = torch.empty(total + count + 3, device=parameters[0].device, dtype=parameters[0].dtype)
            self._gradient_buffer = buffer
            self._gradient_buckets = _gradient_buckets(numels, buffer.element_size())
        offsets = [0]
        for numel in numels[:-1]:
            offsets.append(offsets[-1] + numel)
        for index, parameter in enumerate(parameters):
            target = buffer[offsets[index] : offsets[index] + numels[index]]
            if parameter.grad is None:
                target.zero_()
            else:
                target.copy_(parameter.grad.reshape(-1))
            buffer[total + index] = float(parameter.grad is not None)
        gradients = buffer[:total]
        if bucketed:
            for begin, end in self._gradient_buckets:
                bucket = buffer[begin:end]
                bucket.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
                dist.all_reduce(bucket, op=dist.ReduceOp.SUM)
            buffer[total + count :] = 0.0
            dist.all_reduce(buffer[total:], op=dist.ReduceOp.SUM)
        else:
            buffer[total + count :] = 0.0
            gradients.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
            dist.all_reduce(buffer, op=dist.ReduceOp.SUM)
        gradients.div_(self.gpu_world_size)
        gradients.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
        for index, parameter in enumerate(parameters):
            if parameter.grad is None:
                if buffer[total + index] <= 0.0:
                    continue
                parameter.grad = torch.empty_like(parameter)
            parameter.grad.copy_(gradients[offsets[index] : offsets[index] + numels[index]].view_as(parameter))

    def _raise_on_nonfinite(self) -> None:
        counts = self._nonfinite.clone()
        self._nonfinite.zero_()
        if self.is_multi_gpu:
            dist.all_reduce(counts, op=dist.ReduceOp.SUM)
        gradients, parameters, optimizer_state = counts.tolist()
        if gradients or parameters or optimizer_state:
            raise FloatingPointError(
                f"Non-finite PPO state: {gradients} gradient, {parameters} parameter and {optimizer_state} "
                "optimizer-state tensors"
            )

    # ------------------------------------------------------------------ checkpoints

    def load(self, ckpt_path: str | None) -> dict[str, Any] | None:  # type: ignore[override]
        infos = super().load(ckpt_path)
        if ckpt_path is not None:
            # A checkpoint records whether its optimizer step was fused on the device it trained on.
            fused = all(parameter.is_cuda for parameter in self._trained_parameters)
            for group in self.actor_optimizer.param_groups:
                group["fused"] = fused
            completed = int(self.current_learning_iteration)
            self._tracker_env().resume_after_iteration(completed)
            self.current_learning_iteration = completed + 1
            logger.info(f"Resuming at iteration {self.current_learning_iteration}")
        return infos

    @property
    def actor_onnx_wrapper(self) -> nn.Module:
        class ActorWrapper(nn.Module):
            def __init__(self, actor: TrackerActor) -> None:
                super().__init__()
                self.actor = actor

            def forward(self, obs: torch.Tensor) -> torch.Tensor:
                return self.actor.act_inference({"actor_obs": obs})

        return ActorWrapper(cast("TrackerActor", self.actor))

    def export(self, onnx_file_path: str) -> None:
        """Write the actor (``obs`` -> ``actions``) as ONNX carrying the release tracker contract (see
        ``holosoma_tracker.export``), so the deploy runtimes load it as exported."""
        was_training = self.actor.training
        self._eval_mode()
        export_tracker_onnx(
            self.actor_onnx_wrapper,
            onnx_file_path,
            self._export_metadata(),
            observation_dim=self._get_obs_dim(self.actor_obs_keys),
            action_dim=self.num_act,
            device=self.device,
        )
        self.logging_helper.save_to_wandb(onnx_file_path)
        if was_training:
            self._train_mode()

    def _export_metadata(self) -> dict[str, str]:
        """The tracker contract of this policy: the configured deploy spec and robot preset, and the joint order,
        gains, action scales, default pose and observation terms it trains with."""
        return environment_contract_metadata(
            self.env, self.actor_obs_keys, spec_name=self.config.export_spec, robot_preset=self.config.export_robot
        )


GRADIENT_BUCKET_BYTES = 25 * 1024 * 1024
"""Gradient bucket size of the bucketed all-reduce (``frame_order="tracker"``)."""


def _gradient_buckets(numels: list[int], element_size: int) -> list[tuple[int, int]]:
    """Buffer ranges of the gradient buckets: whole parameters, grouped from the last one backwards until a bucket
    reaches ``GRADIENT_BUCKET_BYTES``."""
    offsets = [0]
    for numel in numels:
        offsets.append(offsets[-1] + numel)
    buckets: list[tuple[int, int]] = []
    stop, size = len(numels), 0
    for index in range(len(numels) - 1, -1, -1):
        size += numels[index] * element_size
        if size >= GRADIENT_BUCKET_BYTES or index == 0:
            buckets.append((offsets[index], offsets[stop]))
            stop, size = index, 0
    return buckets


def _nonfinite_tensors(tensors: list[torch.Tensor]) -> torch.Tensor:
    """Number of floating tensors holding a non-finite value, without a host sync."""
    floating = [tensor.detach() for tensor in tensors if torch.is_tensor(tensor) and tensor.is_floating_point()]
    if not floating:
        return torch.zeros((), dtype=torch.int64)
    norms = torch.stack([norm.reshape(()) for norm in torch._foreach_norm(floating, float("inf"))])
    return (~torch.isfinite(norms)).sum()


__all__ = ["ACTOR_NETWORKS", "CRITIC_NETWORKS", "TrackerPPO", "build_actor_network", "build_critic_network"]
