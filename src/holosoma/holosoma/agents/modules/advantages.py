"""Returns, advantages and PPO losses shared by the on-policy agents."""

from __future__ import annotations

from holosoma.utils.safe_torch_import import torch


def compute_gae_returns(
    last_values: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    rewards: torch.Tensor,
    gamma: float,
    lam: float,
) -> torch.Tensor:
    """GAE returns for a ``[num_steps, num_envs, 1]`` rollout; advantages are ``returns - values``."""
    advantage: torch.Tensor | float = 0.0
    returns = torch.zeros_like(values)
    num_steps = returns.shape[0]
    for step in reversed(range(num_steps)):
        next_values = last_values if step == num_steps - 1 else values[step + 1]
        next_is_not_terminal = 1.0 - dones[step].float()
        delta = rewards[step] + next_is_not_terminal * gamma * next_values - values[step]
        advantage = delta + next_is_not_terminal * gamma * lam * advantage
        returns[step] = advantage + values[step]
    return returns


def normalize_advantages(advantages: torch.Tensor, world_size: int | None = None) -> torch.Tensor:
    """Standardize advantages to zero mean and unit std.

    With ``world_size``, the statistics are pooled over all ranks with an all-reduce. Each rank
    must hold the same number of samples, as every rank's full rollout does.
    """
    if world_size is None:
        return (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    local_stats = torch.stack([advantages.mean(), (advantages**2).mean()])
    torch.distributed.all_reduce(local_stats, op=torch.distributed.ReduceOp.SUM)
    global_mean = local_stats[0] / world_size
    global_sq_mean = local_stats[1] / world_size
    global_std = torch.sqrt(global_sq_mean - global_mean**2 + 1e-8)
    return (advantages - global_mean) / global_std


def gae_returns_and_advantages(
    last_values: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    rewards: torch.Tensor,
    gamma: float,
    lam: float,
    world_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """GAE returns and normalized advantages; ``world_size`` is passed to :func:`normalize_advantages`."""
    returns = compute_gae_returns(last_values, values, dones, rewards, gamma, lam)
    return returns, normalize_advantages(returns - values, world_size)


def timeout_bootstrap(time_outs: torch.Tensor, final_values: torch.Tensor, gamma: float) -> torch.Tensor:
    """Reward bonus ``gamma * V(final_obs)`` for envs that timed out, else 0.

    ``final_values`` has shape ``[num_envs, 1]``; the result has shape ``[num_envs]``.
    """
    return torch.where(time_outs, gamma * torch.squeeze(final_values, 1), 0.0)


def clipped_surrogate_loss(
    actions_log_prob: torch.Tensor,
    old_actions_log_prob: torch.Tensor,
    advantages: torch.Tensor,
    clip_param: float,
) -> torch.Tensor:
    """Per-sample PPO clipped surrogate loss, shape ``[batch]``; callers reduce it."""
    ratio = torch.exp(actions_log_prob - torch.squeeze(old_actions_log_prob))
    surrogate = -torch.squeeze(advantages) * ratio
    surrogate_clipped = -torch.squeeze(advantages) * torch.clamp(ratio, 1.0 - clip_param, 1.0 + clip_param)
    return torch.max(surrogate, surrogate_clipped)


def clipped_value_loss(
    values: torch.Tensor, target_values: torch.Tensor, returns: torch.Tensor, clip_param: float
) -> torch.Tensor:
    """Mean PPO value loss, with the value update clipped to ``clip_param`` around ``target_values``."""
    value_clipped = target_values + (values - target_values).clamp(-clip_param, clip_param)
    value_losses = (values - returns).pow(2)
    value_losses_clipped = (value_clipped - returns).pow(2)
    return torch.max(value_losses, value_losses_clipped).mean()
