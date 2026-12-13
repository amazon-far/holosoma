"""Reward terms for any policy task."""

from __future__ import annotations

from typing import TYPE_CHECKING

from holosoma.simulator.shared.dof_limits import soft_limits
from holosoma.utils.safe_torch_import import torch

if TYPE_CHECKING:
    from holosoma.envs.policy_task import PolicyTask


def penalty_action_rate(env: PolicyTask) -> torch.Tensor:
    """Penalize changes in actions between steps.

    Args:
        env: The environment instance

    Returns:
        Reward tensor [num_envs]
    """
    actions = env.action_manager.action
    prev_actions = env.action_manager.prev_action
    return torch.sum(torch.square(prev_actions - actions), dim=1)


def limits_dof_pos(env: PolicyTask, soft_dof_pos_limit: float = 0.95, max_excess: float | None = None) -> torch.Tensor:
    """Penalize joint positions too close to limits.

    Args:
        env: The environment instance
        soft_dof_pos_limit: Soft limit as fraction of hard limit
        max_excess: Cap of each joint's excess past its soft limit (rad), e.g. to bound the penalty when a physics
            blow-up drives a joint far past its limits; None leaves it uncapped

    Returns:
        Reward tensor [num_envs]
    """
    lower_soft_limit, upper_soft_limit = soft_limits(
        env.simulator.get_dof_limits_properties()[0], soft_dof_pos_limit
    ).unbind(1)

    out_of_limits = -(env.simulator.dof_pos - lower_soft_limit).clip(max=0.0)  # lower limit
    out_of_limits += (env.simulator.dof_pos - upper_soft_limit).clip(min=0.0)
    if max_excess is not None:
        out_of_limits = out_of_limits.clamp(max=float(max_excess))
    return torch.sum(out_of_limits, dim=1)
