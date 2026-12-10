"""Running observation normalization of the tracker learners, with the variance kept non-negative.

``clamped_variance_update`` is the update of the core ``EmpiricalNormalization`` (PPO and FastSAC) with the batch and
running variances clamped at 0. Across ranks the batch variance is ``E[x^2] - E[x]^2``, which rounding can drive below
0 for a constant feature; its square root would then be NaN.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.distributed as dist

from holosoma.agents.ppo.ppo import EmpiricalNormalization


@torch.no_grad()
def clamped_variance_update(normalizer: Any, x: torch.Tensor) -> None:
    """Fold the batch ``x`` into ``normalizer``'s running mean and variance (``EmpiricalNormalization`` buffers)."""
    if normalizer.until is not None and normalizer.count >= normalizer.until:
        return

    if dist.is_available() and dist.is_initialized():
        local_batch_size = x.shape[0]
        world_size = dist.get_world_size()
        global_batch_size = world_size * local_batch_size

        x_shifted = x - normalizer._mean
        local_sum_shifted = torch.sum(x_shifted, dim=0, keepdim=True)
        local_sum_sq_shifted = torch.sum(x_shifted.pow(2), dim=0, keepdim=True)

        stats_to_sync = torch.cat([local_sum_shifted, local_sum_sq_shifted], dim=0)
        dist.all_reduce(stats_to_sync, op=dist.ReduceOp.SUM)
        global_sum_shifted, global_sum_sq_shifted = stats_to_sync

        batch_mean_shifted = global_sum_shifted / global_batch_size
        batch_var = (global_sum_sq_shifted / global_batch_size - batch_mean_shifted.pow(2)).clamp_min(0.0)
        batch_mean = batch_mean_shifted + normalizer._mean
    else:
        global_batch_size = x.shape[0]
        batch_mean = torch.mean(x, dim=0, keepdim=True)
        batch_var = torch.var(x, dim=0, keepdim=True, unbiased=False)

    new_count = normalizer.count + global_batch_size

    delta = batch_mean - normalizer._mean
    normalizer._mean.copy_(normalizer._mean + delta * (global_batch_size / new_count))

    delta2 = batch_mean - normalizer._mean
    m_a = normalizer._var * normalizer.count
    m_b = batch_var * global_batch_size
    m2 = m_a + m_b + delta2.pow(2) * (normalizer.count * global_batch_size / new_count)
    normalizer._var.copy_((m2 / new_count).clamp_min(0.0))
    normalizer._std.copy_(normalizer._var.sqrt())
    normalizer.count.copy_(new_count)


class ClampedEmpiricalNormalization(EmpiricalNormalization):
    """The core PPO ``EmpiricalNormalization`` with ``clamped_variance_update``."""

    @torch.jit.unused
    def update(self, x: torch.Tensor) -> None:
        clamped_variance_update(self, x)


__all__ = ["ClampedEmpiricalNormalization", "clamped_variance_update"]
