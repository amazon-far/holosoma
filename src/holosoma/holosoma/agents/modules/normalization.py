"""Running observation normalization of the PPO and FastSAC learners."""

from __future__ import annotations

import torch
import torch.distributed as dist
from torch import nn


class EmpiricalNormalization(nn.Module):
    """Normalize mean and variance of values based on empirical values."""

    _keep_raw: torch.Tensor

    def __init__(
        self,
        shape: int | tuple[int, ...] | torch.Size,
        device: torch.device | str,
        eps: float = 1e-2,
        until: int | None = None,
        clip: float | None = None,
        passthrough_tail: int = 0,
    ) -> None:
        """Initialize EmpiricalNormalization module.

        Args:
            shape (int or tuple of int): Shape of input values except batch axis.
            eps (float): Small value for stability.
            until (int or None): If this arg is specified, the link learns input values until the sum of batch sizes
            exceeds it.
            clip (float or None): Clip the normalized values to ``+-clip``; the statistics see the unclipped input.
            passthrough_tail (int): Return the last ``passthrough_tail`` features as they are (their statistics are
            still tracked), e.g. categorical flags at the end of an observation.
        """
        super().__init__()
        self.eps = eps
        self.until = until
        self.device = device
        self.clip = clip
        self.register_buffer("_mean", torch.zeros(shape).unsqueeze(0).to(device))
        self.register_buffer("_var", torch.ones(shape).unsqueeze(0).to(device))
        self.register_buffer("_std", torch.ones(shape).unsqueeze(0).to(device))
        self.register_buffer("count", torch.tensor(0, dtype=torch.long).to(device))
        if passthrough_tail:
            features = int(self._mean.shape[-1])
            if not 0 < passthrough_tail <= features:
                raise ValueError(f"passthrough_tail must be in (0, {features}], got {passthrough_tail}")
            keep_raw = torch.zeros_like(self._mean, dtype=torch.bool)
            keep_raw[..., -passthrough_tail:] = True
            self.register_buffer("_keep_raw", keep_raw)
        self.passthrough_tail = passthrough_tail

    @property
    def mean(self) -> torch.Tensor:
        return self._mean.squeeze(0).clone()

    @property
    def std(self) -> torch.Tensor:
        return self._std.squeeze(0).clone()

    @torch.no_grad()
    def forward(self, x: torch.Tensor, center: bool = True, update: bool = True) -> torch.Tensor:
        if x.shape[1:] != self._mean.shape[1:]:
            raise ValueError(f"Expected input of shape (*,{self._mean.shape[1:]}), got {x.shape}")

        if self.training and update:
            self.update(x)
        if center:
            normalized = (x - self._mean) / (self._std + self.eps)
        else:
            normalized = x / (self._std + self.eps)
        if self.clip is not None:
            normalized = normalized.clamp(-self.clip, self.clip)
        if self.passthrough_tail:
            normalized = torch.where(self._keep_raw, x, normalized)
        return normalized

    @torch.jit.unused
    @torch.compiler.disable  # runs eagerly inside a compiled forward: some Triton versions fail on the fused update
    def update(self, x: torch.Tensor) -> None:
        if self.until is not None and self.count >= self.until:
            return

        if dist.is_available() and dist.is_initialized():
            # Calculate global batch size arithmetically
            local_batch_size = x.shape[0]
            world_size = dist.get_world_size()
            global_batch_size = world_size * local_batch_size

            # Calculate the stats
            x_shifted = x - self._mean
            local_sum_shifted = torch.sum(x_shifted, dim=0, keepdim=True)
            local_sum_sq_shifted = torch.sum(x_shifted.pow(2), dim=0, keepdim=True)

            # Sync the stats across all processes
            stats_to_sync = torch.cat([local_sum_shifted, local_sum_sq_shifted], dim=0)
            dist.all_reduce(stats_to_sync, op=dist.ReduceOp.SUM)
            global_sum_shifted, global_sum_sq_shifted = stats_to_sync

            # Calculate the mean and variance of the global batch. E[x^2] - E[x]^2 can round below 0 for a constant
            # feature; its square root would then be NaN.
            batch_mean_shifted = global_sum_shifted / global_batch_size
            batch_var = (global_sum_sq_shifted / global_batch_size - batch_mean_shifted.pow(2)).clamp_min(0.0)
            batch_mean = batch_mean_shifted + self._mean

        else:
            global_batch_size = x.shape[0]
            batch_mean = torch.mean(x, dim=0, keepdim=True)
            batch_var = torch.var(x, dim=0, keepdim=True, unbiased=False)

        new_count = self.count + global_batch_size

        # Update mean
        delta = batch_mean - self._mean
        self._mean.copy_(self._mean + delta * (global_batch_size / new_count))

        # Update variance
        delta2 = batch_mean - self._mean
        m_a = self._var * self.count
        m_b = batch_var * global_batch_size
        M2 = m_a + m_b + delta2.pow(2) * (self.count * global_batch_size / new_count)
        self._var.copy_((M2 / new_count).clamp_min(0.0))
        self._std.copy_(self._var.sqrt())
        self.count.copy_(new_count)

    @torch.jit.unused
    def inverse(self, y: torch.Tensor) -> torch.Tensor:
        return y * (self._std + self.eps) + self._mean


__all__ = ["EmpiricalNormalization"]
