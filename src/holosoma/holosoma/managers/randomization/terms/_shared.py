"""Small helpers shared by the randomization term modules (locomotion + objects)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from holosoma.utils.sampler import DistributionLike, TermSampler

# PhysX caps the number of unique materials per scene, so IsaacSim material DR fills a fixed bucket
# table and assigns each shape a bucket. 64 buckets keep the quantile staircase close to continuous.
_MATERIAL_NUM_BUCKETS = 64


def _ensure_env_ids_tensor(env: Any, env_ids: torch.Tensor | Sequence[int] | None) -> torch.Tensor:
    """Convert environment indices to a tensor on the correct device."""
    if env_ids is None:
        return torch.arange(env.num_envs, device=env.device, dtype=torch.long)
    if isinstance(env_ids, torch.Tensor):
        return env_ids.to(device=env.device, dtype=torch.long)
    return torch.as_tensor(list(env_ids), device=env.device, dtype=torch.long)


def draw_dof_state(
    sampler: TermSampler,
    idx: torch.Tensor,
    defaults: torch.Tensor,
    *,
    joint_pos_scale_range: DistributionLike,
    joint_pos_bias_range: DistributionLike,
    joint_vel_range: DistributionLike,
    randomize_dof_pos_bias: bool,
    key: tuple[int, ...] = (),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw ``(positions, velocities)`` around ``defaults`` (``[len(idx), n_dof]``) for environments ``idx``.

    Positions are ``defaults * scale + bias``; scale, bias and velocity draw on independent streams, keyed by
    ``key`` and the DOF index so different articulations draw independently.
    """
    n_dof = defaults.shape[-1]
    device = defaults.device
    dof_ids = torch.arange(n_dof)[None, :]  # [1, n_dof] -> [n_env, n_dof]; ints 0/1/2 = streams
    scale_factor = sampler.draw(joint_pos_scale_range, env_ids=idx, coords=(*key, 0, dof_ids), device=device)
    if randomize_dof_pos_bias:
        bias_offset = sampler.draw(joint_pos_bias_range, env_ids=idx, coords=(*key, 1, dof_ids), device=device)
    else:
        bias_offset = torch.zeros((idx.shape[0], n_dof), device=device)
    velocities = sampler.draw(joint_vel_range, env_ids=idx, coords=(*key, 2, dof_ids), device=device)
    return defaults * scale_factor + bias_offset, velocities
