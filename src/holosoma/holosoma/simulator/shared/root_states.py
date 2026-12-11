"""Root-state helpers shared by every backend's robot root writer."""

from __future__ import annotations

from holosoma.utils.safe_torch_import import torch

# Absolute tolerance under which two root poses count as equal. Used by every backend's fixed-base
# rule: a root write whose pose equals the current pose is a no-op.
ROOT_POSE_ATOL = 1e-5


def root_pose_changed(requested: torch.Tensor, current: torch.Tensor, atol: float = ROOT_POSE_ATOL) -> bool:
    """True when any row of two ``[n, 7]`` ``[pos, quat]`` tensors differs by more than ``atol``.

    ``q`` and ``-q`` are the same rotation, so a quaternion row matches when either sign agrees.
    Both tensors must use the same quaternion order. Empty inputs count as unchanged.
    """
    if requested.shape[0] == 0:
        return False
    pos_same = torch.all((requested[:, :3] - current[:, :3]).abs() <= atol, dim=1)
    quat, cur = requested[:, 3:7], current[:, 3:7]
    quat_same = torch.all((quat - cur).abs() <= atol, dim=1) | torch.all((quat + cur).abs() <= atol, dim=1)
    return not bool((pos_same & quat_same).all())
