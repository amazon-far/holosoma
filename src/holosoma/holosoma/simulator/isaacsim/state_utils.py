"""State utilities for IsaacSim"""

import torch


def quat_wxyz_to_xyzw(quat: torch.Tensor) -> torch.Tensor:
    """Reorder ``[..., w, x, y, z]`` to ``[..., x, y, z, w]``."""
    return quat.roll(-1, dims=-1)


def quat_xyzw_to_wxyz(quat: torch.Tensor) -> torch.Tensor:
    """Reorder ``[..., x, y, z, w]`` to ``[..., w, x, y, z]``."""
    return quat.roll(1, dims=-1)


def fullstate_wxyz_to_xyzw(tensor_wxyz: torch.Tensor) -> torch.Tensor:
    """Convert the quaternion in a 13-component root state to XYZW."""
    converted = tensor_wxyz.clone()
    converted[..., 3:7] = quat_wxyz_to_xyzw(tensor_wxyz[..., 3:7])
    return converted


def fullstate_xyzw_to_wxyz(states: torch.Tensor) -> torch.Tensor:
    """Convert the quaternion in a 13-component root state to WXYZ."""
    converted = states.clone()
    converted[..., 3:7] = quat_xyzw_to_wxyz(states[..., 3:7])
    return converted
