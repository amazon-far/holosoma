"""State utilities for IsaacSim"""

import torch


def quat_wxyz_to_xyzw(quat: torch.Tensor) -> torch.Tensor:
    """Reorder ``[..., w, x, y, z]`` to ``[..., x, y, z, w]``."""
    return quat.roll(-1, dims=-1)


def quat_xyzw_to_wxyz(quat: torch.Tensor) -> torch.Tensor:
    """Reorder ``[..., x, y, z, w]`` to ``[..., w, x, y, z]``."""
    return quat.roll(1, dims=-1)


def fullstate_wxyz_to_xyzw(tensor_wxyz: torch.Tensor) -> torch.Tensor:
    """Convert quaternion from wxyz to xyzw format.

    Parameters
    ----------
    tensor_wxyz : torch.Tensor
        Tensor with quaternions in wxyz format at indices 3:7.
        Shape: [..., 13] where quaternion is at [..., 3:7]

    Returns
    -------
    torch.Tensor
        Tensor with quaternions converted to xyzw format.

    Examples
    --------
    >>> wxyz_state = torch.tensor([[1.0, 2.0, 3.0, 0.707, 0.0, 0.0, 0.707, 0.1, 0.2, 0.3, 0.01, 0.02, 0.03]])
    >>> xyzw_state = fullstate_wxyz_to_xyzw(wxyz_state)
    >>> # Quaternion at indices 3:7 is now [0.0, 0.0, 0.707, 0.707] (xyzw format)
    """
    converted = tensor_wxyz.clone()
    converted[..., 3:7] = quat_wxyz_to_xyzw(tensor_wxyz[..., 3:7])
    return converted
