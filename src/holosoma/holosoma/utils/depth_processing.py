"""Depth-frame preprocessing.

Matches ``holosoma_inference.depth.preprocess``, which ``test_delayed_depth`` checks.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from holosoma.config_types.depth import DepthProcessingConfig


def processed_shape(height: int, width: int, cfg: DepthProcessingConfig) -> tuple[int, int]:
    """Output ``(height, width)`` of :func:`resize_depth` for a ``height x width`` frame."""
    if cfg.resize is not None:
        return int(cfg.resize[0]), int(cfg.resize[1])
    out = (height - cfg.crop_top - cfg.crop_bottom, width - cfg.crop_left - cfg.crop_right)
    if min(out) <= 0:
        raise ValueError(f"Depth crop removes the whole {height}x{width} frame: {cfg}.")
    return out


def resize_depth(depth: torch.Tensor, cfg: DepthProcessingConfig) -> torch.Tensor:
    """Metric ``[N, H, W]`` depth to the cropped, resized, range-limited metric frame.

    Everything in :class:`DepthProcessingConfig` except the final normalization.
    """
    near, far = cfg.near, cfg.far
    fill = far if cfg.invalid_fill == "far" else near
    # A pixel with no reading is NaN, or zero or negative depth; clamping it would read as an
    # obstacle at the near plane, so it takes the fill instead.
    depth = torch.nan_to_num(depth, nan=fill, posinf=far, neginf=near)
    depth = torch.where(depth <= 0.0, torch.full_like(depth, fill), depth).clamp(near, far)
    height, width = depth.shape[-2:]
    processed_shape(height, width, cfg)  # validates the crop
    depth = depth[
        :,
        cfg.crop_top : height - cfg.crop_bottom,
        cfg.crop_left : width - cfg.crop_right,
    ]
    if cfg.resize is not None:
        depth = F.interpolate(
            depth.unsqueeze(1),
            size=(int(cfg.resize[0]), int(cfg.resize[1])),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        ).squeeze(1)
    return depth.clamp(near, far)


def normalize_depth(depth: torch.Tensor, cfg: DepthProcessingConfig) -> torch.Tensor:
    """Map metric depth to the network input range, ``near -> -0.5`` and ``far -> 0.5``."""
    return (depth - cfg.near) / (cfg.far - cfg.near) - 0.5


def preprocess_depth(depth: torch.Tensor, cfg: DepthProcessingConfig) -> torch.Tensor:
    """Metric ``[N, H, W]`` depth to the normalized network input."""
    return normalize_depth(resize_depth(depth, cfg), cfg)
