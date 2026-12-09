"""Dependency-light conversion from Holosoma camera config to Isaac Lab spawn config."""

from __future__ import annotations

import math
from typing import Any

from loguru import logger

from holosoma.config_types.sensor import (
    ISAACSIM_FISHEYE_CONFIG_FIELDS,
    CameraSensorConfig,
)


def rendered_pinhole(cam: CameraSensorConfig) -> tuple[float, float, float, float]:
    """``(fx, fy, cx, cy)`` of the square-pixel pinhole RTX renders ``cam`` with (``isaacsim.non_square_pixels``)."""
    fx, fy, cx, cy = cam.pinhole_intrinsics()
    mode = cam.isaacsim.non_square_pixels
    if mode == "raise" and not math.isclose(fx, fy, rel_tol=1e-3):
        raise ValueError(
            f"Isaac Sim pinhole cameras render square pixels and need fx within 0.1% of fy, got fx={fx}, fy={fy}; "
            "pass the same value for both, or choose a focal length with isaacsim.non_square_pixels."
        )
    focal = {"raise": fy, "fy": fy, "fx": fx, "mean": math.sqrt(fx * fy)}[mode]
    return focal, focal, cx, cy


def camera_spawn_cfg_for(cam: CameraSensorConfig, sim_utils: Any) -> Any:
    """Build the configured native Isaac Lab pinhole or fisheye camera.

    ``sim_utils`` is injected by :mod:`sensor_setup` so this conversion remains importable for
    pure tests without loading Isaac Sim or requiring an AppLauncher.
    """
    isaacsim_cfg = cam.isaacsim
    lens_kwargs: dict[str, Any] = {
        "focal_length": isaacsim_cfg.focal_length,
        "f_stop": isaacsim_cfg.f_stop,
        "focus_distance": isaacsim_cfg.focus_distance,
        "clipping_range": (cam.near, cam.far),
    }

    projection_type = isaacsim_cfg.projection_type
    if projection_type != "pinhole":
        fisheye_cfg = isaacsim_cfg.fisheye
        fisheye_kwargs = {f"fisheye_{field}": getattr(fisheye_cfg, field) for field in ISAACSIM_FISHEYE_CONFIG_FIELDS}
        return sim_utils.FisheyeCameraCfg(
            projection_type=projection_type,
            **lens_kwargs,
            **fisheye_kwargs,
        )

    fx, fy, _, _ = cam.pinhole_intrinsics()
    # RTX renders square pixels from the horizontal aperture; it honours aperture offsets.
    focal, _, cx, cy = rendered_pinhole(cam)
    if (focal, focal) != (fx, fy):
        message = (
            f"Isaac Sim renders fx={fx}, fy={fy} with square pixels at {focal}: "
            f"horizontal scale {focal / fx - 1:+.1e}, vertical {focal / fy - 1:+.1e}."
        )
        if math.isclose(fx, fy, rel_tol=1e-3):
            logger.info(message)
        else:
            logger.warning(message)
    pixel_size = isaacsim_cfg.focal_length / focal
    # Offsets in aperture units: +x shifts the image left, +y shifts it down.
    horizontal_offset = ((cam.width - 1) / 2.0 - cx) * pixel_size
    vertical_offset = (cy - (cam.height - 1) / 2.0) * pixel_size
    if horizontal_offset != 0.0 or vertical_offset != 0.0:
        logger.info(
            f"Camera principal point ({cx}, {cy}) uses aperture offsets. Isaac Lab may warn that they are "
            "unsupported, but RTX applies them."
        )
    return sim_utils.PinholeCameraCfg(
        vertical_aperture=cam.height * pixel_size,
        horizontal_aperture=cam.width * pixel_size,
        horizontal_aperture_offset=horizontal_offset,
        vertical_aperture_offset=vertical_offset,
        **lens_kwargs,
    )
