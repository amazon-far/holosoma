"""Dependency-light conversion from Holosoma camera config to Isaac Lab spawn config."""

from __future__ import annotations

import math
from typing import Any

from holosoma.config_types.sensor import (
    ISAACSIM_FISHEYE_CONFIG_FIELDS,
    CameraSensorConfig,
)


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

    fx, fy, cx, cy = cam.pinhole_intrinsics()
    # RTX renders square pixels from the horizontal aperture; it honours aperture offsets.
    if not math.isclose(fx, fy, rel_tol=1e-4):
        raise ValueError(f"Isaac Sim pinhole cameras need fx == fy (square pixels), got fx={fx}, fy={fy}.")
    pixel_size = isaacsim_cfg.focal_length / fx
    return sim_utils.PinholeCameraCfg(
        vertical_aperture=cam.height * pixel_size,
        horizontal_aperture=cam.width * pixel_size,
        # Offsets in aperture units: +x shifts the image left, +y shifts it down.
        horizontal_aperture_offset=((cam.width - 1) / 2.0 - cx) * pixel_size,
        vertical_aperture_offset=(cy - (cam.height - 1) / 2.0) * pixel_size,
        **lens_kwargs,
    )
