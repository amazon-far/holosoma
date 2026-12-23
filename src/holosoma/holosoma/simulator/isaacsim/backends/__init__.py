"""Isaac Sim 5 and 6 adapters for their corresponding Isaac Lab interfaces.

Keep selection import-safe: the launcher uses this module before Kit or Torch
may be imported. Native simulator imports stay inside backend methods.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from holosoma.config_types.full_sim import FullSimConfig
    from holosoma.config_types.simulator import IsaacLab3Config
    from holosoma.config_types.env import EnvConfig

    from .base import IsaacLabBackendAdapter


def _installed_isaaclab_major() -> int | None:
    # Extension metadata versions differ from release tags. Detect the
    # Lab 3 Kit adapter without importing Kit.
    if importlib.util.find_spec("isaaclab_isaacsim") is not None:
        return 3
    if importlib.util.find_spec("isaaclab_physx") is not None:
        raise RuntimeError("Isaac Lab 3.0 is installed. Run scripts/setup_isaaclab3.sh for Isaac Lab 3.1.")
    try:
        importlib.metadata.version("isaaclab")
    except importlib.metadata.PackageNotFoundError:
        return None
    return 2


def get_backend(
    backend: str,
    *,
    native: IsaacLab3Config | None = None,
    rendering: bool = True,
    camera_rendering: bool | None = None,
    video_enabled: bool = False,
) -> IsaacLabBackendAdapter:
    """Select the configured API family and reject an incompatible installed SDK.

    ``rendering`` includes cameras, movies, and viewers. Lab 2 also counts explicit Kit arguments.
    ``camera_rendering`` identifies captures that require offscreen output.
    """
    lab_major = _installed_isaaclab_major()
    name = backend
    if name == "isaaclab2":
        from .isaaclab2 import IsaacLab2Backend

        selected: IsaacLabBackendAdapter = IsaacLab2Backend(
            rendering=rendering, camera_rendering=camera_rendering, video_enabled=video_enabled
        )
    elif name == "isaaclab3":
        from .isaaclab3 import IsaacLab3Backend

        selected = IsaacLab3Backend(
            native, rendering=rendering, camera_rendering=camera_rendering, video_enabled=video_enabled
        )
    else:
        raise ValueError(f"Unknown Isaac Sim backend {name!r}; expected 'isaaclab2' or 'isaaclab3'.")
    if lab_major is not None and lab_major != selected.isaaclab_major:
        raise RuntimeError(
            f"The {name} backend requires Isaac Lab {selected.isaaclab_major}.x; "
            f"Isaac Lab {lab_major}.x is installed. "
            "Activate the matching setup environment or select its simulator preset."
        )
    return selected


def get_backend_for_config(config: EnvConfig | FullSimConfig) -> IsaacLabBackendAdapter:
    """Select the same runtime requirements at launch and frontend construction."""
    from holosoma.config_types.sensor import CameraSensorConfig, ContactSensorConfig, is_isaacsim_raycast_camera
    from holosoma.config_types.simulator import IsaacLabBackend, SimulatorConfig

    simulator = config.simulator
    if isinstance(simulator, SimulatorConfig):
        simulator = simulator.config
    if simulator.isaaclab_backend == IsaacLabBackend.ISAACLAB3:
        if any(is_isaacsim_raycast_camera(sensor) and not sensor.remote for sensor in config.sensors.values()):
            raise ValueError("Ray-cast depth cameras currently require isaaclab2; choose a native isaaclab3 renderer.")
        if any(isinstance(sensor, ContactSensorConfig) for sensor in config.sensors.values()):
            raise ValueError("Managed contact sensors currently require isaaclab2 or MuJoCo.")
    video_enabled = config.logger.video.enabled or config.logger.headless_recording
    camera_rendering = video_enabled or any(
        isinstance(sensor, CameraSensorConfig) and not sensor.remote and not is_isaacsim_raycast_camera(sensor)
        for sensor in config.sensors.values()
    )
    rendering = camera_rendering or not config.training.headless
    if simulator.isaaclab_backend == IsaacLabBackend.ISAACLAB2:
        rendering = rendering or bool(simulator.isaacsim.app_launcher_args())
    return get_backend(
        simulator.isaaclab_backend,
        native=simulator.sim.isaaclab3,
        rendering=rendering,
        camera_rendering=camera_rendering,
        video_enabled=video_enabled,
    )


def close_app(app: Any, exit_code: int) -> None:
    """Close an SDK application through its owning adapter."""
    from .isaaclab2 import IsaacLab2Backend

    adapter = getattr(app, "_holosoma_backend", None)
    if adapter is None:
        adapter = IsaacLab2Backend()
    adapter.close_app(app, exit_code)
