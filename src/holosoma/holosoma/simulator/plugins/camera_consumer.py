"""Backend-agnostic, ROS-free substrate for camera-frame egress plugins.

Defines :class:`CameraConsumerPlugin`, the base for a plugin that consumes rendered camera frames
(ROS2 publish, live window, mp4 recording), plus :class:`FramePacket` and :class:`CameraIntrinsics`.

A consumer is a plugin (``cls(cfg, task)``, no base class required). The base registers the
per-step :meth:`~CameraConsumerPlugin.publish` on ``FRAME_END``, following
``task.simulator.sensor_render_hook`` so its buffers are fresh. Each consumer declares the
streams it needs via :meth:`~CameraConsumerPlugin.wanted_streams`; the base validates them against
the configured cameras at construction (fail-loud) and, each step, snapshots exactly those to host
once — sharing the single ``get_camera_data(device="cpu")`` copy across every consumer of the same
(camera, modality) — and hands the consumer a per-step batch of just its streams.

Stream identity is a :data:`StreamKey` = ``(camera, modality, env_id)``. ROS2 wants env 0 only; a
tiling recorder may want several envs — env selection is a per-consumer lever, not a global bake-in.
Concrete consumers live in their own modules and import heavy deps (rclpy, cv2) at module top; those
modules are reached only via a config's ``get_cls()``, so this base and the config layer stay
importable without those deps.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
from loguru import logger

from holosoma.config_types.sensor import (
    CameraSensorConfig,
    IsaacSimCameraConfig,
    MujocoCameraConfig,
)
from holosoma.hooks import HookDependency, Phase
from holosoma.utils.simulator_config import SimulatorType

if TYPE_CHECKING:
    from holosoma.config_types.plugin import PluginConfig
    from holosoma.envs.base_task.base_task import BaseTask

# (camera_name, modality, env_id). The unit of stream identity across the egress system.
StreamKey = tuple[str, str, int]
CameraBackendConfig = IsaacSimCameraConfig | MujocoCameraConfig


@dataclass(frozen=True)
class CameraIntrinsics:
    """Static intrinsics of one camera, carried on every :class:`FramePacket`.

    The core fields are backend-agnostic, while ``backend_config`` preserves the active backend's
    complete camera config.
    """

    width: int
    height: int
    vertical_fov: float
    """Rendered pinhole vertical field of view in degrees; the cross-backend fallback for fisheye cameras."""
    near: float
    far: float
    simulator_type: SimulatorType | None = None
    """Backend that produced the frame. ``None`` is allowed for manually constructed packets."""
    backend_config: CameraBackendConfig | None = None
    """Complete camera config channel consumed by the active backend."""
    pinhole: tuple[float, float, float, float] | None = None
    """``(fx, fy, cx, cy)`` in pixels, with pixel centres at integer coordinates (OpenCV), for a
    pinhole camera. ``None`` for a fisheye camera; a manually constructed pinhole packet may leave it
    ``None`` to mean the square, centred ``vertical_fov`` pinhole."""


@dataclass
class FramePacket:
    """One rendered frame, already copied to host, ready for a consumer to use.

    Snapshotted by :class:`CameraConsumerPlugin` (via the shared cached ``get_camera_data`` host copy)
    and handed to :meth:`CameraConsumerPlugin.publish` for each ``(camera, modality, env_id)`` the
    consumer wanted this step. Holds no GPU tensor, so it is safe to pass to a worker thread.
    """

    camera: str
    modality: str
    """``"rgb"`` or ``"depth"``."""
    env_id: int
    array: npt.NDArray[np.uint8 | np.float32]
    """Host-side copy: ``uint8 [H, W, 3]`` R,G,B for rgb; ``float32 [H, W, 1]`` meters for depth."""
    sim_time: float
    """Simulation time of this frame (``simulator.time()``), for the message timestamp."""
    intrinsics: CameraIntrinsics

    @property
    def key(self) -> StreamKey:
        return (self.camera, self.modality, self.env_id)


def mounted_cameras(simulator: Any) -> dict[str, CameraSensorConfig]:
    """The simulator's mounted cameras, keyed by sensor name."""
    return {name: config for name, config in simulator.sensor_config.items() if isinstance(config, CameraSensorConfig)}


def select_camera_modalities(
    cams_by_name: dict[str, CameraSensorConfig],
    cameras: Sequence[str] | None,
    modalities: Sequence[str] | None,
) -> list[tuple[str, str]]:
    """``(camera, modality)`` pairs for ``cameras`` (default: all), each limited to the modalities it renders.

    ``modalities`` (default: all) filters each camera's ``data_types``, keeping its order.
    Raises ``ValueError`` if ``cameras`` names a camera not in ``cams_by_name``.
    """
    pairs: list[tuple[str, str]] = []
    for name in cameras if cameras is not None else list(cams_by_name):
        if name not in cams_by_name:
            raise ValueError(f"Unknown camera '{name}' (cameras: {sorted(cams_by_name)}).")
        cam_mods: list[str] = list(cams_by_name[name].data_types)
        mods = cam_mods if modalities is None else [m for m in modalities if m in cam_mods]
        pairs.extend((name, m) for m in mods)
    return pairs


class CameraConsumerPlugin(ABC):
    """Base for a plugin that consumes rendered camera frames each control step.

    Subclass and, in ``__init__``, set any transport fields then call
    ``super().__init__(config, task)`` (which validates the streams and registers the per-step
    publish and the teardown; ``wanted_streams`` runs there, so fields it reads must be set first).
    Pass ``close_before`` when teardown has to precede something, such as a transport context that
    must outlive it. Open the live transport lazily in :meth:`start` — the base defers ``start`` to
    the first :meth:`publish`. Implement :meth:`wanted_streams`, :meth:`start`, :meth:`publish`,
    and :meth:`stop`.

    The base handles: fail-loud validation of the wanted streams against the configured cameras;
    the per-step snapshot (one shared ``get_camera_data(device="cpu")`` host copy per (camera,
    modality), sliced per wanted env) restricted to cameras that actually rendered this step; and
    frame-processing failure isolation. Teardown failures propagate through CLOSE so providers stay alive.
    """

    def __init__(
        self,
        config: PluginConfig,
        task: BaseTask,
        *,
        close_before: HookDependency | Sequence[HookDependency] = (),
    ) -> None:
        self.cfg = config
        self.config = config
        self.simulator = task.simulator
        self.num_envs = task.num_envs
        self._wanted = self.wanted_streams()
        self._validate_streams()
        self._started = False
        self._closed = False
        task.hooks.add(
            Phase.FRAME_END,
            self._on_frame_end,
            name=f"{self._label()}.publish",
            after=task.simulator.sensor_render_hook,
        )
        task.hooks.add(Phase.CLOSE, self._on_close, name=f"{self._label()}.stop", before=close_before)

    def _label(self) -> str:
        return type(self).__name__

    @property
    def sensors_config(self) -> dict[str, CameraSensorConfig]:
        """The active mounted cameras, keyed by sensor name."""
        return mounted_cameras(self.simulator)

    @property
    def control_hz(self) -> float:
        """Control-step rate (sim fps / control_decimation), the base for resolving frequency strings."""
        sim = self.simulator.simulator_config.sim
        return sim.fps / sim.control_decimation_steps

    # ----- subclass contract -----

    @abstractmethod
    def wanted_streams(self) -> set[StreamKey]:
        """The ``(camera, modality, env_id)`` triples this consumer needs.

        The base validates these against the configured cameras and snapshots only these each step.
        ROS2 typically returns ``{(cam, mod, 0)}``; a tiling recorder returns one triple per
        (camera, modality, env) it watches. Called once in ``__init__``.
        """

    @abstractmethod
    def start(self) -> None:
        """Open the transport (node/sockets/threads/window) and publish any static/latched data.

        Called by the base exactly once, lazily, just before the first :meth:`publish`."""

    @abstractmethod
    def publish(self, frames: dict[StreamKey, FramePacket]) -> None:
        """Handle one control step's fresh frames for THIS consumer (only its wanted streams present).

        ``frames`` holds an entry per wanted stream that rendered this step (slower/decimated cameras
        are absent on steps they did not render). Called only when ``frames`` is non-empty.
        """

    @abstractmethod
    def stop(self) -> None:
        """Drain/stop workers, finalize output (encode video), and close the transport/window."""

    # ----- base machinery -----

    def _validate_streams(self) -> None:
        """Fail loud if a wanted stream names a camera/modality/env the sim does not provide."""
        cams = dict(self.sensors_config)
        num_envs = self.num_envs
        for cam, mod, env in sorted(self._wanted):
            if cam not in cams:
                raise ValueError(
                    f"{self._label()} references camera '{cam}', which is not among the configured cameras "
                    f"(cameras: {sorted(cams)}). Consumer streams must name a configured camera."
                )
            if mod not in cams[cam].data_types:
                raise ValueError(
                    f"{self._label()} wants '{mod}' from camera '{cam}', but that camera renders only "
                    f"{list(cams[cam].data_types)}. Add '{mod}' to its data_types or fix the consumer."
                )
            if not 0 <= env < num_envs:
                raise ValueError(
                    f"{self._label()} wants env {env} of camera '{cam}', but the sim has {num_envs} env(s) "
                    f"[0, {num_envs})."
                )

    def _intrinsics_of(self, cam: str) -> CameraIntrinsics:
        c = self.sensors_config[cam]
        simulator_type = self.simulator.get_simulator_type()
        if simulator_type == SimulatorType.ISAACSIM:
            backend_config: CameraBackendConfig = c.isaacsim
        else:
            backend_config = c.mujoco
        fisheye = simulator_type == SimulatorType.ISAACSIM and c.isaacsim.projection_type != "pinhole"
        fx, fy, cx, cy = c.rendered_pinhole_intrinsics(simulator_type)
        vertical_fov = c.vertical_fov
        if not fisheye and fy != c.pinhole_intrinsics()[1]:
            vertical_fov = math.degrees(2.0 * math.atan(c.height / (2.0 * fy)))
        return CameraIntrinsics(
            width=c.width,
            height=c.height,
            vertical_fov=vertical_fov,
            near=c.near,
            far=c.far,
            simulator_type=simulator_type,
            backend_config=backend_config,
            pinhole=None if fisheye else (fx, fy, cx, cy),
        )

    def _on_frame_end(self) -> None:
        """FRAME_END callback: snapshot this consumer's fresh wanted streams, then publish.

        Wrapped so a failure in one consumer neither propagates to the sim nor stops sibling hooks."""
        try:
            if not self._started:
                self.start()
                self._started = True
            batch = self._snapshot()
            if batch:
                self.publish(batch)
        except Exception as exc:  # isolation: a consumer must never break the sim loop
            logger.error(f"Camera consumer {self._label()} publish failed: {exc}")

    def _snapshot(self) -> dict[StreamKey, FramePacket]:
        """Snapshot this consumer's wanted streams that rendered this step, into host FramePackets.

        One ``get_camera_data(device="cpu")`` read per (camera, modality) — the cache shares that
        single device->host copy with every other consumer reading the same buffer this step."""
        manager = self.simulator.sensor_manager
        fresh = manager.last_due  # set[str] of camera names rendered this step
        sim_time = self.simulator.time()

        by_cam_mod: dict[tuple[str, str], list[int]] = {}
        for cam, mod, env in self._wanted:
            if cam in fresh:
                by_cam_mod.setdefault((cam, mod), []).append(env)

        packets: dict[StreamKey, FramePacket] = {}
        for (cam, mod), envs in by_cam_mod.items():
            buf = self.simulator.get_camera_data(cam, mod, device="cpu")  # [N, H, W, C] host, cached+shared
            intr = self._intrinsics_of(cam)
            host = buf.detach().numpy()
            for env in envs:
                packets[(cam, mod, env)] = FramePacket(
                    camera=cam, modality=mod, env_id=env, array=host[env], sim_time=sim_time, intrinsics=intr
                )
        return packets

    def _on_close(self) -> None:
        """CLOSE callback: tear down once."""
        if self._closed:
            return
        self._closed = True
        self.stop()
