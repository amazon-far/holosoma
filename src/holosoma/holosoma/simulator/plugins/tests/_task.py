"""Minimal plugin owner and simulator-config fakes for unit tests that drive plugins against a fake simulator."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from holosoma.config_types.sensor import LidarSensorConfig
from holosoma.hooks import HookRegistry, Phase
from holosoma.simulator.shared.sensor_manager import SensorManager
from holosoma.utils.safe_torch_import import torch


class FakeSimEngineConfig:
    fps = 200.0
    control_decimation_steps = 4  # control_hz = 50


class FakeSimulatorConfig:
    sim = FakeSimEngineConfig()


def plugin_task(simulator: Any, **attrs: Any) -> Any:
    """Return a stand-in task exposing ``simulator``, its ``hooks``, and any extra ``attrs``.

    ``num_envs`` defaults to the fake simulator's ``num_envs`` when it has one.
    """
    if hasattr(simulator, "num_envs"):
        attrs.setdefault("num_envs", simulator.num_envs)
    return SimpleNamespace(simulator=simulator, hooks=simulator.hooks, **attrs)


class FakeLidarSimulator:
    """Fake simulator serving the given LiDARs' scans from a real CPU ``SensorManager``."""

    def __init__(self, lidars: dict[str, LidarSensorConfig], *, num_envs: int = 1) -> None:
        self.hooks = HookRegistry()
        self.sensor_render_hook = self.hooks.add(Phase.FRAME_END, lambda: None, name="sensors.render")
        self.sensor_config = dict(lidars)
        self.num_envs = num_envs
        self.sensor_manager = SensorManager("cpu", control_hz=50.0, physics_hz=50.0, num_envs=num_envs)
        for name, lidar in lidars.items():
            self.sensor_manager.register_lidar(name, lidar)
        self._time = 1.25

    def time(self) -> float:
        return self._time

    def get_lidar_data(
        self,
        name: str,
        data_type: str = "points",
        env_ids: Any = None,
        device: Any = None,
    ) -> torch.Tensor:
        buffer = self.sensor_manager.get_lidar(name).buffer_on(data_type, device)
        return buffer if env_ids is None else buffer[env_ids]
