"""Unit tests for the shared simulation utilities (pure, no simulator backend)."""

from __future__ import annotations

import argparse
import dataclasses
import sys
from importlib.machinery import ModuleSpec
from types import ModuleType
from typing import Any, Literal

import pytest

from holosoma.config_types.env import get_run_sim_env_config
from holosoma.config_types.run_sim import RunSimConfig
from holosoma.config_types.sensor import CameraSensorConfig, IsaacSimCameraConfig, SensorMountConfig
from holosoma.config_types.simulator import IsaacLab3Config
from holosoma.config_values.run_sim import isaaclab3
from holosoma.simulator.isaacsim import backends
from holosoma.simulator.isaacsim.backends.isaaclab3 import IsaacLab3Backend
from holosoma.utils import sim_utils
from holosoma.utils.sim_utils import format_simulation_performance


@pytest.mark.parametrize(
    ("camera_enabled", "movie_enabled", "headless", "renderer", "kit_args", "expected_rendering", "expected_capture"),
    [
        (False, False, True, "isaac_rtx", "", False, False),
        (True, False, True, "isaac_rtx", "", True, True),
        (False, True, True, "ovrtx", "", True, True),
        (False, False, False, "isaac_rtx", "", True, False),
        (False, False, True, "isaac_rtx", "--/rtx/shadows/enabled=false", False, False),
    ],
    ids=["physics-only", "camera", "standalone-movie", "viewer", "physics-only-with-kit-args"],
)
def test_launcher_uses_task_sensors_resolved_device_and_per_process_env_count(
    monkeypatch: pytest.MonkeyPatch,
    camera_enabled: bool,
    movie_enabled: bool,
    headless: bool,
    renderer: Literal["isaac_rtx", "ovrtx"],
    kit_args: str,
    expected_rendering: bool,
    expected_capture: bool,
) -> None:
    """Replace SDK argument/launch boundaries while exercising real task-config conversion."""
    launched: list[tuple[argparse.Namespace, bool]] = []
    activated: list[bool] = []
    app = object()

    def add_args(_backend: IsaacLab3Backend, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--enable_cameras", action="store_true")
        parser.add_argument("--distributed", action="store_true")
        parser.add_argument("--video", action="store_true")

    def launch(backend: IsaacLab3Backend, args: argparse.Namespace, *, sim_config: Any) -> object:
        assert backend.uses_kit is (expected_rendering and renderer == "isaac_rtx")
        launched.append((args, backend.needs_rendering))
        return app

    monkeypatch.setattr(IsaacLab3Backend, "add_launcher_args", add_args)
    monkeypatch.setattr(IsaacLab3Backend, "launch_app", launch)
    # The fake Lab 3 launcher must also present its matching package boundary
    # when this pure test runs inside a real Lab 2 installation.
    physx = ModuleType("isaaclab_isaacsim")
    physx.__spec__ = ModuleSpec("isaaclab_isaacsim", loader=None)
    monkeypatch.setitem(sys.modules, "isaaclab_isaacsim", physx)
    monkeypatch.setattr(IsaacLab3Backend, "enable_offscreen_rendering", lambda _backend: activated.append(True))
    monkeypatch.setattr(sys, "argv", ["test-launcher"])
    monkeypatch.setenv("WORLD_SIZE", "2")
    config = RunSimConfig(
        simulator=dataclasses.replace(
            isaaclab3,
            config=dataclasses.replace(
                isaaclab3.config,
                isaacsim=dataclasses.replace(isaaclab3.config.isaacsim, kit_args=kit_args),
                sim=dataclasses.replace(
                    isaaclab3.config.sim,
                    isaaclab3=IsaacLab3Config(physics_backend="newton", renderer=renderer),
                ),
            ),
        ),
        sensor={"front": CameraSensorConfig(mount=SensorMountConfig(target_kind="world"))} if camera_enabled else {},
    )
    config = dataclasses.replace(
        config,
        training=dataclasses.replace(config.training, num_envs=8, headless=headless),
        logger=dataclasses.replace(
            config.logger, video=dataclasses.replace(config.logger.video, enabled=movie_enabled)
        ),
    )
    assert sim_utils.setup_isaaclab_launcher(get_run_sim_env_config(config), "cuda:1") is app
    args, rendering = launched[0]
    assert args.device == "cuda:1"
    assert args.num_envs == 8
    assert args.distributed
    assert args.enable_cameras is expected_capture
    assert args.video is movie_enabled
    assert rendering is expected_rendering
    assert activated == ([True] if expected_capture else [])


def test_format_simulation_performance_names_rates_and_time_ratio() -> None:
    message = format_simulation_performance(
        physics_steps=1000,
        control_steps=250,
        sim_dt=0.005,
        wall_time=2.5,
    )

    assert message == (
        "Simulation performance: 2.00x real time (5.00 sim s / 2.50 wall s) | "
        "400.0 physics steps/s | 100.0 control steps/s"
    )


def test_format_simulation_performance_handles_empty_measurement() -> None:
    assert (
        format_simulation_performance(
            physics_steps=0,
            control_steps=0,
            sim_dt=0.005,
            wall_time=0.0,
        )
        == "Simulation performance: unavailable (no wall time elapsed)"
    )


def test_lab3_raycast_camera_is_rejected_before_loading_the_sdk(monkeypatch: pytest.MonkeyPatch) -> None:
    """An unsupported depth-camera selection must fail before starting native runtimes."""
    camera = CameraSensorConfig(
        mount=SensorMountConfig(target_kind="robot_link", target="pelvis"),
        data_types=["depth"],
        isaacsim=IsaacSimCameraConfig(renderer="raycast"),
    )
    config = get_run_sim_env_config(RunSimConfig(simulator=isaaclab3, sensor={"depth": camera}))

    def unexpected_backend(*_args: Any, **_kwargs: Any) -> None:
        pytest.fail("Unsupported ray-cast camera started selecting native runtime dependencies.")

    monkeypatch.setattr(backends, "get_backend", unexpected_backend)
    with pytest.raises(ValueError, match="Ray-cast depth cameras currently require isaaclab2"):
        sim_utils.setup_isaaclab_launcher(config, "cuda:0")
