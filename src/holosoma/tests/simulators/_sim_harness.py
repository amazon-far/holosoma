"""Shared boot/step helpers for the standalone cross-backend assertion harnesses.

Covers the sim-time -> step count conversion, the per-step advance (+ optional render), the
headless boot sequence, the bridge/gantry-disabled ``RunSimConfig`` build, and the hard-exit
entrypoint wrapper.
"""

from __future__ import annotations

import dataclasses
import math
import os
import sys
import traceback
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, NoReturn

import tyro

from holosoma.config_types.run_sim import RunSimConfig


def run_and_hard_exit(main: Callable[[], int]) -> NoReturn:
    """Run a harness ``main`` and terminate the process immediately with its return code.

    Standalone IsaacSim harnesses MUST end this way instead of ``sys.exit(main())``: IsaacSim's
    atexit teardown deadlocks in ``carbOnPluginShutdown`` after a TiledCamera, and once Kit is
    loaded ``sys.exit(1)`` and uncaught exceptions both exit 0. So exceptions and ``SystemExit``
    from ``main`` are mapped to a return code here, then ``os._exit`` skips the teardown.

    Use in a harness entrypoint::

        if __name__ == "__main__":
            run_and_hard_exit(main)
    """
    try:
        rc = main()
    except SystemExit as exc:
        rc = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
    except BaseException:
        traceback.print_exc()
        rc = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(rc)


def steps_for_seconds(sim: Any, seconds: float) -> int:
    """Number of physics steps that advance ``seconds`` of SIM-TIME on this backend.

    Every backend advances exactly one ``sim.sim_dt`` physics step per
    ``simulate_at_each_physics_step`` / ``backend.step()`` call, so a wall of sim-time is a simple
    per-backend step count — one ``SECONDS`` constant means the same physical duration on every
    backend.
    """
    return max(1, math.ceil(seconds / sim.sim_dt))


def step(sim: Any, n: int, *, render: bool = False) -> None:
    """Advance ``n`` physics steps, rendering each step when ``render`` is set.

    ``render`` is on for the recording harness (so a video captures the motion). Camera reads go
    through ``sim.render_sensors()``, which renders whatever the backend's sensors need.
    """
    for _ in range(n):
        sim.simulate_at_each_physics_step()
        if render:
            sim.render()


def launch_simulator(config: RunSimConfig, device: str | None = None) -> tuple[Any, str, Any]:
    """Construct the configured simulator without running its setup lifecycle.

    Harnesses drive ``setup -> setup_terrain -> load_assets -> create_envs -> prepare_sim``
    themselves so they can act between stages; tasks use ``RunSimConfig.create_task()`` instead.

    Returns
    -------
    tuple
        ``(simulator, device, simulation_app)``; ``simulation_app`` is None outside IsaacSim.
    """
    from holosoma.config_types.env import get_run_sim_env_config
    from holosoma.config_types.full_sim import FullSimConfig
    from holosoma.hooks import HookRegistry, frame_base_rates
    from holosoma.managers.terrain.manager import TerrainManager
    from holosoma.utils.helpers import get_class
    from holosoma.utils.safe_torch_import import torch
    from holosoma.utils.sim_utils import setup_isaaclab_launcher, setup_simulator_imports
    from holosoma.utils.simulator_config import SimulatorType, get_simulator_type

    if device is None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    env_config = get_run_sim_env_config(config)
    setup_simulator_imports(env_config)
    simulation_app = None
    if get_simulator_type() == SimulatorType.ISAACSIM:
        simulation_app = setup_isaaclab_launcher(env_config, device)

    full_config = FullSimConfig(
        simulator=config.simulator.config,
        robot=config.robot,
        scene=config.scene,
        sensors=dict(config.sensor),
        training=config.training,
        logger=config.logger,
    )
    # Without a task, TerrainManager construction needs only num_envs and device from its env.
    terrain_env = SimpleNamespace(num_envs=config.training.num_envs, device=device)
    terrain_manager = TerrainManager(config.terrain, env=terrain_env, device=device)
    hooks = HookRegistry(base_rates=frame_base_rates(config.simulator.config.sim))
    simulator = get_class(config.simulator._target_)(full_config, terrain_manager, device, hooks)
    return simulator, device, simulation_app


def finish_build(sim: Any, num_envs: int, env_origins: Any, base_init: Any, *, headless: bool = True) -> Any:
    """Run ``setup -> setup_terrain -> load_assets -> create_envs -> prepare_sim`` on ``sim`` and return it."""
    sim.set_headless(headless)
    sim.setup()
    sim.setup_terrain()
    sim.load_assets()
    sim.create_envs(num_envs, env_origins, base_init)
    sim.prepare_sim()
    return sim


def build_run_sim_config(
    simulator: str,
    scene: str,
    robot: str,
    terrain: str,
    *,
    sensors: dict[str, Any] | None = None,
) -> RunSimConfig:
    """Parse a ``RunSimConfig`` as the CLI would, with the bridge + virtual gantry disabled.

    The bridge binds a ZMQ clock publisher that lingers between rapid subprocess runs, and the gantry
    applies a robot-only force tensor that errors once a scene adds bodies — neither is relevant to a
    spawn/behavior check, so both are turned off.

    ``sensors`` is a mounted-camera dict (``{name: CameraSensorConfig}``) injected directly onto the
    parsed config's ``sensor`` field — the harness builds rigs in Python rather than through the
    per-key ``--sensor`` CLI (a multi-camera rig can't be named by one token).
    """
    from holosoma.config_types.simulator import BridgeConfig, VirtualGantryCfg

    argv = [f"simulator:{simulator}", f"robot:{robot}", f"terrain:{terrain}", f"scene:{scene}"]
    config = tyro.cli(RunSimConfig, args=argv)
    if sensors is not None:
        config = dataclasses.replace(config, sensor=dict(sensors))
    sim_cfg = dataclasses.replace(
        config.simulator,
        config=dataclasses.replace(
            config.simulator.config,
            bridge=BridgeConfig(enabled=False),
            virtual_gantry=VirtualGantryCfg(enabled=False),
        ),
    )
    return dataclasses.replace(config, simulator=sim_cfg)
