"""Shared MuJoCo sim-builder helpers for the live simulator tests.

Every live MuJoCo test stands up a real sim — bridge and virtual gantry disabled — through
the same ``setup -> setup_terrain -> load_assets -> create_envs -> prepare_sim`` sequence,
differing only in backend (Classic CPU single-env vs Warp GPU multi-env), the scene, and a
few knobs. That sequence lives here once.

Import this only AFTER the module-level ``pytest.importorskip("torch")`` / ``"mujoco"``
guards in the consuming test (this module imports torch at load), mirroring how
``dr_matrix_assert`` defers ``_dr_matrix``.
"""

from __future__ import annotations

import dataclasses
import types

import pytest
import torch

import holosoma.config_values.robot as robot_values
import holosoma.config_values.run_sim as run_sim_values
from holosoma.config_types.experiment import TrainingConfig
from holosoma.config_types.robot import RobotConfig
from holosoma.config_types.run_sim import RunSimConfig
from holosoma.config_types.scene import SceneConfig
from holosoma.config_types.simulator import BridgeConfig, MujocoBackend, VirtualGantryCfg


def _bridge_gantry_off(preset):
    """Return ``preset`` with bridge and virtual gantry disabled (every live test wants this)."""
    return dataclasses.replace(
        preset,
        config=dataclasses.replace(
            preset.config,
            bridge=BridgeConfig(enabled=False),
            virtual_gantry=VirtualGantryCfg(enabled=False),
        ),
    )


def _with_native(sim_cfg, native):
    """Return ``sim_cfg`` with its native MuJoCo sim config replaced by ``native`` (if given)."""
    if native is None:
        return sim_cfg
    return dataclasses.replace(
        sim_cfg,
        config=dataclasses.replace(sim_cfg.config, sim=dataclasses.replace(sim_cfg.config.sim, mujoco=native)),
    )


def _finish_build(sim, num_envs, env_origins, base_init):
    """Run the shared headless ``setup -> ... -> prepare_sim`` tail and return the sim."""
    sim.set_headless(True)
    sim.setup()
    sim.setup_terrain()
    sim.load_assets()
    sim.create_envs(num_envs, env_origins, base_init)
    sim.prepare_sim()
    return sim


def _robot_base_init(robot: RobotConfig):
    """The robot's flattened initial root state ``[pos, rot, lin_vel, ang_vel]`` tensor."""
    return torch.tensor(robot.init_state.root_state_list())


def classic_run_sim_config(
    scene: SceneConfig | None = None,
    *,
    plugin=None,
    kinematic_playback: bool = False,
    native=None,
    simulator=None,
    robot: RobotConfig | None = None,
) -> RunSimConfig:
    """Headless, unpaced ClassicBackend MuJoCo ``RunSimConfig`` (CPU, single env) for ``scene``.

    ``plugin`` is an optional ``{key: PluginConfig}`` dict, installed when a task is built from the
    config; ``kinematic_playback`` sets the corresponding ``sim`` flag. ``simulator`` can provide a
    saved preset with its backend overridden to classic. ``robot`` defaults to the 29-DoF G1.
    """
    sim_cfg = _with_native(_bridge_gantry_off(simulator or run_sim_values.mujoco), native)
    if kinematic_playback:
        sim_cfg = dataclasses.replace(
            sim_cfg,
            config=dataclasses.replace(
                sim_cfg.config, sim=dataclasses.replace(sim_cfg.config.sim, kinematic_playback=True)
            ),
        )
    return dataclasses.replace(
        RunSimConfig(
            simulator=sim_cfg, robot=robot or robot_values.g1_29dof, scene=scene or SceneConfig(), plugin=plugin or {}
        ),
        training=TrainingConfig(num_envs=1, headless=True),
        device="cpu",
        time_scale=0.0,
    )


def build_classic_sim(
    scene: SceneConfig | None = None, *, native=None, simulator=None, robot: RobotConfig | None = None
):
    """Build a ClassicBackend MuJoCo sim (CPU, single env) for ``scene`` (default: empty).

    ``native``, ``simulator`` and ``robot`` are as for :func:`classic_run_sim_config`.
    """
    from tests.simulators._sim_harness import launch_simulator

    config = classic_run_sim_config(scene, native=native, simulator=simulator, robot=robot)
    sim, device, _ = launch_simulator(config, device="cpu")
    return _finish_build(sim, 1, torch.zeros(1, 3, device=device), _robot_base_init(config.robot))


def build_warp_sim(
    scene: SceneConfig | None = None,
    *,
    num_envs: int = 4,
    env_origins=None,
    seed: int = 42,
    native=None,
):
    """Build a WarpBackend MuJoCo sim (CUDA, multi-env) for ``scene`` (default: empty).

    Skips (not fails) when the Warp stack is unavailable or the ``mjwarp`` preset is not the
    Warp backend — but a genuine build error propagates as a real failure rather than being
    swallowed into a green skip. ``env_origins`` defaults to zeros; pass distinct origins to
    observe per-env spread.
    """
    pytest.importorskip("warp")
    pytest.importorskip("mujoco_warp")
    if getattr(run_sim_values.mjwarp.config, "mujoco_backend", None) != MujocoBackend.WARP:
        pytest.skip("mjwarp config is not the Warp backend")
    from tests.simulators._sim_harness import launch_simulator

    sim_cfg = _with_native(_bridge_gantry_off(run_sim_values.mjwarp), native)
    config = dataclasses.replace(
        RunSimConfig(
            simulator=sim_cfg,
            robot=robot_values.g1_29dof,
            scene=scene or SceneConfig(),
            training=TrainingConfig(num_envs=num_envs, headless=True, seed=seed, torch_deterministic=False),
        ),
        device="cuda:0",
    )
    sim, device, _ = launch_simulator(config, device="cuda:0")
    if env_origins is None:
        env_origins = torch.zeros(num_envs, 3, device=device)
    return _finish_build(sim, num_envs, env_origins, {})


def env_shell(sim, num_envs, **extra):
    """A minimal env stand-in (``simulator``/``num_envs``/``device`` + any ``extra`` attrs).

    Randomization terms only read these attributes off the env, so a SimpleNamespace stands in
    for a full task. ``extra`` carries term-specific fields, e.g. ``robot_config=...``.
    """
    return types.SimpleNamespace(simulator=sim, num_envs=num_envs, device=sim.sim_device, **extra)


def base_task_shell(sim):
    """A ``BaseTask`` wired to a live sim, bypassing its heavy ``__init__``."""
    from holosoma.envs.base_task.base_task import BaseTask

    task = BaseTask.__new__(BaseTask)
    task.simulator = sim
    task.device = sim.sim_device
    task.num_envs = sim.num_envs
    return task


def object_body_id(sim, name):
    """MuJoCo body id of a registered rigid object's root body (by ObjectRegistry name)."""
    import mujoco

    root_body = sim.scene_manager.rigid_object_root_bodies[name]
    return mujoco.mj_name2id(sim.backend.model, mujoco.mjtObj.mjOBJ_BODY, root_body)
