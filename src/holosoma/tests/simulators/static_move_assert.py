"""Freebox-on-pillar scene shared by ``subset_write_assert`` and ``all_root_states_unified_assert``.

A free box is dropped onto a static pillar (both 0.1 m cubes), well clear of the robot; env origins
spread 8 m apart along x.
"""

from __future__ import annotations

import dataclasses

from holosoma.config_types.scene import RigidObjectConfig, SceneConfig
from tests.simulators._sim_harness import build_run_sim_config, launch_simulator

SMALL_BOX = "holosoma/data/scene_objects/boxes/small_box.urdf"
BOX_HALF = 0.05  # small_box is a 0.1 m cube.

# The pillar spawns directly under the box; its top is PILLAR_Z + BOX_HALF, and the box rests
# centered at PILLAR_Z + 2*BOX_HALF.
BOX_X = 2.0
PILLAR_Z = 0.30
BOX_REST_Z = PILLAR_Z + 2 * BOX_HALF  # 0.40 — box center when resting on the pillar
BOX_DROP_Z = BOX_REST_Z + 0.05  # small drop so it settles fast

SETTLE_SECONDS = 1.5  # sim-time to let the box settle on the pillar


def _scene() -> SceneConfig:
    return SceneConfig(
        rigid_objects={
            "freebox": RigidObjectConfig(urdf_file=SMALL_BOX, position=[BOX_X, 0.0, BOX_DROP_Z]),
            "pillar": RigidObjectConfig(urdf_file=SMALL_BOX, position=[BOX_X, 0.0, PILLAR_Z], fixed=True),
        }
    )


def _build(simulator: str, num_envs: int):
    """Build and prepare a headless sim of the freebox-on-pillar scene; returns ``(sim, env_origins)``."""
    config = build_run_sim_config(simulator, "empty", "g1-29dof", "terrain_locomotion_plane")
    config = dataclasses.replace(
        config,
        scene=_scene(),
        device=("cpu" if simulator == "mujoco" else "cuda:0"),
        training=dataclasses.replace(config.training, num_envs=num_envs),
    )
    import torch

    s, device, _ = launch_simulator(config, device=config.device)
    s.set_headless(True)
    s.setup()
    s.setup_terrain()
    s.load_assets()
    origins = torch.zeros(num_envs, 3, device=device)
    if num_envs > 1:
        origins[:, 0] = torch.arange(num_envs, device=device, dtype=torch.float32) * 8.0
    init = config.robot.init_state
    base_init = torch.tensor(init.root_state_list(), device=device)
    s.create_envs(num_envs, origins, base_init)
    s.prepare_sim()
    return s, origins
