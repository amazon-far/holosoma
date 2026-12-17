"""Cross-backend check that articulated objects' passive joints are simulated, served and reset.

Spawns the hinged-box asset twice, ``chest`` (welded base, undamped lid) and ``crate`` (free root,
spring-loaded lid, joints listed in the reverse of the asset's order), then checks through physics:

  1. LAYOUT — ``object_dof_names`` and the ``object_dof_pos/<name>`` fields follow each config's ``dof_names``,
     starting at the configured defaults.
  2. LIMIT — the chest lid, released open, closes under gravity and stops at its lower limit.
  3. SPRING — the crate lid settles where its spring balances gravity, and its free root lands on the ground.
  4. WRITE — joint positions written through ``object_dof_pos`` read back after a step.
  5. RESET — the task's object reset restores the default joint positions and zero joint velocities.

Exits 0 on success, non-zero with a message on failure. Other arguments set simulator options
(e.g. ``--simulator.config.isaacsim.kit-args=...``).

Usage:
  python articulated_object_assert.py --simulator mujoco     # ClassicBackend, 1 env, cpu
  python articulated_object_assert.py --simulator mjwarp     # WarpBackend, cuda
  python articulated_object_assert.py --simulator isaacsim   # IsaacSim, cuda
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import sys

# tests/simulators/ has an isaacsim/ subpackage that would shadow the real IsaacSim package if it
# lands on sys.path[0] when run as a script.
if sys.path and sys.path[0].endswith("tests/simulators"):
    sys.path.pop(0)

import tyro

from holosoma.config_types.run_sim import RunSimConfig
from holosoma.config_types.scene import ArticulatedObjectConfig, SceneConfig
from holosoma.config_types.simulator import BridgeConfig, VirtualGantryCfg
from tests.simulators._sim_harness import launch_simulator, run_and_hard_exit, step, steps_for_seconds

_ASSET = "holosoma/data/scene_objects/hinged_box/hinged_box"
LID_OPEN = 1.0  # rad
SPRING_REST = 0.8  # rad
SPRING_STIFFNESS = 0.5  # N m/rad
SETTLE_SECONDS = 2.0

# Lid: 0.1 kg, centre of mass 0.15 m from the hinge along the lid and 0.005 m above it.
_LID_MASS, _LID_COM, _LID_LIFT, _GRAVITY = 0.1, 0.15, 0.005, 9.81

SCENE = SceneConfig(
    articulated_objects={
        "chest": ArticulatedObjectConfig(
            dof_names=["lid_hinge", "drawer_slide"],
            xml_file=f"{_ASSET}.xml",
            urdf_file=f"{_ASSET}.urdf",
            position=[0.0, 1.5, 0.3],
            fixed=True,
            default_joint_positions={"lid_hinge": LID_OPEN},
        ),
        "crate": ArticulatedObjectConfig(
            dof_names=["drawer_slide", "lid_hinge"],
            xml_file=f"{_ASSET}.xml",
            urdf_file=f"{_ASSET}.urdf",
            position=[0.0, -1.5, 0.3],
            default_joint_positions={"lid_hinge": SPRING_REST},
            dof_stiffness={"lid_hinge": SPRING_STIFFNESS},
            dof_damping={"lid_hinge": 0.05, "drawer_slide": 1.0},
        ),
    }
)


def _spring_equilibrium() -> float:
    """Lid angle where the spring torque balances the gravity torque about the hinge (bisection)."""

    def net_torque(q: float) -> float:
        lever = _LID_COM * math.cos(q) - _LID_LIFT * math.sin(q)
        return SPRING_STIFFNESS * (SPRING_REST - q) - _LID_MASS * _GRAVITY * lever

    low, high = 0.0, SPRING_REST
    for _ in range(60):
        mid = 0.5 * (low + high)
        low, high = (mid, high) if net_torque(mid) > 0 else (low, mid)
    return 0.5 * (low + high)


def _build(simulator: str, num_envs: int, extra: list[str]):
    # Pass-through arguments follow the simulator subcommand, whose options they set.
    argv = [f"simulator:{simulator}", *extra, "robot:g1-29dof", "terrain:terrain_locomotion_plane", "scene:empty"]
    config = tyro.cli(RunSimConfig, args=argv)
    sim_cfg = dataclasses.replace(
        config.simulator,
        config=dataclasses.replace(
            config.simulator.config, bridge=BridgeConfig(enabled=False), virtual_gantry=VirtualGantryCfg(enabled=False)
        ),
    )
    config = dataclasses.replace(
        config,
        simulator=sim_cfg,
        scene=SCENE,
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
    origins[:, 0] = torch.arange(num_envs, device=device, dtype=torch.float32) * 4.0
    s.create_envs(num_envs, origins, torch.tensor(config.robot.init_state.root_state_list(), device=device))
    s.prepare_sim()
    return s


def main() -> int:
    parser = argparse.ArgumentParser(description="Cross-backend articulated-object assertion harness.")
    parser.add_argument("--simulator", required=True, choices=["mujoco", "mjwarp", "isaacsim"])
    args, extra = parser.parse_known_args()
    num_envs = 1 if args.simulator == "mujoco" else 2

    import torch

    from holosoma.envs.base_task.base_task import BaseTask

    sim = _build(args.simulator, num_envs, extra)
    failures: list[str] = []

    # 1. LAYOUT
    expected = {name: obj.dof_names for name, obj in SCENE.articulated_objects.items()}
    if sim.object_dof_names != expected:
        print(f"FAIL: object_dof_names {sim.object_dof_names} != {expected}")
        return 1
    defaults = {
        name: torch.tensor(list(obj.default_dof_positions().values()), device=sim.sim_device)
        for name, obj in SCENE.articulated_objects.items()
    }
    for name, default in defaults.items():
        pos = sim.object_dof_pos(name)
        print(f"  LAYOUT {name}: {expected[name]} at {pos.tolist()}")
        if tuple(pos.shape) != (num_envs, len(expected[name])) or not torch.allclose(pos, default.expand_as(pos)):
            failures.append(f"{name} joints start at {pos.tolist()}, expected {default.tolist()}")

    # 2. LIMIT and 3. SPRING
    crate = sim.object_state_names.index("crate")
    spawn_z = sim.object_root_states[:, crate, 2].clone()
    step(sim, steps_for_seconds(sim, SETTLE_SECONDS))
    chest_lid = sim.object_dof_pos("chest")[:, 0]
    crate_lid = sim.object_dof_pos("crate")[:, 1]
    crate_z = sim.object_root_states[:, crate, 2]
    equilibrium = _spring_equilibrium()
    print(f"  LIMIT chest lid {chest_lid.tolist()}; SPRING crate lid {crate_lid.tolist()} (expected {equilibrium:.4f})")
    print(f"  SPRING crate root z {spawn_z.tolist()} -> {crate_z.tolist()}")
    if not bool((chest_lid.abs() < 0.02).all()):
        failures.append(f"chest lid did not close onto its limit: {chest_lid.tolist()}")
    if not bool(((crate_lid - equilibrium).abs() < 0.02).all()):
        failures.append(f"crate lid settled at {crate_lid.tolist()}, spring equilibrium is {equilibrium:.4f}")
    if not bool(((crate_z - 0.05).abs() < 0.01).all()):
        failures.append(f"crate root did not land on the ground: z {crate_z.tolist()}")

    # 4. WRITE
    written = torch.tensor([0.5, 0.05], device=sim.sim_device)
    sim.object_dof_pos("chest")[:] = written
    sim.object_dof_vel("chest")[:] = 0.0
    step(sim, 1)
    read = sim.object_dof_pos("chest")
    print(f"  WRITE chest wrote {written.tolist()}, read {read.tolist()}")
    if not torch.allclose(read, written.expand_as(read), atol=5e-3):
        failures.append(f"chest joints read {read.tolist()} after writing {written.tolist()}")

    # 5. RESET
    task = BaseTask.__new__(BaseTask)
    task.simulator, task.device, task.num_envs = sim, sim.sim_device, num_envs
    task._reset_objects_callback(torch.arange(num_envs, device=sim.sim_device))
    for name, default in defaults.items():
        pos, vel = sim.object_dof_pos(name), sim.object_dof_vel(name)
        print(f"  RESET {name}: {pos.tolist()}")
        if not torch.allclose(pos, default.expand_as(pos)) or bool(vel.abs().gt(0).any()):
            failures.append(f"{name} reset to {pos.tolist()} / {vel.tolist()}, expected {default.tolist()} at rest")

    if failures:
        for failure in failures:
            print(f"FAIL: {failure}")
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    run_and_hard_exit(main)
