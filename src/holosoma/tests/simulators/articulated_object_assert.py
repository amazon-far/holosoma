"""Cross-backend check that articulated objects' passive joints are simulated, served and reset.

Spawns the hinged-box asset twice, ``chest`` (welded base, undamped lid) and ``crate`` (free root,
spring-loaded lid, joints listed in the reverse of the asset's order), then checks through physics:

  1. LAYOUT — ``object_dof_names`` and the ``object_dof_pos/<name>`` fields follow each config's ``dof_names``,
     starting at the configured defaults.
  2. LIMIT — the chest lid, released open, closes under gravity and stops at its lower limit; the welded root stays.
  3. SPRING — the crate lid settles where its spring balances gravity, and its free root lands, its contact sensor
     reading its weight.
  4. TORQUE — a torque applied to the crate lid joint shifts its spring equilibrium as predicted.
  5. WRITE — joint positions written through ``object_dof_pos`` read back after a step.
  6. ASSET DAMPING — the chest drawer, with no configured damping, slows at the rate its asset authors.
  7. SENSE — a ray cast hits the chest lid when it is open and misses it when closed.
  8. RESET — after the task's object reset and a step, moving joints are back at their defaults and near rest.

Exits 0 on success, non-zero with a message on failure.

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

from holosoma.config_types.scene import ArticulatedObjectConfig, SceneConfig
from holosoma.config_types.sensor import (
    CameraSensorConfig,
    ContactSensorConfig,
    ContactTargetConfig,
    CustomLidarRayPatternConfig,
    LidarSensorConfig,
    SensorMountConfig,
)
from tests.simulators._sim_harness import (
    build_run_sim_config,
    build_simulator,
    run_and_hard_exit,
    step,
    steps_for_seconds,
)

_ASSET = "holosoma/data/scene_objects/hinged_box/hinged_box"
LID_OPEN = 1.0  # rad
SPRING_REST = 0.8  # rad
SPRING_STIFFNESS = 0.5  # N m/rad
SETTLE_SECONDS = 2.0
LID_TORQUE = 0.1  # N m, opening

# Lid: 0.1 kg, centre of mass 0.15 m from the hinge along the lid and 0.005 m above it.
_LID_MASS, _LID_COM, _LID_LIFT, _GRAVITY = 0.1, 0.15, 0.005, 9.81
# Drawer: 0.05 kg on a slide whose damping is authored in the asset (N s/m).
_DRAWER_MASS, DRAWER_DAMPING = 0.05, 0.05
DRAWER_SPEED, DRAWER_SECONDS = 0.1, 0.2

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


SENSORS: dict[str, CameraSensorConfig | LidarSensorConfig | ContactSensorConfig] = {
    # A horizontal ray along +y through the chest's hinge line, above its base: it hits the lid only when it is open.
    "hinge_ray": LidarSensorConfig(
        mount=SensorMountConfig(target_kind="world", position=[-0.14, 0.5, 0.5]),
        pattern=CustomLidarRayPatternConfig(ray_directions=[[0.0, 1.0, 0.0]]),
        far=5.0,
    ),
    "crate_contact": ContactSensorConfig(sources=[ContactTargetConfig(target_kind="actor", target="crate")]),
}
HINGE_RAY_RANGE = 0.9  # m, from the sensor to the open lid's near face
_CRATE_MASS = 1.15  # kg, base + lid + drawer


def _spring_equilibrium(applied: float = 0.0) -> float:
    """Lid angle where the spring and ``applied`` torques balance the gravity torque about the hinge (bisection)."""

    def net_torque(q: float) -> float:
        lever = _LID_COM * math.cos(q) - _LID_LIFT * math.sin(q)
        return SPRING_STIFFNESS * (SPRING_REST - q) + applied - _LID_MASS * _GRAVITY * lever

    low, high = 0.0, 1.6
    for _ in range(60):
        mid = 0.5 * (low + high)
        low, high = (mid, high) if net_torque(mid) > 0 else (low, mid)
    return 0.5 * (low + high)


def _build(simulator: str, num_envs: int):
    config = build_run_sim_config(simulator, "empty", "g1-29dof", "terrain_locomotion_plane")
    config = dataclasses.replace(
        config,
        scene=SCENE,
        sensor=SENSORS,
        device=("cpu" if simulator == "mujoco" else "cuda:0"),
        training=dataclasses.replace(config.training, num_envs=num_envs),
    )
    return build_simulator(config, num_envs)[0]


def main() -> int:
    parser = argparse.ArgumentParser(description="Cross-backend articulated-object assertion harness.")
    parser.add_argument("--simulator", required=True, choices=["mujoco", "mjwarp", "isaacsim"])
    args = parser.parse_args()
    num_envs = 1 if args.simulator == "mujoco" else 2

    import torch

    from holosoma.envs.base_task.base_task import BaseTask

    sim = _build(args.simulator, num_envs)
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
    chest, crate = sim.object_state_names.index("chest"), sim.object_state_names.index("crate")
    chest_root = sim.object_root_states[:, chest, :7].clone()
    spawn_z = sim.object_root_states[:, crate, 2].clone()
    step(sim, steps_for_seconds(sim, SETTLE_SECONDS))
    chest_lid = sim.object_dof_pos("chest")[:, 0]
    crate_lid = sim.object_dof_pos("crate")[:, 1]
    crate_z = sim.object_root_states[:, crate, 2]
    equilibrium = _spring_equilibrium()
    print(f"  LIMIT chest lid {chest_lid.tolist()}; SPRING crate lid {crate_lid.tolist()} (expected {equilibrium:.4f})")
    print(f"  SPRING crate root z {spawn_z.tolist()} -> {crate_z.tolist()}")
    chest_drift = (sim.object_root_states[:, chest, :7] - chest_root).abs().max().item()
    if chest_drift > 1e-4:
        failures.append(f"welded chest root moved by {chest_drift}")
    if not bool((chest_lid.abs() < 0.02).all()):
        failures.append(f"chest lid did not close onto its limit: {chest_lid.tolist()}")
    if not bool(((crate_lid - equilibrium).abs() < 0.02).all()):
        failures.append(f"crate lid settled at {crate_lid.tolist()}, spring equilibrium is {equilibrium:.4f}")
    if not bool(((crate_z - 0.05).abs() < 0.01).all()):
        failures.append(f"crate root did not land on the ground: z {crate_z.tolist()}")

    crate_force = sim.get_contact_data("crate_contact").reshape(num_envs, 3)
    print(f"  SPRING crate contact force {crate_force.tolist()}")
    if not bool(((crate_force[:, 2] - _CRATE_MASS * _GRAVITY).abs() < 0.2).all()):
        failures.append(f"crate contact force {crate_force.tolist()}, its weight is {_CRATE_MASS * _GRAVITY:.2f} N")

    # 4. TORQUE: an applied joint torque shifts the spring equilibrium; the crate lists the lid second.
    sim.apply_object_torques_by_names("crate", {"lid_hinge": LID_TORQUE})
    step(sim, steps_for_seconds(sim, SETTLE_SECONDS))
    torqued_lid = sim.object_dof_pos("crate")[:, 1]
    torqued_equilibrium = _spring_equilibrium(LID_TORQUE)
    print(f"  TORQUE crate lid {torqued_lid.tolist()} (expected {torqued_equilibrium:.4f})")
    if not bool(((torqued_lid - torqued_equilibrium).abs() < 0.02).all()):
        failures.append(f"torqued crate lid settled at {torqued_lid.tolist()}, expected {torqued_equilibrium:.4f}")
    sim.apply_object_torques_by_names("crate", {"lid_hinge": 0.0})

    # 5. WRITE
    written = torch.tensor([0.5, 0.05], device=sim.sim_device)
    sim.object_dof_pos("chest")[:] = written
    sim.object_dof_vel("chest")[:] = 0.0
    step(sim, 1)
    read = sim.object_dof_pos("chest")
    print(f"  WRITE chest wrote {written.tolist()}, read {read.tolist()}")
    if not torch.allclose(read, written.expand_as(read), atol=5e-3):
        failures.append(f"chest joints read {read.tolist()} after writing {written.tolist()}")

    # 6. ASSET DAMPING: the chest's drawer has no configured damping, so it keeps the asset's.
    sim.object_dof_pos("chest")[:, 1] = 0.02
    sim.object_dof_vel("chest")[:] = 0.0
    sim.object_dof_vel("chest")[:, 1] = DRAWER_SPEED
    step(sim, steps_for_seconds(sim, DRAWER_SECONDS))
    drawer_vel = sim.object_dof_vel("chest")[:, 1]
    expected_vel = DRAWER_SPEED * math.exp(-DRAWER_DAMPING / _DRAWER_MASS * DRAWER_SECONDS)
    print(f"  ASSET DAMPING chest drawer {drawer_vel.tolist()} m/s (expected {expected_vel:.4f})")
    if not bool(((drawer_vel - expected_vel).abs() < 0.004).all()):
        failures.append(f"chest drawer slowed to {drawer_vel.tolist()} m/s, asset damping predicts {expected_vel:.4f}")

    # 7. SENSE: a ray cast follows the lid link.
    for angle, expected_range in ((1.5, HINGE_RAY_RANGE), (0.0, math.inf)):
        sim.object_dof_pos("chest")[:, 0] = angle
        sim.object_dof_vel("chest")[:] = 0.0
        step(sim, 1)
        sim.render_sensors()
        ray = sim.get_lidar_data("hinge_ray", "ranges").flatten()
        print(f"  SENSE chest lid {angle} rad: ray range {ray.tolist()}")
        if not bool(torch.isclose(ray, torch.full_like(ray, expected_range), atol=0.01).all()):
            failures.append(f"ray to the chest lid at {angle} rad read {ray.tolist()}, expected {expected_range}")

    # 8. RESET: from moving joints away from their defaults, the reset must reach the physics.
    for name in defaults:
        sim.object_dof_vel(name)[:] = 2.0
    task = BaseTask.__new__(BaseTask)
    task.simulator, task.device, task.num_envs = sim, sim.sim_device, num_envs
    task._reset_objects_callback(torch.arange(num_envs, device=sim.sim_device))
    step(sim, 1)
    for name, default in defaults.items():
        pos, vel = sim.object_dof_pos(name), sim.object_dof_vel(name)
        print(f"  RESET {name}: {pos.tolist()} at {vel.tolist()}")
        if not torch.allclose(pos, default.expand_as(pos), atol=5e-3) or bool(vel.abs().gt(0.5).any()):
            failures.append(f"{name} reset to {pos.tolist()} / {vel.tolist()}, expected {default.tolist()} at rest")

    if failures:
        for failure in failures:
            print(f"FAIL: {failure}")
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    run_and_hard_exit(main)
