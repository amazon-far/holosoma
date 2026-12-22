"""Headless cross-backend assertion harness for ``simulator.contact_recorder``.

Settles the robot onto flat ground, then asserts the buffer's contract over one control step.
The properties are the ones a reward term reading the buffer depends on:

  1. SHAPE      — exactly ``control_decimation_steps`` frames wide, and ``recorded_forces``
                  exposes all of them once the control step completes.
  2. FILLED     — every slot is written; an unwritten slot's zero is indistinguishable from a
                  real zero-force sample.
  3. ORDERED    — slot i is written at substep i, not before, and not touched again.
  4. DISTINCT   — the slots are not all one frame. A tensor not re-fetched mid-step, or a sensor
                  whose update period is coarser than the physics step, yields one sample repeated.
  5. REWRITTEN  — the next control step writes every slot again, which is why the buffer needs no
                  clearing on reset: no pre-reset sample can survive into a reward.
  6. RESTARTS   — after a deliberately short step desyncs the slot index, FRAME_BEGIN re-anchors
                  slot 0 to the first substep of the control step, and ``recorded_forces`` narrows
                  to just that sample rather than exposing the previous step's slots.

"Written" is checked by poisoning the buffer with NaN first, rather than by looking for non-zero
forces: a slot is legitimately zero whenever the body is airborne at that substep.

The robot is unactuated, so it settles into a resting sprawl — sustained ground contact, with
enough solver jitter for consecutive substeps to differ.

Teardown on some backends can kill the process before stdout flushes and can corrupt the exit
code, so success is reported via an ``OK`` sentinel in ``--result-file`` followed by ``os._exit``
(the _run_harness.py contract, as in behavior_assert.py).

Usage:
  python contact_substep_assert.py --simulator mujoco                 # ClassicBackend, 1 env, cpu
  python contact_substep_assert.py --simulator mjwarp   --num-envs 4  # WarpBackend, cuda
  python contact_substep_assert.py --simulator isaacsim --num-envs 4  # IsaacSim, cuda
"""

from __future__ import annotations

import argparse
import dataclasses
import pathlib
import sys
from contextlib import AbstractContextManager, nullcontext
from unittest.mock import Mock, patch

import pytest

# tests/simulators/ has an isaacsim/ subpackage that would shadow the real IsaacSim package if it
# lands on sys.path[0] when run as a script — drop it (mirrors static_move_assert.py).
if sys.path and sys.path[0].endswith("tests/simulators"):
    sys.path.pop(0)

from tests.simulators._sim_harness import build_run_sim_config, launch_simulator, run_and_hard_exit

SETTLE_CONTROL_STEPS = 60
ROBOT = "g1-29dof"
TERRAIN = "terrain_locomotion_plane"


def _build(
    simulator: str,
    num_envs: int,
    device: str | None = None,
    *,
    disable_history: bool = False,
    with_ground_sensor: bool = False,
):
    """Build and prepare a sim with the robot dropped on flat ground (classic MuJoCo on CPU by default)."""
    import torch

    from holosoma.config_types.sensor import ContactSensorConfig, ContactTargetConfig

    simulator_args = ("--simulator.config.record-contact-substeps", "False") if disable_history else ()
    sensors = None
    if with_ground_sensor:
        sensors = {"ground": ContactSensorConfig(counterparts=[ContactTargetConfig(target_kind="terrain")])}
    config = build_run_sim_config(simulator, "empty", ROBOT, TERRAIN, simulator_args=simulator_args, sensors=sensors)
    config = dataclasses.replace(
        config,
        device=device or ("cpu" if simulator == "mujoco" else "cuda:0"),
        training=dataclasses.replace(config.training, num_envs=num_envs, headless=True),
    )

    sim, device, _ = launch_simulator(config, device=config.device)
    sim.set_headless(True)
    sim.setup()
    sim.setup_terrain()
    sim.load_assets()
    origins = torch.zeros(num_envs, 3, device=device)
    if num_envs > 1:
        origins[:, 0] = torch.arange(num_envs, device=device, dtype=torch.float32) * 8.0
    init_state = config.robot.init_state
    base_init = torch.tensor(init_state.root_state_list(), device=device)
    sim.create_envs(num_envs, origins, base_init)
    if disable_history:
        # State registration binds this provider during prepare_sim.
        sim._robot_contact_forces = Mock(wraps=sim._robot_contact_forces)
    sim.prepare_sim()
    return sim


def _check(sim, num_envs: int) -> tuple[list[str], list[str]]:
    """Run the checks. Returns (failures, report lines)."""
    import torch

    from holosoma.hooks import Phase

    decimation = sim.simulator_config.sim.control_decimation_steps
    recorder = sim.contact_recorder
    buffer = recorder.buffer  # never reallocated, so one binding stays valid
    failures = []

    # The recorder records on POST_STEP, which simulate_at_each_physics_step emits after the step.
    def physics_step():
        sim.simulate_at_each_physics_step()

    def control_step():
        sim.hooks.emit(Phase.FRAME_BEGIN)
        for _ in range(decimation):
            physics_step()

    want = (num_envs, decimation, sim.num_bodies, 3)
    if tuple(buffer.shape) != want:
        failures.append(f"SHAPE: {tuple(buffer.shape)} != {want}")

    for _ in range(SETTLE_CONTROL_STEPS):
        control_step()

    if tuple(recorder.recorded_forces.shape) != want:
        failures.append(f"SHAPE: recorded_forces {tuple(recorder.recorded_forces.shape)} != {want} after a full step")

    # Poison every slot first, so "written this control step" is exact (not "happens to be
    # non-zero"): a slot CAN legitimately be zero when the body is airborne, which is precisely the
    # zero/no-data conflation this buffer exists to avoid.
    buffer.fill_(float("nan"))

    # One control step, snapshotting after every substep, so ORDERED can see when each slot moves.
    sim.hooks.emit(Phase.FRAME_BEGIN)
    snapshots = []
    for _ in range(decimation):
        physics_step()
        snapshots.append(buffer.clone())

    for i in range(decimation):
        written_at_i = not snapshots[i][:, i].isnan().any()
        if not written_at_i:
            failures.append(f"ORDERED: slot {i} was not written at substep {i}")
        if i > 0 and not snapshots[i - 1][:, i].isnan().all():
            failures.append(f"ORDERED: slot {i} was written before substep {i}")
        for later in range(i + 1, decimation):
            if not torch.equal(snapshots[i][:, i], snapshots[later][:, i]):
                failures.append(f"ORDERED: slot {i} changed again at substep {later}")
                break

    final = snapshots[-1]
    force_magnitude = final.norm(dim=-1).sum(dim=-1)  # [num_envs, decimation]

    if bool(final.isnan().any()):
        failures.append(f"FILLED: some slot went unwritten; per-slot magnitude {force_magnitude.tolist()}")

    # Not "every consecutive pair differs": a fully settled robot could legitimately produce two
    # bitwise-equal substeps. The defect this guards against makes the WHOLE step one frame.
    distinct = sum(1 for i in range(decimation - 1) if not torch.equal(final[:, i], final[:, i + 1]))
    if decimation > 1 and distinct == 0:
        failures.append(f"DISTINCT: all {decimation} slots identical — the same frame recorded every substep")

    buffer.fill_(float("nan"))
    control_step()
    if bool(buffer.isnan().any()):
        failures.append("REWRITTEN: a slot survived unwritten into the next control step")

    # RESTARTS — deliberately desync the slot index with a short step, then check FRAME_BEGIN
    # re-anchors slot 0 to the first substep. Without this the index only stays phase-aligned
    # because the decimation divides evenly, so a dead frame-begin hook would go unnoticed.
    if decimation > 1:
        for _ in range(decimation - 1):
            physics_step()
        buffer.fill_(float("nan"))
        sim.hooks.emit(Phase.FRAME_BEGIN)
        physics_step()
        if bool(buffer[:, 0].isnan().any()):
            failures.append("RESTARTS: FRAME_BEGIN did not re-anchor the next substep to slot 0")
        for i in range(1, decimation):
            if not bool(buffer[:, i].isnan().all()):
                failures.append(f"RESTARTS: slot {i} was written instead of slot 0 after FRAME_BEGIN")
                break
        # The poisoned slots are still in the allocation, so a mid-step read must not reach them.
        if tuple(recorder.recorded_forces.shape)[1] != 1:
            failures.append(f"RESTARTS: recorded_forces is {recorder.recorded_forces.shape[1]} wide after 1 substep")

    report = [
        f"num_envs={num_envs} decimation={decimation} num_bodies={sim.num_bodies}",
        f"per-slot |force| (env 0): {[round(v, 2) for v in force_magnitude[0].tolist()]}",
        f"distinct consecutive slot pairs: {distinct}/{max(decimation - 1, 0)}",
    ]
    return failures, report


def _check_disabled(sim, *, with_ground_sensor: bool) -> None:
    import torch

    from holosoma.hooks import Phase

    extraction: AbstractContextManager[Mock | None] = nullcontext()
    if not with_ground_sensor:
        # Classic teleop with no sensors must skip even direct native force extraction.
        import mujoco

        extraction = patch.object(mujoco, "mj_contactForce", wraps=mujoco.mj_contactForce)

    with extraction as native_read:
        for _ in range(SETTLE_CONTROL_STEPS):
            sim.hooks.emit(Phase.FRAME_BEGIN)
            for _ in range(sim.simulator_config.sim.control_decimation_steps):
                sim.simulate_at_each_physics_step()

        with pytest.raises(RuntimeError, match="Contact history is disabled"):
            _ = sim.contact_recorder.recorded_forces

        sim._robot_contact_forces.assert_not_called()
        if native_read is not None:
            native_read.assert_not_called()
        forces = sim.contact_forces[:]
        sim._robot_contact_forces.assert_called_once()
        if native_read is not None:
            native_read.assert_called()

    if with_ground_sensor:
        # The floor is the only external contact. Its normal force equals the total vertical force.
        ground_force_z = sim.get_contact_data("ground")[:, 0, 2]
        assert (ground_force_z > 10).all(), ground_force_z
        torch.testing.assert_close(forces.sum(dim=1)[:, 2], ground_force_z, atol=1.0, rtol=0.05)
    else:
        expected = sim.backend.contact_pairs().body_forces[:, sim.body_ids]
        assert (expected.sum(dim=1)[:, 2] > 10).all(), expected
        torch.testing.assert_close(forces, expected)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--simulator", required=True, choices=["mujoco", "mjwarp", "isaacsim"])
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--disable-history", action="store_true")
    parser.add_argument("--with-ground-sensor", action="store_true")
    parser.add_argument("--result-file", default=None)
    args, _ = parser.parse_known_args()
    sys.argv = [sys.argv[0]]  # AppLauncher re-parses argv

    sim = _build(
        args.simulator, args.num_envs, disable_history=args.disable_history, with_ground_sensor=args.with_ground_sensor
    )
    failures: list[str]
    if args.disable_history:
        _check_disabled(sim, with_ground_sensor=args.with_ground_sensor)
        failures, report = [], ["OK: on-demand force reads available with contact history off"]
    else:
        failures, report = _check(sim, args.num_envs)
        if not failures:
            report.append("OK: shape, filled, ordered, distinct, rewritten, restarts")

    lines = [f"==== contact_recorder on {args.simulator} ====", *report]
    lines += [f"FAIL {failure}" for failure in failures]
    print("\n".join(lines), flush=True)
    if args.result_file and not failures:
        pathlib.Path(args.result_file).write_text("OK")
    return 1 if failures else 0


if __name__ == "__main__":
    # Hard-exit past teardown: IsaacLab's stop handler re-enters render() and wedges there, so a
    # normal return (or SimulationApp.close()) never reaches process exit.
    run_and_hard_exit(main)
