"""Assert fixed-base spawn, stepping, root-pose writes, joint-state writes, and prismatic actuation.

The welded root stays stationary during stepping while articulated joints respond to gravity and torque.
Explicit root-pose writes move the robot and preserve its joint state.
Nonzero root velocity raises before the pose changes."""

from __future__ import annotations

import argparse
import dataclasses
import sys
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

# tests/simulators/ has an isaacsim/ subpackage that would shadow the real IsaacSim package if it
# lands on sys.path[0] when run as a script -- drop it (mirrors the sibling harnesses).
if sys.path and sys.path[0].endswith("tests/simulators"):
    sys.path.pop(0)

from holosoma.config_types.scene import ObjectConfig, SceneConfig
from holosoma.config_types.simulator import ISAACLAB_NAMES, canonical_simulator_name
from holosoma.utils.simulator_config import SimulatorType
from tests.simulators import _robot_presets
from tests.simulators._sim_harness import (
    build_run_sim_config,
    launch_simulator,
    run_and_hard_exit,
    steps_for_seconds,
)

if TYPE_CHECKING:
    import torch

# Autotools-convention skip exit code; kept in sync with ``_run_harness.SKIP_EXIT_CODE``.
SKIP_EXIT_CODE = 77

ROBOT_KEY = "test-arm-fixed"
ENV_SPACING = 5.0  # metres between env origins along x (num_envs > 1)
# One static box per env for the MIXED check, on the world -x side of the base. The arm (base at z 0.5,
# yawed 90 deg) reaches ~0.63 m along +y and droops downward, so nothing touches the pillar.
PILLAR = "pillar"
PILLAR_POSITION = [-0.6, 0.0, 0.15]
_SMALL_BOX = "holosoma/data/scene_objects/boxes/small_box.urdf"
_SMALL_BOX_USD = "holosoma/data/scene_objects/boxes/small_box.usda"
PILLAR_SCENE = SceneConfig(
    objects={PILLAR: ObjectConfig(urdf_file=_SMALL_BOX, usd_file=_SMALL_BOX_USD, position=PILLAR_POSITION, fixed=True)}
)
MIXED_DZ = 0.5

POSE_ATOL = 1e-5  # agreement between the spawn pose and every read path
STAY_ATOL = 1e-6  # base pose drift over the zero-torque window
TIP_STILL_ATOL = 5e-3  # tip creep allowed across a same-pose write (IsaacSim steps physics to refresh reads)
FREEFALL_SECONDS = 1.0
TIP_DROP_MIN = 0.01  # metres the tip must fall in FREEFALL_SECONDS
TELEPORT_DZ = 0.5
DOF_TARGET = [0.3, -0.3, 0.02]  # [shoulder rad, elbow rad, slide m]
DOF_ATOL = 5e-2
SLIDE_FORCE = 2.0  # N on slide_joint
SLIDE_SECONDS = 0.3
SLIDE_MIN, SLIDE_MAX = 0.01, 0.055  # joint range is [0, 0.05]; 5 mm soft-limit slack
HOLD_KP, HOLD_KD = 20.0, 1.0  # harness-side PD hold on the hinge joints while the slider is driven
# PhysX refreshes its read cache on a simulation step.
PHYSX_REFRESH_STEPS = 2


def _build(simulator: str, num_envs: int) -> tuple[Any, Any]:
    """Build the sim (bridge + gantry off) with the fixed arm and the static pillar. Returns ``(sim, config)``."""
    _robot_presets.register()
    config = build_run_sim_config(simulator, "empty", ROBOT_KEY, "terrain_locomotion_plane")
    device = "cpu" if simulator == "mujoco" else "cuda:0"
    config = dataclasses.replace(
        config,
        device=device,
        scene=PILLAR_SCENE,
        training=dataclasses.replace(config.training, num_envs=num_envs),
    )
    env, device, _app = launch_simulator(config, device=device)
    import torch

    sim = env
    sim.set_headless(True)
    sim.setup()
    sim.setup_terrain()
    sim.load_assets()
    origins = torch.zeros(num_envs, 3, device=device)
    if num_envs > 1:
        origins[:, 0] = torch.arange(num_envs, device=device, dtype=torch.float32) * ENV_SPACING
    base_init = torch.tensor(config.robot.init_state.root_state_list(), device=device, dtype=torch.float32)
    sim.create_envs(num_envs, origins, base_init)
    sim.prepare_sim()
    return sim, config


def _fmt(t: torch.Tensor) -> list[float]:
    return [round(float(v), 4) for v in t.reshape(-1)]


class _Arm:
    """Live-sim accessors shared by the checks: expected spawn state, root/DOF/tip reads, torque loops."""

    def __init__(self, sim: Any, config: Any) -> None:
        import torch

        self.torch = torch
        self.sim = sim
        self.num_envs = int(sim.num_envs)
        self.num_dof = int(sim.num_dof)
        self.env_ids = torch.arange(self.num_envs, device=sim.sim_device)
        self.base_idx = sim.find_rigid_body_indice("base_link")
        self.tip_idx = sim.find_rigid_body_indice("slider")
        self.is_isaacsim = sim.get_simulator_type() is SimulatorType.ISAACSIM
        self.effort = sim.get_dof_limits_properties()[2].to(device=sim.sim_device, dtype=torch.float32)
        init = config.robot.init_state
        # Expected [num_envs, 13]: world position (the backend's live env origins: IsaacSim lays envs out
        # on its own grid and ignores the passed ones), xyzw quaternion, zero velocity.
        origins = torch.as_tensor(sim.env_origins, device=sim.sim_device, dtype=torch.float32)[: self.num_envs]
        self.spawn = torch.zeros(self.num_envs, 13, device=sim.sim_device)
        self.spawn[:, :3] = torch.tensor(init.position, device=sim.sim_device) + origins
        self.spawn[:, 3:7] = torch.tensor(init.orientation_xyzw, device=sim.sim_device)

    def root(self) -> torch.Tensor:
        """``robot_root_states`` rows for every env, ``[num_envs, 13]``."""
        return self.sim.robot_root_states[self.env_ids].clone()

    def dof_pos(self) -> torch.Tensor:
        return self.sim.dof_pos[self.env_ids].clone()

    def body_pos(self, body_idx: int) -> torch.Tensor:
        """World position of one robot body per env after a tensor refresh, ``[num_envs, 3]``."""
        self.sim.refresh_sim_tensors()
        return self.sim.rigid_body_pos_w[self.env_ids, body_idx].clone()

    def zero_torques(self) -> torch.Tensor:
        return self.torch.zeros(self.num_envs, self.num_dof, device=self.sim.sim_device)

    def hold_torques(self, hold_q: torch.Tensor, slide_force: float) -> torch.Tensor:
        """PD-hold the two hinge joints at ``hold_q`` and push the slider with ``slide_force`` (N)."""
        q = self.sim.dof_pos[self.env_ids]
        qd = self.sim.dof_vel[self.env_ids]
        torques = self.zero_torques()
        torques[:, :2] = -HOLD_KP * (q[:, :2] - hold_q) - HOLD_KD * qd[:, :2]
        torques[:, 2] = slide_force
        return torques.clamp(-self.effort, self.effort)

    def run_steps(self, n_steps: int, torques: Callable[[], torch.Tensor]) -> None:
        """Advance ``n_steps`` physics steps, applying ``torques()`` before each; refresh at the end."""
        for _ in range(n_steps):
            self.sim.refresh_sim_tensors()
            self.sim.apply_torques_at_dof(torques())
            self.sim.simulate_at_each_physics_step()
        self.sim.refresh_sim_tensors()

    def run(self, seconds: float, torques: Callable[[], torch.Tensor]) -> None:
        self.run_steps(steps_for_seconds(self.sim, seconds), torques)

    def settle_reads(self) -> None:
        """Refresh Isaac Lab poses after a write."""
        if self.is_isaacsim:
            if self.sim.backend.uses_newton:
                self.sim.forward_kinematics()
            else:
                self.run_steps(PHYSX_REFRESH_STEPS, self.zero_torques)

    def write_dof_pos(self, target: torch.Tensor) -> None:
        """``set_dof_state_tensor_robots`` with zero velocity, in each backend's expected layout."""
        states = self.torch.zeros(self.num_envs, self.num_dof, 2, device=self.sim.sim_device)
        states[..., 0] = target
        if self.is_isaacsim:
            self.sim.set_dof_state_tensor_robots(self.env_ids, states)  # 3D [num_envs, num_dof, 2]
        else:
            self.sim.set_dof_state_tensor_robots(self.env_ids, states.reshape(-1, 2))  # [num_envs*num_dof, 2]


def _base_unchanged(arm: _Arm, root_before: torch.Tensor, base_before: torch.Tensor, action: str) -> list[str]:
    """Both the root-state mirror and the base body's physics position must still equal the ``*_before`` reads."""
    torch = arm.torch
    fails: list[str] = []
    if not torch.allclose(arm.root(), root_before, atol=STAY_ATOL):
        fails.append(f"{action} moved the base: {_fmt(root_before)} -> {_fmt(arm.root())}")
    # robot_root_states is a mirror on MuJoCo; the base body's physics position is the real check.
    base_after = arm.body_pos(arm.base_idx)
    if not torch.allclose(base_after, base_before, atol=STAY_ATOL):
        fails.append(f"{action} moved the base body: {_fmt(base_before)} -> {_fmt(base_after)}")
    return fails


def _root_write_refused(arm: _Arm, label: str, exc: NotImplementedError) -> list[str]:
    """Report an unsupported root-pose write as a harness failure."""
    return [f"{label} raised NotImplementedError: {exc}"]


def _check_same_pose(arm: _Arm) -> list[str]:
    """Writing the current pose back (quaternion negated: the same rotation) with zero velocity is a no-op."""
    torch, sim = arm.torch, arm.sim
    root_before, base_before, tip_before = arm.root(), arm.body_pos(arm.base_idx), arm.body_pos(arm.tip_idx)
    target = root_before.clone()
    target[:, 3:7] = -root_before[:, 3:7]  # -q == q; root_pose_changed must treat it as the same pose
    target[:, 7:13] = 0.0
    try:
        sim.set_actor_root_state_tensor_robots(arm.env_ids, target)
    except NotImplementedError as exc:
        return [f"same-pose set_actor_root_state_tensor_robots raised NotImplementedError: {exc}"]
    arm.settle_reads()
    sim.refresh_sim_tensors()
    fails = _base_unchanged(arm, root_before, base_before, "same-pose write")
    tip = arm.body_pos(arm.tip_idx)
    # The PhysX refresh steps allow small motion of the unsupported tip.
    if not torch.allclose(tip, tip_before, atol=TIP_STILL_ATOL):
        fails.append(f"same-pose write moved the tip: {_fmt(tip_before)} -> {_fmt(tip)}")
    print(f"  SAME-POSE root={_fmt(arm.root()[0, :3])} vel={_fmt(arm.root()[0, 7:])} ok={not fails}")
    return fails


def _check_root_velocity_rejected(arm: _Arm) -> list[str]:
    """MuJoCo and IsaacSim reject nonzero root velocity without applying the requested pose change."""
    sim = arm.sim
    root_before, base_before = arm.root(), arm.body_pos(arm.base_idx)
    fails: list[str] = []
    for column, velocity in enumerate([0.3, -0.3, 1e-12, -0.5, 0.5, -1e-12], start=7):
        target = root_before.clone()
        target[:, 2] += TELEPORT_DZ
        target[:, column] = velocity
        try:
            if arm.is_isaacsim:
                sim._state_adapter.write_robot_root_states(target, arm.env_ids)
            else:
                sim._write_root_states(arm.env_ids, target)
        except ValueError as exc:
            if "nonzero root velocity" not in str(exc):
                fails.append(f"root velocity column {column} raised an unexpected error: {exc}")
        else:
            fails.append(f"root velocity column {column} accepted nonzero velocity {velocity}")
        sim.refresh_sim_tensors()
        fails.extend(_base_unchanged(arm, root_before, base_before, f"rejected velocity column {column}"))
    print(f"  VELOCITY rejected all six root velocity components ok={not fails}")
    return fails


def _check_spawn(arm: _Arm) -> list[str]:
    torch, sim, spawn = arm.torch, arm.sim, arm.spawn
    fails: list[str] = []
    root = arm.root()
    if tuple(root.shape) != (arm.num_envs, 13):
        return [f"robot_root_states[env_ids] shape {tuple(root.shape)} != ({arm.num_envs}, 13)"]
    if not torch.allclose(root, spawn, atol=POSE_ATOL):
        fails.append(f"robot_root_states {_fmt(root)} != spawn {_fmt(spawn)}")
    unified = sim.all_root_states[sim.get_actor_indices(["robot"], arm.env_ids)]
    if not torch.allclose(unified, spawn, atol=POSE_ATOL):
        fails.append(f"all_root_states[robot] {_fmt(unified)} != spawn")
    by_name = sim.get_actor_states(["robot"], arm.env_ids)
    if not torch.allclose(by_name, spawn, atol=POSE_ATOL):
        fails.append(f"get_actor_states(['robot']) {_fmt(by_name)} != spawn")
    base_quat = sim.base_quat[arm.env_ids]
    if not torch.allclose(base_quat, spawn[:, 3:7], atol=POSE_ATOL):
        fails.append(f"base_quat {_fmt(base_quat)} != spawn quat {_fmt(spawn[:, 3:7])}")
    base_body = arm.body_pos(arm.base_idx)
    if not torch.allclose(base_body, spawn[:, :3], atol=POSE_ATOL):
        fails.append(f"rigid_body_pos_w[base_link] {_fmt(base_body)} != spawn position {_fmt(spawn[:, :3])}")
    for name in ("base_linear_acc",):
        view = getattr(sim, name, None)
        if view is None:
            if arm.is_isaacsim:
                print(f"  SPAWN {name} not exposed on this backend, skipped")
                continue
            fails.append(f"{name} missing: MuJoCo exposes it on a fixed base")
            continue
        values = view[arm.env_ids]
        if float(values.abs().max()) > POSE_ATOL:
            fails.append(f"{name} {_fmt(values)} != 0 for a welded base")
    print(f"  SPAWN root={_fmt(root[0])} envs={arm.num_envs} ok={not fails}")
    return fails


def _check_stays_put(arm: _Arm) -> list[str]:
    root0, base0, tip0, q0 = arm.root(), arm.body_pos(arm.base_idx), arm.body_pos(arm.tip_idx), arm.dof_pos()
    arm.run(FREEFALL_SECONDS, arm.zero_torques)
    tip1, q1 = arm.body_pos(arm.tip_idx), arm.dof_pos()
    drop = tip0[:, 2] - tip1[:, 2]
    dof_delta = (q1 - q0).abs().max(dim=1).values
    fails = _base_unchanged(arm, root0, base0, "zero torque")
    if not bool((drop > TIP_DROP_MIN).all()):
        fails.append(f"tip did not fall under gravity: drop {_fmt(drop)} (need > {TIP_DROP_MIN})")
    if not bool((dof_delta > 1e-3).all()):
        fails.append(f"dof_pos did not change under gravity: {_fmt(q0)} -> {_fmt(q1)}")
    print(f"  STAYS-PUT tip_drop={_fmt(drop)} dof={_fmt(q1[0])} ok={not fails}")
    return fails


def _check_teleport(arm: _Arm) -> list[str]:
    torch, sim = arm.torch, arm.sim
    q_before, tip_before, root_before = arm.dof_pos(), arm.body_pos(arm.tip_idx), arm.root()
    target = root_before.clone()
    target[:, 2] += TELEPORT_DZ
    target[:, 7:] = 0.0
    try:
        sim.set_actor_root_state_tensor_robots(arm.env_ids, target)
    except NotImplementedError as exc:
        return _root_write_refused(arm, "TELEPORT set_actor_root_state_tensor_robots", exc)
    arm.settle_reads()
    root, tip = arm.root(), arm.body_pos(arm.tip_idx)
    fails: list[str] = []
    if not torch.allclose(root[:, :7], target[:, :7], atol=POSE_ATOL):
        fails.append(f"teleported base pose {_fmt(root[:, :7])} != target {_fmt(target[:, :7])}")
    if float(root[:, 7:].abs().max()) > POSE_ATOL:
        fails.append(f"teleported base reports velocity {_fmt(root[:, 7:])}")
    if not torch.allclose(arm.dof_pos(), q_before, atol=DOF_ATOL):
        fails.append(f"teleport changed dof_pos: {_fmt(q_before)} -> {_fmt(arm.dof_pos())}")
    want = torch.tensor([0.0, 0.0, TELEPORT_DZ], device=sim.sim_device).expand(arm.num_envs, 3)
    if not torch.allclose(tip - tip_before, want, atol=2e-3):
        fails.append(f"tip displacement {_fmt(tip - tip_before)} != {_fmt(want[0])}")
    print(f"  TELEPORT base_z={_fmt(root[:, 2])} tip_dz={_fmt(tip[:, 2] - tip_before[:, 2])} ok={not fails}")
    return fails


def _check_mixed_write(arm: _Arm) -> list[str]:
    """Move the robot and static pillar together, preserving joint state and zero root velocity."""
    torch, sim = arm.torch, arm.sim
    names = ["robot", PILLAR]
    n = arm.num_envs
    before = sim.get_actor_states(names, arm.env_ids).clone()  # [2n, 13], name-major: robot rows then pillar rows
    tip_before = arm.body_pos(arm.tip_idx)
    target = before.clone()
    target[:, 2] += MIXED_DZ
    target[:n, 7:13] = 0.0
    try:
        sim.set_actor_states(names, arm.env_ids, target)
    except NotImplementedError as exc:
        fails = _root_write_refused(arm, "MIXED set_actor_states(['robot', pillar])", exc)
        after = sim.get_actor_states(names, arm.env_ids)
        if not torch.allclose(after, before, atol=POSE_ATOL):
            fails.append(f"refused mixed write still changed actor states: {_fmt(before)} -> {_fmt(after)}")
        if not torch.allclose(arm.body_pos(arm.tip_idx), tip_before, atol=TIP_STILL_ATOL):
            fails.append("refused mixed write moved the tip")
        print(f"  MIXED refused, pillar z={_fmt(after[n:, 2])} ok={not fails}")
        return fails
    arm.settle_reads()
    after = sim.get_actor_states(names, arm.env_ids)
    fails = []
    if not torch.allclose(after[:, :7], target[:, :7], atol=POSE_ATOL):
        fails.append(f"mixed write poses {_fmt(after[:, :7])} != target {_fmt(target[:, :7])}")
    if float(after[:n, 7:].abs().max()) > POSE_ATOL:
        fails.append(f"mixed write left a velocity on the welded base: {_fmt(after[:n, 7:])}")
    if not torch.allclose(arm.root()[:, :7], target[:n, :7], atol=POSE_ATOL):
        fails.append(f"robot_root_states {_fmt(arm.root()[:, :7])} != mixed-write robot pose")
    if not torch.allclose(arm.body_pos(arm.base_idx), target[:n, :3], atol=POSE_ATOL):
        fails.append(f"rigid_body_pos_w[base_link] {_fmt(arm.body_pos(arm.base_idx))} != mixed-write robot position")
    want = torch.tensor([0.0, 0.0, MIXED_DZ], device=sim.sim_device).expand(n, 3)
    if not torch.allclose(arm.body_pos(arm.tip_idx) - tip_before, want, atol=2e-3):
        fails.append(f"tip displacement {_fmt(arm.body_pos(arm.tip_idx) - tip_before)} != {_fmt(want[0])}")
    print(f"  MIXED base_z={_fmt(after[:n, 2])} pillar_z={_fmt(after[n:, 2])} ok={not fails}")
    return fails


def _check_unified_write(arm: _Arm) -> list[str]:
    torch, sim, spawn = arm.torch, arm.sim, arm.spawn
    target = spawn.clone()  # back to the spawn pose with zero velocity
    try:
        sim.set_actor_states(["robot"], arm.env_ids, target)
    except NotImplementedError as exc:
        return [f"set_actor_states(['robot']) to the spawn pose raised NotImplementedError: {exc}"]
    arm.settle_reads()
    fails: list[str] = []
    reads = (("get_actor_states", sim.get_actor_states(["robot"], arm.env_ids)), ("robot_root_states", arm.root()))
    for label, state in reads:
        if not torch.allclose(state[:, :7], spawn[:, :7], atol=POSE_ATOL):
            fails.append(f"{label} pose {_fmt(state[:, :7])} != written pose {_fmt(spawn[:, :7])}")
        if float(state[:, 7:].abs().max()) > POSE_ATOL:
            fails.append(f"{label} kept the written velocity {_fmt(state[:, 7:])}; a welded base must read zero")
    base_body = arm.body_pos(arm.base_idx)
    if not torch.allclose(base_body, spawn[:, :3], atol=POSE_ATOL):
        fails.append(f"rigid_body_pos_w[base_link] {_fmt(base_body)} != written position")
    print(f"  UNIFIED-WRITE base={_fmt(arm.root()[0, :3])} vel={_fmt(arm.root()[0, 7:])} ok={not fails}")
    return fails


def _check_dof_write(arm: _Arm) -> list[str]:
    torch, sim = arm.torch, arm.sim
    root_before, base_before = arm.root(), arm.body_pos(arm.base_idx)
    target = torch.tensor(DOF_TARGET, device=sim.sim_device).expand(arm.num_envs, arm.num_dof)
    arm.write_dof_pos(target)
    arm.run_steps(1, arm.zero_torques)
    q = arm.dof_pos()
    fails: list[str] = []
    if not torch.allclose(q, target, atol=DOF_ATOL):
        fails.append(f"dof_pos {_fmt(q)} != written {DOF_TARGET} (atol {DOF_ATOL})")
    fails += _base_unchanged(arm, root_before, base_before, "DOF write")
    print(f"  DOF-WRITE dof={_fmt(q[0])} ok={not fails}")
    return fails


def _check_prismatic(arm: _Arm) -> list[str]:
    torch, sim = arm.torch, arm.sim
    root_before, base_before = arm.root(), arm.body_pos(arm.base_idx)
    hold_q = torch.tensor(DOF_TARGET[:2], device=sim.sim_device)
    arm.run(SLIDE_SECONDS, lambda: arm.hold_torques(hold_q, SLIDE_FORCE))
    q_push = arm.dof_pos()[:, 2]
    arm.run(SLIDE_SECONDS, lambda: arm.hold_torques(hold_q, -SLIDE_FORCE))
    q_pull = arm.dof_pos()[:, 2]
    fails: list[str] = []
    if not bool(((q_push > SLIDE_MIN) & (q_push <= SLIDE_MAX)).all()):
        fails.append(f"+{SLIDE_FORCE} N left slide_joint at {_fmt(q_push)}, expected in ({SLIDE_MIN}, {SLIDE_MAX}]")
    if not bool(((q_push - q_pull) > SLIDE_MIN).all()):
        fails.append(f"-{SLIDE_FORCE} N did not retract slide_joint: {_fmt(q_push)} -> {_fmt(q_pull)}")
    fails += _base_unchanged(arm, root_before, base_before, "slider drive")
    print(f"  PRISMATIC push={_fmt(q_push)} pull={_fmt(q_pull)} ok={not fails}")
    return fails


def _check_per_env(arm: _Arm) -> list[str]:
    """Every env's base sits at its own origin (the backend's live layout) and the origins are distinct."""
    torch = arm.torch
    if arm.num_envs < 2:
        print("  PER-ENV n/a (single env)")
        return []
    base = arm.body_pos(arm.base_idx)  # [N, 3] from physics
    expected = arm.spawn[:, :3]  # init position + the backend's live env origins
    fails: list[str] = []
    if not torch.allclose(base, expected, atol=POSE_ATOL):
        fails.append(f"base positions {_fmt(base)} != origin + init position {_fmt(expected)}")
    xy = torch.round(base[:, :2] * 1000.0) / 1000.0
    if torch.unique(xy, dim=0).shape[0] != arm.num_envs:
        fails.append(f"base xy positions are not distinct across envs: {_fmt(xy)}")
    print(f"  PER-ENV base_xy={_fmt(xy)} ok={not fails}")
    return fails


_CHECKS: list[tuple[str, Callable[[_Arm], list[str]]]] = [
    ("SPAWN", _check_spawn),
    ("STAYS-PUT", _check_stays_put),
    ("SAME-POSE", _check_same_pose),
    ("VELOCITY", _check_root_velocity_rejected),
    ("TELEPORT", _check_teleport),
    ("MIXED", _check_mixed_write),
    ("UNIFIED-WRITE", _check_unified_write),
    ("DOF-WRITE", _check_dof_write),
    ("PRISMATIC", _check_prismatic),
    ("PER-ENV", _check_per_env),
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Cross-backend fixed-base robot assertion harness.")
    parser.add_argument(
        "--simulator", required=True, type=canonical_simulator_name, choices=["mujoco", "mjwarp", *ISAACLAB_NAMES]
    )
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--result-file", default=None, help="write 'OK' here after PASS (teardown-robust)")
    args = parser.parse_args()

    if args.simulator == "mujoco" and args.num_envs > 1:
        print("SKIP: MuJoCo ClassicBackend is single-env (use mjwarp for --num-envs > 1)")
        return SKIP_EXIT_CODE

    sim, config = _build(args.simulator, args.num_envs)
    print(
        f"[{args.simulator}] robot={config.robot.asset.robot_type} fixed_base={config.robot.asset.fix_base_link} "
        f"dof={sim.dof_names} bodies={sim.body_names} num_envs={args.num_envs} sim_dt={sim.sim_dt}"
    )
    fails: list[str] = []
    if not config.robot.asset.fix_base_link:
        fails.append(f"robot '{ROBOT_KEY}' resolved to a floating-base config (did _robot_presets.register() run?)")
    else:
        arm = _Arm(sim, config)
        for name, check in _CHECKS:
            fails.extend(f"{name}: {msg}" for msg in check(arm))

    if args.result_file:
        with open(args.result_file, "w") as fh:
            fh.write("OK" if not fails else "FAIL\n" + "\n".join(fails))
    if fails:
        for msg in fails:
            print(f"FAIL: {msg}")
        return 1
    print(f"FIXED-BASE OK: {args.simulator} ({args.num_envs} env(s)) -- welded base, live joints")
    return 0


if __name__ == "__main__":
    run_and_hard_exit(main)
