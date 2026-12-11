"""Live MuJoCo (ClassicBackend, CPU) integration test for object observation terms.

Drives the task-independent object-state observation terms through a REAL simulator and the
REAL ObservationManager, proving:
- the terms read live object state via the cached accessor and return base-frame state;
- the ObservationManager measures their variable (k*N) dimension at init with NO declared
  dim and NO validator and concatenates them into a group;
- a robot-only scene yields empty object terms (dim 0) without error.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("mujoco")

# MuJoCo ClassicBackend (CPU) only.
pytestmark = pytest.mark.mujoco_classic

from holosoma.config_types.observation import ObservationManagerCfg, ObsGroupCfg, ObsTermCfg  # noqa: E402
from holosoma.config_types.scene import RigidObjectConfig, SceneConfig  # noqa: E402
from holosoma.managers.observation.manager import ObservationManager  # noqa: E402
from holosoma.managers.observation.terms.objects import (  # noqa: E402
    object_ang_vel_b,
    object_lin_vel_b,
    object_pos_b,
    object_quat_b,
)
from holosoma.simulator.shared.object_registry import ObjectType  # noqa: E402
from tests.simulators.mujoco._build import base_task_shell, build_classic_sim, env_shell  # noqa: E402

SMALL_BOX = "holosoma/data/scene_objects/boxes/small_box.urdf"
_TERMS = "holosoma.managers.observation.terms.objects"


def _env(sim):
    return env_shell(sim, sim.num_envs)


def _obs_cfg():
    return ObservationManagerCfg(
        groups={
            "object_obs": ObsGroupCfg(
                concatenate=True,
                enable_noise=False,
                history_length=1,
                terms={
                    "object_pos_b": ObsTermCfg(func=f"{_TERMS}:object_pos_b"),
                    "object_quat_b": ObsTermCfg(func=f"{_TERMS}:object_quat_b"),
                    "object_lin_vel_b": ObsTermCfg(func=f"{_TERMS}:object_lin_vel_b"),
                    "object_ang_vel_b": ObsTermCfg(func=f"{_TERMS}:object_ang_vel_b"),
                },
            )
        }
    )


def test_object_obs_dim_measured_for_two_objects():
    """Two free bodies -> manager measures dim = 3+4+3+3 per object = 13*2 = 26, no validator."""
    scene = SceneConfig(
        rigid_objects={
            "free0": RigidObjectConfig(urdf_file=SMALL_BOX, position=[0.4, 0.0, 0.6]),
            "free1": RigidObjectConfig(urdf_file=SMALL_BOX, position=[0.4, 0.3, 0.6]),
        }
    )
    sim = build_classic_sim(scene)
    assert sim.object_registry.get_names_by_type(ObjectType.INDIVIDUAL) == ["free0", "free1"]

    mgr = ObservationManager(_obs_cfg(), _env(sim), "cpu")
    dims = mgr.get_obs_dims()
    # pos(3) + quat(4) + lin(3) + ang(3) = 13 per object, 2 objects.
    assert dims["object_obs"] == 13 * 2

    mgr.new_frame()
    obs = mgr.step()["object_obs"]
    assert obs.shape == (1, 26)
    assert torch.isfinite(obs).all()


def test_object_obs_empty_for_robot_only_scene():
    """Robot-only scene -> each object term is dim 0, group concatenates to 0, no error."""
    sim = build_classic_sim(SceneConfig())
    assert sim.object_registry.get_names_by_type(ObjectType.INDIVIDUAL) == []

    mgr = ObservationManager(_obs_cfg(), _env(sim), "cpu")
    assert mgr.get_obs_dims()["object_obs"] == 0
    mgr.new_frame()
    assert mgr.step()["object_obs"].shape == (1, 0)


# ----- base-frame transform correctness -----
#
# These set a KNOWN robot pose/yaw and KNOWN object state on the real sim, then call the
# observation terms directly and assert the base-frame result against the hand-computed
# world->base transform. The set/get actor-state path holds the written value without a physics
# step.


def _set_robot_pose(sim, pos, quat_xyzw):
    """Write the robot root pose (xyzw quat) on the live sim and flush to the backend."""
    sim.robot_root_states[:, :3] = torch.tensor(pos, device=sim.sim_device, dtype=torch.float32)
    sim.robot_root_states[:, 3:7] = torch.tensor(quat_xyzw, device=sim.sim_device, dtype=torch.float32)
    sim.forward_kinematics()


def _set_object_state(sim, name, pos, quat_xyzw=(0.0, 0.0, 0.0, 1.0), lin=(0, 0, 0), ang=(0, 0, 0)):
    """Write a free object's full 13-state (xyzw) on the live sim."""
    env_ids = torch.arange(sim.num_envs, device=sim.sim_device)
    st = torch.zeros(sim.num_envs, 13, device=sim.sim_device)
    st[:, :3] = torch.tensor(pos, device=sim.sim_device, dtype=torch.float32)
    st[:, 3:7] = torch.tensor(quat_xyzw, device=sim.sim_device, dtype=torch.float32)
    st[:, 7:10] = torch.tensor(lin, device=sim.sim_device, dtype=torch.float32)
    st[:, 10:13] = torch.tensor(ang, device=sim.sim_device, dtype=torch.float32)
    sim.set_actor_states([name], env_ids, st)


_YAW90_Z = (0.0, 0.0, 0.70710678, 0.70710678)  # +90 deg about Z, xyzw


def _single_box_sim(pos=(1.0, 2.0, 0.5)):
    return build_classic_sim(
        SceneConfig(rigid_objects={"box": RigidObjectConfig(urdf_file=SMALL_BOX, position=list(pos))})
    )


@pytest.mark.parametrize(
    ("robot_pos", "robot_quat", "obj_pos", "expected"),
    [
        pytest.param((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), (1.0, 2.0, 0.5), (1.0, 2.0, 0.5), id="identity_robot"),
        pytest.param((1.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), (2.0, 0.0, 0.0), (1.0, 0.0, 0.0), id="translated_robot"),
        pytest.param((0.0, 0.0, 0.0), _YAW90_Z, (1.0, 0.0, 0.0), (0.0, -1.0, 0.0), id="yawed_robot"),
    ],
)
def test_object_pos_b_world_to_base(robot_pos, robot_quat, obj_pos, expected):
    """Object position is relative to the robot root and rotated into the robot base frame."""
    sim = _single_box_sim()
    _set_robot_pose(sim, robot_pos, robot_quat)
    _set_object_state(sim, "box", obj_pos)
    pos_b = object_pos_b(_env(sim))
    assert torch.allclose(pos_b[0], torch.tensor(expected), atol=1e-4)


def test_object_quat_b_relative_orientation():
    """Robot and object both yawed +90 -> relative orientation is identity (up to sign)."""
    sim = _single_box_sim()
    _set_robot_pose(sim, (0.0, 0.0, 0.0), _YAW90_Z)
    _set_object_state(sim, "box", (1.0, 0.0, 0.0), quat_xyzw=_YAW90_Z)
    quat_b = object_quat_b(_env(sim))
    assert torch.allclose(quat_b[0].abs(), torch.tensor([0.0, 0.0, 0.0, 1.0]), atol=1e-4)


def test_object_lin_vel_b_rotated_not_root_relative():
    """Robot yawed +90, object lin-vel +x -> base-frame -y (rotated, NOT root-relative)."""
    sim = _single_box_sim()
    _set_robot_pose(sim, (0.0, 0.0, 0.0), _YAW90_Z)
    _set_object_state(sim, "box", (1.0, 0.0, 0.0), lin=(1.0, 0.0, 0.0))
    lv_b = object_lin_vel_b(_env(sim))
    assert torch.allclose(lv_b[0], torch.tensor([0.0, -1.0, 0.0]), atol=1e-3)


def test_object_ang_vel_b_yawed_robot_rotates_world_to_base():
    """Robot yawed +90 about Z, identity object, object ang-vel world +x -> base-frame -y."""
    sim = _single_box_sim()
    _set_robot_pose(sim, (0.0, 0.0, 0.0), _YAW90_Z)
    # Identity object orientation: the written ang-vel is the object's world-frame ang-vel.
    _set_object_state(sim, "box", (1.0, 0.0, 0.0), ang=(1.0, 0.0, 0.0))
    av_b = object_ang_vel_b(_env(sim))
    assert torch.allclose(av_b[0], torch.tensor([0.0, -1.0, 0.0]), atol=1e-3)


def _raw_freejoint_qvel(sim, name):
    """Read a free body's raw body-local freejoint angular velocity off the CPU backend.

    Bypasses get_actor_states so one side of the world<->local conversion is observed raw; a
    symmetric round-trip through the unified getter/setter would hide a missing rotation."""
    _, qvel_addr = sim._actor_freejoint_addrs(name)
    return torch.tensor(sim.backend.data.qvel[qvel_addr + 3 : qvel_addr + 6].copy(), dtype=torch.float32)


def _write_raw_freejoint_angvel(sim, name, ang_local):
    """Inject a RAW body-local angular velocity into the freejoint qvel, bypassing set_actor_states."""
    _, qvel_addr = sim._actor_freejoint_addrs(name)
    sim.backend.data.qvel[qvel_addr + 3 : qvel_addr + 6] = ang_local


def test_object_ang_vel_get_converts_body_local_to_world():
    """GET side of the boundary: a RAW body-local freejoint spin reads back WORLD-frame.

    The unified actor-state contract is world-frame for angular velocity; MuJoCo's freejoint
    qvel is body-local. A raw body-local spin (2,0,0) on an object yawed +90 about Z must read
    back as world (0,2,0).
    """
    sim = _single_box_sim()
    _set_robot_pose(sim, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))  # identity robot: base == world
    # Pose the object yawed +90 about Z (zero vel via the contract), then inject a RAW body-local spin.
    _set_object_state(sim, "box", (1.0, 0.0, 0.0), quat_xyzw=_YAW90_Z, ang=(0.0, 0.0, 0.0))
    _write_raw_freejoint_angvel(sim, "box", [2.0, 0.0, 0.0])  # body-local x-spin

    av_b = object_ang_vel_b(_env(sim))
    # body-x spin under a +90-Z object orientation is world +y; identity robot => base == world.
    assert torch.allclose(av_b[0], torch.tensor([0.0, 2.0, 0.0]), atol=1e-3)


def test_object_ang_vel_set_converts_world_to_body_local():
    """SET side of the boundary: a WORLD-frame angular velocity lands as the right BODY-LOCAL qvel.

    World ang-vel (0,2,0) set on an object yawed +90 about Z must land as raw body-local (2,0,0).
    """
    sim = _single_box_sim()
    _set_object_state(sim, "box", (1.0, 0.0, 0.0), quat_xyzw=_YAW90_Z, ang=(0.0, 2.0, 0.0))  # world ang
    raw_local = _raw_freejoint_qvel(sim, "box")
    assert torch.allclose(raw_local, torch.tensor([2.0, 0.0, 0.0]), atol=1e-3)


def test_object_pos_b_multi_object_not_scrambled():
    """Two objects keep their own world pose through the k*N reshape (object-major order)."""
    sim = build_classic_sim(
        SceneConfig(
            rigid_objects={
                "free0": RigidObjectConfig(urdf_file=SMALL_BOX, position=[0.4, 0.0, 0.6]),
                "free1": RigidObjectConfig(urdf_file=SMALL_BOX, position=[0.4, 0.3, 0.6]),
            }
        )
    )
    _set_robot_pose(sim, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
    _set_object_state(sim, "free0", (1.0, 0.0, 0.0))
    _set_object_state(sim, "free1", (0.0, 2.0, 0.0))
    pos_b = object_pos_b(_env(sim)).view(1, 2, 3)
    assert torch.allclose(pos_b[0, 0], torch.tensor([1.0, 0.0, 0.0]), atol=1e-4)
    assert torch.allclose(pos_b[0, 1], torch.tensor([0.0, 2.0, 0.0]), atol=1e-4)


def test_reset_objects_callback_noop_robot_only_scene():
    """BaseTask._reset_objects_callback no-ops cleanly on a robot-only scene (no free bodies)."""
    sim = build_classic_sim(SceneConfig())
    assert sim.object_registry.get_names_by_type(ObjectType.INDIVIDUAL) == []

    task = base_task_shell(sim)

    calls = []
    orig = sim.set_actor_states
    sim.set_actor_states = lambda *a, **_k: calls.append(a)  # type: ignore[method-assign]
    try:
        task._reset_objects_callback(torch.arange(sim.num_envs, device=sim.sim_device))
    finally:
        sim.set_actor_states = orig  # type: ignore[method-assign]
    assert calls == []  # robot-only scene -> no object writes
