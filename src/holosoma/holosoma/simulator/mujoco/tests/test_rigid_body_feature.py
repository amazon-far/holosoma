"""Tests for MuJoCo robot/scene-object element identification and body indexing.

Drive the real code against compiled ``MjSpec`` worlds (CPU, no GPU, no full-sim
spin-up): ``MujocoSceneManager._capture_spec_meta`` (the per-actor element inventory
recorded from each isolated spec before attach) and the derivations
``_set_robot_properties`` / ``_build_name_maps`` perform on it.

The erroneous behaviors guarded against:
- Identifying robot elements by ``name.startswith(robot_prefix)`` absorbs an object
  whose own prefix begins with the robot prefix: e.g. an object named ``"robot_decoy"``
  gets prefix ``"robot_decoy_"``, so its bodies all start with ``"robot_"`` and would be
  counted as robot bodies, inflating ``num_bodies`` / ``body_names``.
- A DOF filter that drops only freejoints/empty names counts any named internal
  (non-free) joint on an attached object as a robot DOF, inflating ``num_dof``.
"""

from __future__ import annotations

from typing import Any

import pytest

mujoco = pytest.importorskip("mujoco")

# MuJoCo ClassicBackend (CPU) only.
pytestmark = pytest.mark.mujoco_classic

from holosoma.simulator.mujoco.robot_addressing import build_name_maps, resolve_robot_body_ids  # noqa: E402
from holosoma.simulator.mujoco.scene_manager import ActorSpecMeta, MujocoSceneManager  # noqa: E402

# ---------------------------------------------------------------------------
# Helpers: build minimal actor specs and a compiled world, mirroring
# MujocoSceneManager.add_robot / add_rigid_object attach semantics.
# ---------------------------------------------------------------------------


def _make_actor_spec(root_body: str, dof_joint_name: str | None) -> mujoco.MjSpec:  # type: ignore[name-defined]
    """A single top-level free body, optionally with one named internal hinge DOF.

    Mirrors the asset shape MujocoSceneManager expects: exactly one top-level
    body with a freejoint (added if absent), plus an optional child on a named
    hinge to model an articulated object.
    """
    spec = mujoco.MjSpec()
    b = spec.worldbody.add_body(name=root_body)
    b.add_freejoint()
    b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.1, 0.1, 0.1])
    if dof_joint_name is not None:
        child = b.add_body(name=f"{root_body}_link")
        child.add_joint(name=dof_joint_name, type=mujoco.mjtJoint.mjJNT_HINGE)
        child.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.05, 0.05, 0.05])
    return spec


def _capture_meta(spec: mujoco.MjSpec, prefix: str, root_body: str) -> ActorSpecMeta:  # type: ignore[name-defined]
    return MujocoSceneManager._capture_spec_meta(spec, prefix, root_body)


def _build_world(object_name: str, object_dof_joint: str | None) -> tuple[Any, ActorSpecMeta, ActorSpecMeta]:
    """Attach a robot + one rigid object, returning (model, robot_meta, obj_meta).

    Replicates the add_robot/add_rigid_object attach + pre-attach capture order.
    """
    world = mujoco.MjSpec()
    world.copy_during_attach = True

    robot_spec = _make_actor_spec("pelvis", "hip_joint")
    robot_meta = _capture_meta(robot_spec, "robot_", "pelvis")
    world.attach(robot_spec, frame=world.worldbody.add_frame(), prefix="robot_")

    obj_prefix = f"{object_name}_"
    obj_spec = _make_actor_spec("baseLink", object_dof_joint)
    obj_meta = _capture_meta(obj_spec, obj_prefix, "baseLink")
    world.attach(obj_spec, frame=world.worldbody.add_frame(), prefix=obj_prefix)

    return world.compile(), robot_meta, obj_meta


# ---------------------------------------------------------------------------
# Metadata capture.
# ---------------------------------------------------------------------------


def test_capture_spec_meta_excludes_worldbody_and_freejoint() -> None:
    spec = _make_actor_spec("pelvis", "hip_joint")
    meta = _capture_meta(spec, "robot_", "pelvis")

    # Worldbody excluded; both real bodies captured.
    assert "world" not in meta.body_names
    assert set(meta.body_names) == {"pelvis", "pelvis_link"}
    # Only the named NON-free joint is a DOF; the freejoint is not captured.
    assert meta.dof_joint_names == ["hip_joint"]
    assert meta.prefix == "robot_"
    assert meta.root_body == "pelvis"


# ---------------------------------------------------------------------------
# Prefix collision: an object named "robot_*" must not leak bodies into the robot set.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("object_name", ["box", "robot_decoy"])
def test_prefix_collision_does_not_leak_bodies(object_name: str) -> None:
    """Robot body set is identical whether the object name collides or not."""
    model, robot_meta, _ = _build_world(object_name, object_dof_joint="lid_joint")

    # Robot bodies come from the recorded metadata, NOT name.startswith("robot_").
    assert set(robot_meta.body_names) == {"pelvis", "pelvis_link"}

    # The object's bodies never appear in the robot set, even for "robot_decoy"
    # whose prefixed bodies ("robot_decoy_baseLink") startswith "robot_".
    robot_prefixed = {f"robot_{n}" for n in robot_meta.body_names}
    object_bodies = {model.body(i).name for i in range(model.nbody)} - robot_prefixed - {"world"}
    assert robot_prefixed.isdisjoint(object_bodies)
    assert all(name.startswith(object_name) for name in object_bodies)


# ---------------------------------------------------------------------------
# A named internal object joint must not leak into robot DOFs.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("object_dof_joint", "expected_obj_dofs"), [("lid_joint", ["lid_joint"]), (None, [])])
def test_object_joint_does_not_leak_dof(object_dof_joint: str | None, expected_obj_dofs: list[str]) -> None:
    """An object's internal joint is captured under the object, never as a robot DOF."""
    _, robot_meta, obj_meta = _build_world("box", object_dof_joint=object_dof_joint)
    assert robot_meta.dof_joint_names == ["hip_joint"]
    assert obj_meta.dof_joint_names == expected_obj_dofs


# ---------------------------------------------------------------------------
# Gather-index validity.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("object_name", ["box", "robot_decoy"])
def test_robot_body_ids_gather_index_is_valid(object_name: str) -> None:
    """``resolve_robot_body_ids`` gathers exactly the robot's bodies, in ``body_names`` order.

    World and every object body are excluded, including an object whose prefix starts
    with the robot prefix.
    """
    model, robot_meta, _ = _build_world(object_name, object_dof_joint="lid_joint")
    clean_to_prefixed, _ = build_name_maps(robot_meta)
    body_ids = resolve_robot_body_ids(model, robot_meta.body_names, clean_to_prefixed)
    num_bodies = len(robot_meta.body_names)

    # World (id 0) is excluded; every gather id is a real, distinct model body.
    assert all(1 <= bid < model.nbody for bid in body_ids)
    assert len(set(body_ids)) == num_bodies

    # body_ids[i] is the model body named prefix+body_names[i].
    assert [model.body(bid).name for bid in body_ids] == [f"{robot_meta.prefix}{c}" for c in robot_meta.body_names]

    # The gather addresses a strict subset of the full physics tensor: world (id 0) and
    # every object body are outside the gather set, so num_bodies stays below model.nbody.
    all_ids = set(range(model.nbody))
    excluded = all_ids - set(body_ids)
    assert 0 in excluded  # world body never gathered
    assert num_bodies < model.nbody
    # Every excluded non-world body is an object body (its name does not map to a robot body).
    robot_prefixed = {f"{robot_meta.prefix}{clean}" for clean in robot_meta.body_names}
    for bid in excluded - {0}:
        assert model.body(bid).name not in robot_prefixed
