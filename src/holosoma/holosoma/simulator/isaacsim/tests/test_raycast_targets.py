"""Isaac-SDK-free ray-cast target helpers: target assembly and robot mesh poses."""

from __future__ import annotations

from math import sqrt
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from holosoma.simulator.isaacsim.raycast_targets import (
    RobotMeshPoses,
    _is_path_at_or_below,
    assemble_default_mesh_prim_paths,
    enabled_collision_prims,
    matching_geometry_paths,
)

pytestmark = pytest.mark.no_sim


# --- Target-list assembly


def test_path_boundary_does_not_match_prefix_siblings() -> None:
    root = "/World/envs/env_0/Robot"

    assert _is_path_at_or_below(root, root)
    assert _is_path_at_or_below(f"{root}/torso/visual", root)
    assert not _is_path_at_or_below("/World/envs/env_0/RobotArm/visual", root)


def test_exact_mesh_and_regex_paths_resolve_inside_usd_instances() -> None:
    Usd = pytest.importorskip("pxr.Usd")
    UsdGeom = pytest.importorskip("pxr.UsdGeom")
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/Asset")
    UsdGeom.Cube.Define(stage, "/Asset/Panel")
    UsdGeom.Cube.Define(stage, "/Asset/Floor")
    UsdGeom.Sphere.Define(stage, "/Asset/Sphere")
    for env in range(2):
        instance = UsdGeom.Xform.Define(stage, f"/World/envs/env_{env}/room").GetPrim()
        instance.GetReferences().AddInternalReference("/Asset")
        instance.SetInstanceable(True)

    first = "/World/envs/env_0/room/Panel"
    assert stage.GetPrimAtPath(first).IsInstanceProxy()
    assert matching_geometry_paths(stage, first, {"Cube"}) == {first}
    assert matching_geometry_paths(stage, "/World/envs/env_.*/room/Panel", {"Cube"}) == {
        first,
        "/World/envs/env_1/room/Panel",
    }
    assert matching_geometry_paths(stage, "/World/envs/env_1/room", {"Cube"}) == {
        "/World/envs/env_1/room/Panel",
        "/World/envs/env_1/room/Floor",
    }


def test_robot_filter_omits_robot_discovery_but_retains_ground_and_scene_actors() -> None:
    def unexpected_robot_discovery(_excluded_link: str | None) -> list[str]:
        raise AssertionError("whole-robot filter still enumerated robot mesh targets")

    paths = assemble_default_mesh_prim_paths(
        excluded_target=("robot", ""),
        has_terrain=True,
        robot_mesh_prim_paths=unexpected_robot_discovery,
        actor_names=["box", "robot_decoy"],
        discover_mesh_prim_paths=lambda _source, expression: [f"{expression}/visual"],
    )

    assert paths == [
        "/World/ground",
        "/World/envs/env_.*/box/visual",
        "/World/envs/env_.*/robot_decoy/visual",
    ]


def test_robot_link_filter_keeps_existing_single_owner_discovery() -> None:
    exclusions = []

    def robot_discovery(excluded_link: str | None) -> list[str]:
        exclusions.append(excluded_link)
        return ["/World/envs/env_.*/Robot/torso/visual"]

    paths = assemble_default_mesh_prim_paths(
        excluded_target=("robot_link", "head_link"),
        has_terrain=True,
        robot_mesh_prim_paths=robot_discovery,
        actor_names=["box"],
        discover_mesh_prim_paths=lambda _source, expression: [f"{expression}/visual"],
    )

    assert exclusions == ["head_link"]
    assert paths == [
        "/World/envs/env_.*/Robot/torso/visual",
        "/World/ground",
        "/World/envs/env_.*/box/visual",
    ]


def test_actor_filter_excludes_only_the_selected_scene_actor() -> None:
    paths = assemble_default_mesh_prim_paths(
        excluded_target=("actor", "shell"),
        has_terrain=True,
        robot_mesh_prim_paths=lambda _excluded_link: ["/World/envs/env_.*/Robot/visual"],
        actor_names=["shell", "target"],
        discover_mesh_prim_paths=lambda _source, expression: [f"{expression}/visual"],
    )

    assert paths == [
        "/World/envs/env_.*/Robot/visual",
        "/World/ground",
        "/World/envs/env_.*/target/visual",
    ]


def test_terrain_off_discovers_only_authored_targets() -> None:
    paths = assemble_default_mesh_prim_paths(
        excluded_target=("robot", ""),
        has_terrain=False,
        robot_mesh_prim_paths=lambda _excluded_link: ["/World/envs/env_.*/Robot/visual"],
        actor_names=["room"],
        discover_mesh_prim_paths=lambda _source, expression: [f"{expression}/floor"],
    )

    assert paths == ["/World/envs/env_.*/room/floor"]


# --- Robot mesh poses


def test_offsets_duplicate_body_bindings_and_unbound_slots() -> None:
    # Body 1 rotates +90 degrees around Z; two different meshes belong to it.
    sim = SimpleNamespace(
        rigid_body_pos_w=torch.tensor([[[10.0, 0.0, 0.0], [0.0, 20.0, 0.0]]]),
        rigid_body_quat_w=torch.tensor([[[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, sqrt(0.5), sqrt(0.5)]]]),
    )
    binding = RobotMeshPoses(
        target_paths=frozenset({"mesh_a", "mesh_b", "mesh_c"}),
        body_ids=torch.tensor([1, 0, 1]),
        mesh_slots=torch.tensor([1, 3, 4]),
        position_offsets=torch.tensor([[[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 1.0, 0.0]]]),
        orientation_offsets=torch.tensor(
            [[[sqrt(0.5), 0.0, 0.0, sqrt(0.5)], [0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]]]
        ),
    )
    positions = torch.full((1, 5, 3), -7.0)
    orientations = torch.full((1, 5, 4), -9.0)
    position_storage, orientation_storage = positions.data_ptr(), orientations.data_ptr()

    binding.update(sim, positions, orientations)  # type: ignore[arg-type]

    torch.testing.assert_close(
        positions[:, [1, 3, 4]], torch.tensor([[[0.0, 21.0, 0.0], [10.0, 2.0, 0.0], [-1.0, 20.0, 0.0]]])
    )
    # Rz(90) * Rx(90), returned in native wxyz order.
    torch.testing.assert_close(orientations[:, 1], torch.tensor([[0.5, 0.5, 0.5, 0.5]]))
    torch.testing.assert_close(orientations[:, 3], torch.tensor([[1.0, 0.0, 0.0, 0.0]]))
    torch.testing.assert_close(orientations[:, 4], torch.tensor([[sqrt(0.5), 0.0, 0.0, sqrt(0.5)]]))
    assert torch.all(positions[:, [0, 2]] == -7)
    assert torch.all(orientations[:, [0, 2]] == -9)
    assert positions.data_ptr() == position_storage
    assert orientations.data_ptr() == orientation_storage

    # refresh_sim_tensors replaces body tensors; cached bindings must reread them.
    sim.rigid_body_pos_w = sim.rigid_body_pos_w + 100.0
    binding.update(sim, positions, orientations)  # type: ignore[arg-type]
    torch.testing.assert_close(positions[:, 1], torch.tensor([[100.0, 121.0, 100.0]]))


def test_each_environment_uses_its_own_offset_and_body_state() -> None:
    sim = SimpleNamespace(
        rigid_body_pos_w=torch.tensor([[[1.0, 2.0, 3.0]], [[11.0, 12.0, 13.0]]]),
        rigid_body_quat_w=torch.tensor([[[0.0, 0.0, 0.0, 1.0]], [[0.0, 0.0, 1.0, 0.0]]]),
    )
    binding = RobotMeshPoses(
        target_paths=frozenset({"mesh"}),
        body_ids=torch.tensor([0]),
        mesh_slots=torch.tensor([0]),
        position_offsets=torch.tensor([[[1.0, 0.0, 0.0]], [[2.0, 0.0, 0.0]]]),
        orientation_offsets=torch.tensor([[[0.0, 0.0, 0.0, 1.0]], [[0.0, 0.0, 0.0, 1.0]]]),
    )
    positions, orientations = torch.zeros(2, 1, 3), torch.zeros(2, 1, 4)

    binding.update(sim, positions, orientations)  # type: ignore[arg-type]

    torch.testing.assert_close(positions, torch.tensor([[[2.0, 2.0, 3.0]], [[9.0, 12.0, 13.0]]]))
    torch.testing.assert_close(orientations, torch.tensor([[[1.0, 0.0, 0.0, 0.0]], [[0.0, 0.0, 0.0, 1.0]]]))


def test_collision_discovery_keeps_hidden_and_guide_prims() -> None:
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(stage, "/Room").GetPrim()
    hidden = UsdGeom.Cube.Define(stage, "/Room/Floor")
    hidden.CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
    hidden.CreatePurposeAttr().Set(UsdGeom.Tokens.guide)
    UsdPhysics.CollisionAPI.Apply(hidden.GetPrim())
    ceiling = UsdGeom.Cube.Define(stage, "/Room/Ceiling").GetPrim()
    UsdPhysics.CollisionAPI.Apply(ceiling).CreateCollisionEnabledAttr().Set(False)
    UsdGeom.Cube.Define(stage, "/Room/VisibleOnly")

    assert [str(prim.GetPath()) for prim in enabled_collision_prims(root)] == ["/Room/Floor"]


def test_heightfield_clone_has_its_own_collision_vertices() -> None:
    pytest.importorskip("pxr.Usd")
    from pxr import Usd, UsdGeom, UsdPhysics

    from holosoma.config_types.heightfield import RoughHeightfieldGeneratorConfig
    from holosoma.config_types.scene import HeightfieldConfig
    from holosoma.simulator.isaacsim.heightfield import author_heightfield_mesh, set_heightfield_variant
    from holosoma.simulator.shared.heightfield import heightfield_mesh, sample_heightfield

    config = HeightfieldConfig(generator=RoughHeightfieldGeneratorConfig(), position=(1.0, 2.0, 0.3))
    stage = Usd.Stage.CreateInMemory()
    name, seed = "ground", 4
    tile = heightfield_mesh(sample_heightfield(config, name, seed, 0), config.slope_threshold)
    source_path = author_heightfield_mesh(stage, "/World/envs/env_0/ground", tile, config.position)
    source = UsdGeom.Mesh.Get(stage, source_path)
    clone_env = stage.DefinePrim("/World/envs/env_7", "Xform")
    clone_env.GetInherits().AddInherit("/World/envs/env_0")

    set_heightfield_variant(stage, str(clone_env.GetPath()), name, config, seed, 7)
    clone = UsdGeom.Mesh.Get(stage, "/World/envs/env_7/ground/mesh")
    expected = heightfield_mesh(sample_heightfield(config, name, seed, 7), config.slope_threshold)
    np.testing.assert_allclose(np.asarray(source.GetPointsAttr().Get()), tile.vertices)
    np.testing.assert_allclose(np.asarray(clone.GetPointsAttr().Get()), expected.vertices)
    np.testing.assert_allclose(np.asarray(clone.GetExtentAttr().Get()), expected.bounds)
    np.testing.assert_array_equal(clone.GetFaceVertexIndicesAttr().Get(), source.GetFaceVertexIndicesAttr().Get())
    assert not np.array_equal(source.GetPointsAttr().Get(), clone.GetPointsAttr().Get())
    assert UsdPhysics.CollisionAPI(clone.GetPrim()).GetCollisionEnabledAttr().Get()
    assert UsdPhysics.MeshCollisionAPI(clone.GetPrim()).GetApproximationAttr().Get() == "none"
