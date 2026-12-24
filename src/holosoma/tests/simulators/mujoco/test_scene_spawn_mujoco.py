"""Live MuJoCo (ClassicBackend, CPU) scene-spawn tests.

Builds the real simulator and asserts the cross-backend spawn contract on MuJoCo:
- an arbitrary number of FREE bodies spawn, are addressable, and fall under gravity;
- STATIC bodies spawn welded (no joint), hold their configured pose, and are read-only;
- free and static bodies coexist in one scene.

Runs in the MuJoCo (hsmujoco) env. GPU/Warp + the Isaac backends are exercised by
separate suites / the tests/simulators/scene_spawn_assert.py harness.
"""

from __future__ import annotations

from dataclasses import replace
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")
mujoco = pytest.importorskip("mujoco")

# MuJoCo ClassicBackend (CPU) only.
pytestmark = pytest.mark.mujoco_classic

from holosoma.config_types.heightfield import (  # noqa: E402
    ChoiceHeightfieldGeneratorConfig,
    RoughHeightfieldGeneratorConfig,
    SmoothStairsHeightfieldGeneratorConfig,
    WeightedHeightfieldChoice,
)
from holosoma.config_types.plugin import RobotInitializationConfig, SceneHeightSensorConfig  # noqa: E402
from holosoma.config_types.randomization import RandomizationManagerCfg, RandomizationTermCfg  # noqa: E402
from holosoma.config_types.reward import RewardTermCfg  # noqa: E402
from holosoma.config_types.scene import (  # noqa: E402
    HeightfieldConfig,
    MujocoPhysicsConfig,
    ObjectConfig,
    ObjectPatternConfig,
    PhysicsConfig,
    SceneConfig,
    SceneFileConfig,
)
from holosoma.config_types.sensor import (  # noqa: E402
    ContactSensorConfig,
    ContactTargetConfig,
    CustomLidarRayPatternConfig,
    LidarBodyFilterConfig,
    LidarSensorConfig,
    MujocoRaycastTargetsConfig,
    RaycastTargetsConfig,
    SensorMountConfig,
)
from holosoma.config_values.loco.g1.experiment import g1_29dof  # noqa: E402
from holosoma.config_values.scene import slope_ground  # noqa: E402
from holosoma.config_values.terrain import terrain_off  # noqa: E402
from holosoma.config_values.wbt.g1.sensor import g1_head_d435i_raycast_depth  # noqa: E402
from holosoma.simulator.mujoco.mujoco import MuJoCo  # noqa: E402
from holosoma.simulator.shared.heightfield import sample_heightfield  # noqa: E402
from holosoma.simulator.shared.object_registry import ObjectType  # noqa: E402
from tests.simulators.mujoco._build import build_classic_sim, classic_run_sim_config  # noqa: E402

SMALL_BOX = "holosoma/data/scene_objects/boxes/small_box.urdf"
SMALL_BOX_XML = "holosoma/data/scene_objects/boxes/small_box.xml"
MULTIBODY_XML = "holosoma/data/scene_objects/multibody/multibody.xml"
STEPS = 40


def _build(objects):
    """Build a sim with the given standalone rigid objects."""
    return build_classic_sim(SceneConfig(objects=objects))


def _z(sim, name):
    return float(sim.get_actor_states([name], torch.arange(sim.num_envs, device=sim.sim_device))[0, 2])


@pytest.mark.parametrize("n_free", [1, 3, 5])
def test_arbitrary_free_bodies_spawn_and_fall(n_free):
    objs = {f"free{i}": ObjectConfig(urdf_file=SMALL_BOX, position=[0.4, 0.1 * i, 0.6]) for i in range(n_free)}
    sim = _build(objs)

    names = sim.object_registry.get_names_by_type(ObjectType.INDIVIDUAL)
    assert names == [f"free{i}" for i in range(n_free)]

    z0 = {n: _z(sim, n) for n in names}
    for _ in range(STEPS):
        sim.simulate_at_each_physics_step()
    for n in names:
        assert _z(sim, n) < z0[n] - 1e-3, f"{n} did not fall"


def test_static_body_holds_pose():
    sim = _build({"pillar": ObjectConfig(urdf_file=SMALL_BOX, position=[0.6, 0.0, 0.3], fixed=True)})

    assert sim.object_registry.get_names_by_type(ObjectType.SCENE) == ["pillar"]
    assert sim.object_registry.get_names_by_type(ObjectType.INDIVIDUAL) == []
    assert "pillar" not in sim.object_addrs  # static: no freejoint qpos slice

    z0 = _z(sim, "pillar")
    assert abs(z0 - 0.3) < 1e-3  # spawned at its configured height
    for _ in range(STEPS):
        sim.simulate_at_each_physics_step()
    assert abs(_z(sim, "pillar") - z0) < 1e-3  # stayed put


def test_xml_format_object_spawns_and_falls():
    """MuJoCo loads MJCF (xml_file) for rigid objects, not just urdf_file."""
    sim = _build({"xbox": ObjectConfig(xml_file=SMALL_BOX_XML, position=[0.4, 0.0, 0.6])})

    assert sim.object_registry.get_names_by_type(ObjectType.INDIVIDUAL) == ["xbox"]
    z0 = _z(sim, "xbox")
    for _ in range(STEPS):
        sim.simulate_at_each_physics_step()
    assert _z(sim, "xbox") < z0 - 1e-3, "xml-format object did not fall"


def test_configured_poses_precede_first_forward(monkeypatch):
    first_qpos = []
    forward = mujoco.mj_forward

    def observe(model, data):
        if not first_qpos:
            first_qpos.append(data.qpos.copy())
        return forward(model, data)

    monkeypatch.setattr(mujoco, "mj_forward", observe)
    obj = ObjectConfig(xml_file=SMALL_BOX_XML, position=[1, 2, 3], orientation=[0, 1, 0, 0])
    config = classic_run_sim_config(SceneConfig(objects={"box": obj}))
    with config.create_task() as task:
        for name, expected in (
            ("robot", [*config.robot.init_state.position, *config.robot.init_state.orientation]),
            ("box", [*obj.position, *obj.orientation]),
        ):
            addr = task.simulator.object_addrs[name]["qpos_addr"]
            assert first_qpos[0][addr : addr + 7] == pytest.approx(expected)


def test_xml_static_body_holds_pose():
    """A static (fixed=True) object loaded from MJCF (xml_file) holds its pose."""
    sim = _build({"xpillar": ObjectConfig(xml_file=SMALL_BOX_XML, position=[0.6, 0.0, 0.3], fixed=True)})

    assert sim.object_registry.get_names_by_type(ObjectType.SCENE) == ["xpillar"]
    assert "xpillar" not in sim.object_addrs  # static: no freejoint qpos slice
    z0 = _z(sim, "xpillar")
    for _ in range(STEPS):
        sim.simulate_at_each_physics_step()
    assert abs(_z(sim, "xpillar") - z0) < 1e-3  # stayed put


def test_usd_only_object_errors_clearly():
    """MuJoCo cannot load USD — a usd_file-only object must fail loud, not silently drop."""
    with pytest.raises(ValueError, match="(?i)usd"):
        _build({"usd_obj": ObjectConfig(usd_file="some/object.usd", position=[0.4, 0.0, 0.5])})


def test_free_and_static_mix():
    sim = _build(
        {
            "free0": ObjectConfig(urdf_file=SMALL_BOX, position=[0.4, 0.0, 0.6]),
            "free1": ObjectConfig(urdf_file=SMALL_BOX, position=[0.4, 0.3, 0.6]),
            "pillar": ObjectConfig(urdf_file=SMALL_BOX, position=[0.7, 0.0, 0.3], fixed=True),
        }
    )

    assert sim.object_registry.get_names_by_type(ObjectType.INDIVIDUAL) == ["free0", "free1"]
    assert sim.object_registry.get_names_by_type(ObjectType.SCENE) == ["pillar"]

    z0 = {n: _z(sim, n) for n in ("free0", "free1", "pillar")}
    for _ in range(STEPS):
        sim.simulate_at_each_physics_step()
    assert _z(sim, "free0") < z0["free0"] - 1e-3
    assert _z(sim, "free1") < z0["free1"] - 1e-3
    assert abs(_z(sim, "pillar") - z0["pillar"]) < 1e-3


def _x(sim, name):
    return float(sim.get_actor_states([name], torch.arange(sim.num_envs, device=sim.sim_device))[0, 0])


def _state(sim, name):
    """Full 13-vector actor state [pos(3), quat xyzw(4), lin_vel(3), ang_vel(3)] in env 0."""
    return sim.get_actor_states([name], torch.arange(sim.num_envs, device=sim.sim_device))[0]


def test_initial_velocity_takes_effect():
    """A free object configured with non-zero lin_vel + ang_vel reads its velocity back
    immediately AND integrates it: it translates along the gravity-free x/y axes with the
    right sign and its orientation actually changes (the spin is applied). A pure read-back
    could pass even if the sim ignored the value, so the post-step motion check is included.
    Identity initial orientation => world frame == body frame, so the config velocity matches
    MuJoCo's body-local qvel read-back directly."""
    lin, ang = [1.0, 0.5, 0.0], [0.0, 0.0, 3.0]
    sim = _build(
        {"vbox": ObjectConfig(urdf_file=SMALL_BOX, position=[0.0, 0.0, 0.6], linear_velocity=lin, angular_velocity=ang)}
    )

    assert sim.object_registry.get_names_by_type(ObjectType.INDIVIDUAL) == ["vbox"]

    # Immediate read-back: the configured velocity is live in the freejoint qvel slice.
    st0 = _state(sim, "vbox")
    assert torch.allclose(st0[7:10], torch.tensor(lin), atol=1e-4), f"lin_vel read-back {st0[7:10].tolist()} != {lin}"
    assert torch.allclose(st0[10:13], torch.tensor(ang), atol=1e-4), f"ang_vel read-back {st0[10:13].tolist()} != {ang}"

    p0, q0 = st0[:3].clone(), st0[3:7].clone()
    for _ in range(STEPS):
        sim.simulate_at_each_physics_step()

    st1 = _state(sim, "vbox")
    # Linear: moved +x and +y (gravity does not touch these axes).
    assert st1[0] - p0[0] > 1e-3, f"vbox did not move +x: dx={float(st1[0] - p0[0])}"
    assert st1[1] - p0[1] > 1e-3, f"vbox did not move +y: dy={float(st1[1] - p0[1])}"
    # Angular: a non-zero spin about z must change the orientation quaternion.
    assert float((st1[3:7] - q0).abs().max()) > 1e-2, "vbox orientation did not change under ang_vel"


def _object_total_mass(sim, name):
    """Sum of the root body and its descendant subtree mass, from the live MuJoCo model."""
    import mujoco

    model = sim.backend.model
    root_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, sim.scene_manager.rigid_object_root_bodies[name])
    total = 0.0
    for bid in range(model.nbody):
        anc = bid
        while anc not in (0, root_id):
            anc = int(model.body_parentid[anc])
        if anc == root_id:
            total += float(model.body_mass[bid])
    return total


def _object_sliding_friction(sim, name):
    """Sliding friction (geom_friction axis 0) of the object's first geom, from the live model."""
    import mujoco

    model = sim.backend.model
    root_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, sim.scene_manager.rigid_object_root_bodies[name])
    for g in range(model.ngeom):
        if int(model.geom_bodyid[g]) == root_id:
            return float(model.geom_friction[g][0])
    return None


def test_physics_override_reaches_spawned_body():
    """A per-object physics override (configured mass + MuJoCo sliding friction) reaches the
    spawned body in the live model — the read-back path scene_spawn_assert.py checks on the GPU
    backends, run here on the ClassicBackend (the only backend without that coverage)."""
    sim = _build(
        {
            "pbox": ObjectConfig(
                urdf_file=SMALL_BOX,
                position=[0.0, 0.0, 0.6],
                physics=PhysicsConfig(mass=3.0, mujoco=MujocoPhysicsConfig(friction=[0.4, 0.01, 0.001])),
            )
        }
    )
    assert abs(_object_total_mass(sim, "pbox") - 3.0) < 1e-4, "configured mass did not reach the body"
    assert abs(_object_sliding_friction(sim, "pbox") - 0.4) < 1e-4, "configured friction did not reach the geom"


def test_multibody_scene_file_spawns_with_types_and_offset():
    """A single scene FILE expands 1->N: free_box (free) + static_post (static), at the
    file's authored +0.5m-x relative offset, classified by the file's joint structure."""
    scene = SceneConfig(scene_files={"scene": SceneFileConfig(xml_path=MULTIBODY_XML, position=[0.4, 0.0, 0.6])})
    sim = build_classic_sim(scene)

    assert sim.object_registry.get_names_by_type(ObjectType.INDIVIDUAL) == ["scene_free_box"]
    assert sim.object_registry.get_names_by_type(ObjectType.SCENE) == ["scene_static_post"]
    # Relative offset preserved (static_post authored +0.5m x from free_box).
    assert abs((_x(sim, "scene_static_post") - _x(sim, "scene_free_box")) - 0.5) < 1e-3

    z_free, z_static = _z(sim, "scene_free_box"), _z(sim, "scene_static_post")
    for _ in range(STEPS):
        sim.simulate_at_each_physics_step()
    assert _z(sim, "scene_free_box") < z_free - 1e-3  # free body fell
    assert abs(_z(sim, "scene_static_post") - z_static) < 1e-3  # static body held


def test_multibody_object_config_overrides_static_dynamic():
    """object_configs flips each body's type vs. the file: free_box forced static (drops its
    freejoint), static_post forced free (gains one). Registered types and motion follow."""
    scene = SceneConfig(
        scene_files={
            "scene": SceneFileConfig(
                xml_path=MULTIBODY_XML,
                position=[0.4, 0.0, 0.6],
                object_configs={
                    "free_box": ObjectPatternConfig(fixed=True),
                    "static_post": ObjectPatternConfig(fixed=False),
                },
            )
        }
    )
    sim = build_classic_sim(scene)

    # Types are flipped relative to the file's structure.
    assert sim.object_registry.get_names_by_type(ObjectType.SCENE) == ["scene_free_box"]
    assert sim.object_registry.get_names_by_type(ObjectType.INDIVIDUAL) == ["scene_static_post"]
    assert "scene_free_box" not in sim.object_addrs  # forced static: no freejoint qpos slice

    z_free, z_static = _z(sim, "scene_free_box"), _z(sim, "scene_static_post")
    for _ in range(STEPS):
        sim.simulate_at_each_physics_step()
    assert abs(_z(sim, "scene_free_box") - z_free) < 1e-3  # forced static: held
    assert _z(sim, "scene_static_post") < z_static - 1e-3  # forced free: fell


def test_scene_ray_query_matches_legacy_foot_heights_on_a_plane():
    with classic_run_sim_config().create_task() as task:
        from holosoma.managers.terrain.terms.locomotion import ATTACHMENT_POS

        sim = task.simulator
        feet = task.robot_names.resolve_body_indices(["#feet_height"])
        starts = sim.rigid_body_pos_w[:, feet] + torch.tensor(ATTACHMENT_POS)
        directions = torch.tensor([[[0.0, 0.0, -1.0]]]).expand_as(starts)
        targets = RaycastTargetsConfig(exclude=("robot",))
        scene_heights = sim.raycast(starts, directions, max_distance=2.0, targets=targets) - ATTACHMENT_POS[2]

        terrain = task.terrain_manager.get_term("locomotion_terrain")
        assert terrain is not None
        torch.testing.assert_close(scene_heights, terrain.feet_heights, atol=1e-5, rtol=0.0)


def test_terrain_off_with_empty_scene():
    config = replace(classic_run_sim_config(), terrain=terrain_off)
    with config.create_task() as task:
        sim = task.simulator
        assert task.terrain_manager.get_term("locomotion_terrain") is None
        assert "terrain_base_heights" not in sim.state.names()
        assert sim.scene_manager.terrain_geom_name is None
        assert sim.root_model.npair == 0  # G1's floor-dependent pairs must not prevent this model compiling.
        assert sim.root_model.vis.headlight.active
        root_z = float(sim.robot_root_states[0, 2])
        for _ in range(50):
            task.step()
        assert float(sim.robot_root_states[0, 2]) < root_z - 0.01


def test_terrain_off_with_scene_heightfield(tmp_path):
    field_path = tmp_path / "field.xml"
    field_path.write_text(
        """<mujoco>
  <asset>
    <hfield name="profile" size="1 1 0.25 0.05" nrow="3" ncol="3"
            elevation="0 1 1 0 1 1 0 1 1"/>
  </asset>
  <worldbody>
    <body name="platform">
      <geom name="surface" type="hfield" hfield="profile"/>
    </body>
  </worldbody>
</mujoco>"""
    )
    scene = SceneConfig(
        scene_files={"room": SceneFileConfig(xml_path=str(field_path), position=[2.0, 0.0, 0.0])},
        objects={"box": ObjectConfig(xml_file=SMALL_BOX_XML, position=[2.5, 0.0, 0.6])},
    )
    config = replace(
        classic_run_sim_config(scene),
        terrain=terrain_off,
        randomization=RandomizationManagerCfg(
            episode_start_terms={
                "raise_platform": RandomizationTermCfg(
                    func="holosoma.managers.randomization.terms.objects:jitter_object_pose_on_reset",
                    params={"object_names": ["room_platform"], "include_static": True, "z_range": [0.1, 0.1]},
                ),
            }
        ),
        sensor={
            "down": LidarSensorConfig(
                mount=SensorMountConfig(target_kind="world", position=[2.0, 0.0, 1.0]),
                body_filter=LidarBodyFilterConfig(target_kind="robot"),
                pattern=CustomLidarRayPatternConfig(ray_directions=[[0.0, 0.0, -1.0]]),
            ),
            "support": ContactSensorConfig(
                sources=[ContactTargetConfig(target_kind="actor", target="box")],
                counterparts=[ContactTargetConfig(target_kind="actor", target="room_platform")],
            ),
        },
    )

    with config.create_task() as task:
        sim = task.simulator
        assert sim.root_model.nhfield == 1
        assert sim.get_lidar_data("down", "ranges").item() == pytest.approx(0.75, abs=1e-4)
        origins = torch.tensor([[[2.0, 0.0, 1.0], [2.0, 0.0, 1.5], [4.0, 0.0, 1.0]]])
        directions = torch.tensor([[[0.0, 0.0, -1.0]]]).expand_as(origins)
        targets = RaycastTargetsConfig(exclude=("robot",))
        rays = sim.raycast(origins, directions, max_distance=2.0, targets=targets)
        torch.testing.assert_close(rays, torch.tensor([[0.75, 1.25, torch.inf]]), atol=1e-4, rtol=0.0)
        clipped = sim.raycast(origins, directions, max_distance=1.0, env_ids=torch.tensor([0]), targets=targets)
        torch.testing.assert_close(clipped, torch.tensor([[0.75, torch.inf, torch.inf]]), atol=1e-4, rtol=0.0)
        for _ in range(2):
            task.reset_envs_idx()
            shifted = sim.raycast(origins[:, :1], directions[:, :1], max_distance=2.0, targets=targets)
            assert shifted.item() == pytest.approx(0.65, abs=1e-4)
            sim.render_sensors(num_renders=1)
            torch.testing.assert_close(shifted, sim.get_lidar_data("down", "ranges"), atol=1e-4, rtol=0.0)
        for _ in range(400):
            task.step()
        assert _z(sim, "box") == pytest.approx(0.40, abs=0.005)
        support_forces = []
        for _ in range(100):
            task.step()
            support_forces.append(sim.get_contact_data("support", "force_matrix")[0, 0, 0, 2].item())
        assert sum(support_forces) / len(support_forces) == pytest.approx(0.981, abs=0.05)


def test_d435i_raycast_preset_uses_native_mujoco_camera():
    config = replace(classic_run_sim_config(), sensor={"depth": g1_head_d435i_raycast_depth})
    with config.create_task() as task:
        depth = task.simulator.get_camera_data("depth", "depth")
        assert depth.shape == (1, 60, 106, 1)
        assert torch.isfinite(depth).all()


def test_collision_rays_select_invisible_geometry_by_actor(tmp_path):
    floor = tmp_path / "floor.xml"
    floor.write_text(
        """<mujoco>
  <worldbody>
    <body name="floor">
      <geom name="visual" type="box" pos="0 0 0.2" size="1 1 0.02" contype="0" conaffinity="0"/>
      <geom name="support" type="box" pos="0 0 -0.05" size="1 1 0.05" rgba="0 0 0 0" group="3"/>
    </body>
  </worldbody>
</mujoco>"""
    )
    scene = SceneConfig(
        scene_files={"room": SceneFileConfig(xml_path=str(floor), position=[2.0, 0.0, 0.0])},
        objects={"decoy": ObjectConfig(xml_file=SMALL_BOX_XML, position=[2.0, 0.0, 0.5], fixed=True)},
    )
    selected = RaycastTargetsConfig(include=("actor:decoy", "actor:room_floor"), exclude=("actor:decoy",))
    lidar = LidarSensorConfig(
        mount=SensorMountConfig(target_kind="world", position=[2.0, 0.0, 1.0]),
        pattern=CustomLidarRayPatternConfig(ray_directions=[[0.0, 0.0, -1.0]]),
        targets=selected,
    )
    config = replace(classic_run_sim_config(scene), terrain=terrain_off, sensor={"filtered": lidar})
    with config.create_task() as task:
        sim = task.simulator
        origins = torch.tensor([[[2.0, 0.0, 1.0], [5.0, 0.0, 1.0]]])
        directions = torch.tensor([[[0.0, 0.0, -1.0]]]).expand_as(origins)
        visible_targets = RaycastTargetsConfig(exclude=("robot",))
        visible = sim.raycast(origins, directions, max_distance=2.0, targets=visible_targets)
        assert visible[0, 0].item() == pytest.approx(0.45, abs=1e-5)
        filtered = sim.raycast(origins, directions, max_distance=2.0, targets=selected)
        torch.testing.assert_close(filtered, torch.tensor([[0.78, torch.inf]]), atol=1e-5, rtol=0.0)
        torch.testing.assert_close(sim.get_lidar_data("filtered", "ranges"), filtered[:, :1], atol=1e-5, rtol=0.0)
        empty = sim.raycast(origins, directions, max_distance=2.0, targets=RaycastTargetsConfig(include=()))
        assert torch.isinf(empty).all()
        support = sim.raycast(origins, directions, max_distance=2.0, targets=replace(selected, geometry="collision"))
        torch.testing.assert_close(support, torch.tensor([[1.0, torch.inf]]), atol=1e-5, rtol=0.0)
        mask = MujocoRaycastTargetsConfig(geom_groups=(True, False, False, False, False, False))
        masked = sim.raycast(
            origins, directions, max_distance=2.0, targets=replace(selected, geometry="collision", mujoco=mask)
        )
        torch.testing.assert_close(masked, filtered)
        missing = RaycastTargetsConfig(include=("actor:missing",), geometry="collision")
        with pytest.raises(ValueError, match=r"Unknown ray target actor 'missing'"):
            sim.raycast(origins, directions, max_distance=2.0, targets=missing)


def test_locomotion_reset_and_rewards_use_scene_support_with_terrain_off(tmp_path):
    floor = tmp_path / "floor.xml"
    floor.write_text(
        """<mujoco>
  <worldbody>
    <body name="floor">
      <geom type="box" pos="0 0 0.10" size="2 2 0.10" rgba="0 0 0 0" group="3"/>
    </body>
  </worldbody>
</mujoco>"""
    )
    scene = SceneConfig(scene_files={"room": SceneFileConfig(xml_path=str(floor), position=[3.0, 0.0, 0.0])})
    support = ["room_floor"]
    preset = g1_29dof
    base = classic_run_sim_config(scene)
    reward_terms = dict(preset.reward.terms)
    reward_terms["base_height"] = RewardTermCfg(
        func="holosoma.managers.reward.terms.locomotion:base_height",
        params={"desired_base_height": 0.81, "height_plugin": "height"},
        weight=-1.0,
    )
    config = replace(
        preset,
        simulator=base.simulator,
        training=base.training,
        device="cpu",
        terrain=terrain_off,
        scene=scene,
        reward=replace(preset.reward, terms=reward_terms),
        plugin={
            "height": SceneHeightSensorConfig(
                targets=RaycastTargetsConfig(
                    include=("actor:room_floor", "robot"), exclude=("robot",), geometry="collision"
                ),
                base_grid_spacing=1.0,
            ),
            "placement": RobotInitializationConfig(
                targets=RaycastTargetsConfig(include=("actor:room_floor",), geometry="collision"), clearance=0.81
            ),
        },
        randomization=RandomizationManagerCfg(
            episode_start_terms={
                "raise_floor": RandomizationTermCfg(
                    func="holosoma.managers.randomization.terms.objects:jitter_object_pose_on_reset",
                    params={"object_names": support, "include_static": True, "z_range": [0.05, 0.05]},
                )
            }
        ),
    )

    with config.create_task() as task:
        task.reset_envs_idx()
        task.compute_reset_observations()
        sim = task.simulator
        assert sim.robot_root_states[0, 0].item() == pytest.approx(3.0, abs=1e-5)
        assert sim.robot_root_states[0, 2].item() == pytest.approx(1.06, abs=1e-5)
        sensor = task.installed_plugins["height"]
        base_sample = sensor.read_base()
        assert base_sample[0].item() == pytest.approx(0.81, abs=1e-5)
        torch.testing.assert_close(base_sample[1][..., 2], torch.full_like(base_sample[1][..., 2], 0.25))
        with patch.object(sim, "raycast", wraps=sim.raycast) as raycast:
            torch.testing.assert_close(sensor.read_base(), base_sample)
            raycast.assert_called_once()
        assert not any(name.startswith("scene_height/") for name in sim.state.names())
        feet = task.robot_names.resolve_body_indices(["#feet_height"])
        feet_heights, feet_hits = sensor.read_feet()
        torch.testing.assert_close(feet_heights, sim.rigid_body_pos_w[:, feet, 2] - 0.25, atol=1e-5, rtol=0.0)
        torch.testing.assert_close(feet_hits[..., 2], torch.full_like(feet_hits[..., 2], 0.25))
        _, reward, _, _ = task.step({"actions": torch.zeros(1, task.dim_actions)})
        assert torch.isfinite(reward).all()

        # A reset to explicit replay state bypasses support placement.
        root = sim.robot_root_states.clone()
        root[:, 2] = 1.3
        joints = torch.stack((sim.dof_pos, sim.dof_vel), dim=-1)
        task.reset_envs_idx(target_states={"root_states": root, "dof_states": joints})
        assert sim.robot_root_states[0, 2].item() == pytest.approx(1.3, abs=1e-5)
        assert sensor.read_base()[0].item() == pytest.approx(1.05, abs=1e-5)

        sim.robot_root_states[:, 2] = 1.4
        sim.forward_kinematics()
        assert sensor.read_base()[0].item() == pytest.approx(1.15, abs=1e-5)


def test_generated_heightfield_is_a_native_scene_actor(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("holosoma.envs.base_task.base_task.get_process_seed", lambda config: config.training.seed + 1)
    field = HeightfieldConfig(
        size=2.0, horizontal_scale=0.25, generator=RoughHeightfieldGeneratorConfig(), position=(2.0, 1.0, 0.3)
    )
    scene = SceneConfig(heightfields={"ground": field})
    base = classic_run_sim_config(scene)
    config = replace(base, terrain=terrain_off, training=replace(base.training, seed=2))

    with config.create_task() as task:
        sim = task.simulator
        assert isinstance(sim, MuJoCo)
        assert sim.object_registry.get_names_by_type(ObjectType.SCENE) == ["ground"]
        assert sim.root_model is not None
        assert sim.root_model.nhfield == 1
        tile = sample_heightfield(field, "ground", config.training.seed, 0)
        # Check interior sample vertices against the source heightfield. This catches an
        # axis reversal or a transpose even when the tile is square.
        i, j = torch.meshgrid(torch.arange(1, 8), torch.arange(1, 8), indexing="ij")
        xy = torch.stack((i.flatten(), j.flatten()), dim=-1) * 0.25 + torch.tensor([1.0, 0.0])
        origins = torch.cat((xy, torch.ones(len(xy), 1)), dim=-1).unsqueeze(0)
        directions = torch.tensor([[[0.0, 0.0, -1.0]]]).expand_as(origins)
        targets = RaycastTargetsConfig(include=("actor:ground",), geometry="collision")
        distances = sim.raycast(origins, directions, max_distance=2.0, targets=targets)
        heights = torch.from_numpy(tile.height_field_raw[1:-1, 1:-1]).flatten().float() * field.vertical_scale
        torch.testing.assert_close(1.0 - distances[0], field.position[2] + heights, atol=1e-5, rtol=0.0)


def test_authored_slope_is_an_ordinary_scene_actor() -> None:
    config = replace(classic_run_sim_config(slope_ground), terrain=terrain_off)
    with config.create_task() as task:
        sim = task.simulator
        assert sim.object_registry.get_names_by_type(ObjectType.SCENE) == ["ground"]
        points = torch.tensor([[[0.0, 1.5, 1.0], [4.0, 0.0, 1.0], [9.0, 0.0, 1.0]]])
        rays = torch.tensor([[[0.0, 0.0, -1.0]]]).expand_as(points)
        targets = RaycastTargetsConfig(include=("actor:ground",), geometry="collision")
        distance = sim.raycast(points, rays, max_distance=2.0, targets=targets)
        torch.testing.assert_close(distance, torch.tensor([[1.0 - 0.41157303, 1.0, torch.inf]]), atol=1e-5, rtol=0.0)


@pytest.mark.parametrize(("seed", "surface_z"), [(3, 2.31), (1, -2.31)])
def test_robot_initialization_handles_high_and_low_stair_platforms(seed: int, surface_z: float) -> None:
    field = HeightfieldConfig(
        generator=ChoiceHeightfieldGeneratorConfig(
            choices=(WeightedHeightfieldChoice(SmoothStairsHeightfieldGeneratorConfig()),),
            difficulties=(0.9,),
        )
    )
    scene = SceneConfig(heightfields={"ground": field})
    base = classic_run_sim_config(scene)
    config = replace(
        base,
        training=replace(base.training, seed=seed),
        terrain=terrain_off,
        plugin={"placement": RobotInitializationConfig(support_actors=["ground"])},
    )

    with config.create_task() as task:
        task.reset_envs_idx()
        root_z = task.simulator.robot_root_states[0, 2].item()
        assert root_z == pytest.approx(surface_z + task.robot_config.init_state.position[2], abs=1e-5)
