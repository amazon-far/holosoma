"""Read authored USD and native physics models independently of adapter accessors."""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

if sys.path and sys.path[0].endswith("simulators"):
    sys.path.pop(0)

from holosoma.config_types.mujoco import MujocoConfig, MujocoWarpConfig
from holosoma.config_types.scene import IsaacSimPhysicsConfig, MujocoPhysicsConfig, PhysicsConfig
from holosoma.config_types.simulator import (
    IsaacLab3Config,
    IsaacLab3NewtonConfig,
    IsaacLab3RendererConfig,
    NewtonCollisionConfig,
)
from tests.simulators._native_runtime_assertions import assert_native_runtime
from tests.simulators._sim_harness import build_run_sim_config, launch_simulator, run_and_hard_exit, step


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--simulator", choices=["isaaclab3"], required=True)
    parser.add_argument("--physics", choices=["newton", "ovphysx"], required=True)
    parser.add_argument("--renderer", choices=["newton_warp", "ovrtx"], required=True)
    parser.add_argument("--collision-source", choices=["mujoco", "newton"], default="mujoco")
    parser.add_argument("--disable-cuda-graph", action="store_true")
    parser.add_argument("--result-file", required=True)
    args = parser.parse_args()

    from tests.simulators import _camera_presets

    config = build_run_sim_config(
        "isaaclab3",
        "panel-target",
        "g1-29dof",
        "terrain_locomotion_plane",
        sensors=_camera_presets.front_cam_depth,
    )
    shared = MujocoConfig()
    newton = IsaacLab3NewtonConfig()
    if args.physics == "newton":
        shared = MujocoConfig(
            iterations=17,
            ls_iterations=9,
            cone="elliptic",
            impratio=3.0,
            jacobian="dense",
            ls_tolerance=0.02,
            disableflags=("warmstart",),
            enableflags=(),
            extra={"ccd_iterations": 7},
            warp=MujocoWarpConfig(nconmax_per_env=256, njmax_per_env=512, graph_conditional=False),
        )
        newton = IsaacLab3NewtonConfig(
            collision_source=args.collision_source,
            collision=NewtonCollisionConfig(broad_phase="sap", soft_contact_margin=0.017)
            if args.collision_source == "newton"
            else NewtonCollisionConfig(),
            use_cuda_graph=not args.disable_cuda_graph,
        )
        if args.collision_source == "newton":
            newton = dataclasses.replace(newton, default_shape_margin=0.003)
    native = IsaacLab3Config(
        physics_backend=args.physics,
        renderer=args.renderer,
        newton=newton,
        renderer_options=IsaacLab3RendererConfig(enable_shadows=False)
        if args.renderer == "newton_warp"
        else IsaacLab3RendererConfig(),
    )
    config = dataclasses.replace(
        config,
        simulator=dataclasses.replace(
            config.simulator,
            config=dataclasses.replace(
                config.simulator.config,
                sim=dataclasses.replace(config.simulator.config.sim, isaaclab3=native, mujoco=shared),
            ),
        ),
        robot=dataclasses.replace(
            config.robot,
            asset=dataclasses.replace(
                config.robot.asset,
                link_physics=PhysicsConfig(
                    isaacsim=IsaacSimPhysicsConfig(static_friction=0.7, dynamic_friction=0.7),
                    mujoco=MujocoPhysicsConfig(condim=6, friction=[0.7, 0.07, 0.03])
                    if args.physics == "newton"
                    else None,
                ),
            ),
        ),
        device="cuda:0",
        training=dataclasses.replace(config.training, num_envs=2),
    )
    sim, device, app = launch_simulator(config, device="cuda:0")
    sim.set_headless(True)
    sim.setup()
    sim.setup_terrain()
    sim.load_assets()

    import numpy as np
    import torch
    import warp as wp
    from isaaclab.utils.string import string_to_callable
    from pxr import Usd, UsdPhysics, UsdShade

    init = config.robot.init_state
    initial = torch.tensor(
        init.root_state_list(),
        device=device,
        dtype=torch.float32,
    )
    sim.create_envs(2, torch.zeros(2, 3, device=device), initial)
    sim.prepare_sim()
    manager = string_to_callable(sim.sim.cfg.physics.class_type)
    stage = sim.sim.stage
    authored_masses = []
    for row in range(2):
        root = stage.GetPrimAtPath(f"/World/envs/env_{row}/Robot")
        pelvis = next(
            prim for prim in Usd.PrimRange(root) if prim.GetName() == "pelvis" and prim.HasAPI(UsdPhysics.MassAPI)
        )
        mass = UsdPhysics.MassAPI(pelvis).GetMassAttr().Get()
        assert mass > 0
        authored_masses.append(mass)
        for side in ("left", "right"):
            colliders = [
                prim
                for prim in Usd.PrimRange(root)
                if f"{side}_ankle_roll_link/" in str(prim.GetPath()) and prim.HasAPI(UsdPhysics.CollisionAPI)
            ]
            assert colliders, side
            for collider in colliders:
                bound, _ = UsdShade.MaterialBindingAPI(collider).ComputeBoundMaterial(materialPurpose="physics")
                assert bound, collider.GetPath()
                value = UsdPhysics.MaterialAPI(bound.GetPrim()).GetDynamicFrictionAttr().Get()
                assert abs(value - 0.7) < 1e-6, (collider.GetPath(), value, 0.7)

    robot = sim._robot
    if args.physics == "newton":
        from newton import ShapeFlags

        model = manager.backend.model
        pelvis_ids = [index for index, label in enumerate(model.body_label) if label.endswith("/pelvis")]
        assert len(pelvis_ids) == 2
        np.testing.assert_allclose(model.body_mass.numpy()[pelvis_ids], authored_masses, atol=1e-6)
        shapes = model.shape_label
        flags = model.shape_flags.numpy()
        expected_margin = 0.003 if args.collision_source == "newton" else 0.0
        shape_margins = model.shape_margin.numpy()
        for side in ("left", "right"):
            ids = [
                index
                for index, label in enumerate(shapes)
                if f"{side}_ankle_roll_link/" in label and flags[index] & int(ShapeFlags.COLLIDE_SHAPES)
            ]
            assert ids, shapes
            np.testing.assert_allclose(shape_margins[ids], expected_margin, atol=1e-6)
            np.testing.assert_allclose(model.shape_material_mu.numpy()[ids], 0.7, atol=1e-6)
            np.testing.assert_allclose(model.shape_material_mu_torsional.numpy()[ids], 0.07, atol=1e-6)
            np.testing.assert_allclose(model.shape_material_mu_rolling.numpy()[ids], 0.03, atol=1e-6)
        # The compiled solver is the oracle, not the Holosoma config or accessors.
        solver = manager.backend.solver_ops.native
        import mujoco

        assert solver.mj_model.opt.iterations == 17
        assert solver.mj_model.opt.ls_iterations == 9
        assert solver.mj_model.opt.impratio == 3.0
        assert abs(solver.mj_model.opt.ls_tolerance - 0.02) < 1e-6
        assert solver.mjw_model.opt.graph_conditional is False
        assert solver.mjw_data.naconmax >= 256 * 2
        assert solver.mjw_data.njmax >= 512
        # Newton supplies the body-pair exclusions and disables MuJoCo's parent filter.
        expected_disableflags = int(mujoco.mjtDisableBit.mjDSBL_WARMSTART) | int(
            mujoco.mjtDisableBit.mjDSBL_FILTERPARENT
        )
        assert solver.mj_model.opt.disableflags == expected_disableflags
        assert solver.mj_model.opt.enableflags == 0
        assert solver.mj_model.opt.ccd_iterations == 7
        assert "holosoma.simulator.mujoco.mujoco" not in sys.modules
        assert (solver.mj_model.geom_condim == 6).any()
        assert sim.sim.cfg.physics.use_cuda_graph == (not args.disable_cuda_graph)
        if args.collision_source == "newton":
            assert sim.sim.cfg.physics.collision_cfg.soft_contact_gap == 0.017
    else:
        native_mass = wp.to_torch(robot.root_view.get_attribute("articulation_body_mass"))
        index = robot.backend_body_names.index("pelvis")
        torch.testing.assert_close(native_mass[:, index], torch.tensor(authored_masses, device=native_mass.device))

    camera = sim.tiled_cameras["front_cam"]
    if args.renderer == "newton_warp":
        assert camera.cfg.renderer_cfg.enable_shadows is False
    before = sim.robot_root_states.clone()
    step(sim, 20, render=True)
    assert torch.isfinite(sim.robot_root_states).all()
    assert not torch.equal(before, sim.robot_root_states)
    assert camera.data.output["rgb"].torch.numel() > 0
    assert_native_runtime(physics=args.physics, uses_kit=False)
    Path(args.result_file).write_text("OK\n")
    app.close()
    return 0


if __name__ == "__main__":
    run_and_hard_exit(main)
