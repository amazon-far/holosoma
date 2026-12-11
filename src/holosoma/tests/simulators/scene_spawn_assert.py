"""Headless cross-backend assertion harness for scene-asset spawning.

Builds a sim for a chosen backend + scene preset WITHOUT the infinite run_sim loop,
steps it a few times, and asserts the configured objects spawned and behave correctly
(free bodies fall under gravity; get_actor_states returns the right shape). Exits 0 on
success, non-zero with a message on failure — so it works as a live integration test
under each backend's launcher (MuJoCo venv, IsaacSim CUDA/EULA).

Usage:
  python tests/simulators/scene_spawn_assert.py --simulator mujoco   --scene g1-largebox
  python tests/simulators/scene_spawn_assert.py --simulator isaacsim --scene g1-largebox --num-envs 4

Asserts, in EVERY env (--num-envs spreads each env to a distinct origin), for the preset:
  - get_actor_states([name]) returns shape [num_envs, 13]
  - each free object spawns at its own env_origin (per-env placement, not all stacked)
  - after stepping, every env's free object z decreased (it fell); static objects held
  - configured initial velocity is live in every env and integrates into motion
  - for 1->N scene files, the authored body-to-body offset holds in every env
  - in IsaacSim render-config probe mode, launcher Carb settings and fallback dome-light properties
"""

from __future__ import annotations

import argparse
import dataclasses
import sys

# This file lives in tests/simulators/, which contains an ``isaacsim/`` subpackage.
# Run as a script, that dir lands on sys.path[0] and shadows the real IsaacSim
# ``isaacsim`` package (breaking ``from isaacsim import SimulationApp``). Drop it; the
# package is imported via its installed location / PYTHONPATH=src/holosoma instead.
if sys.path and sys.path[0].endswith("tests/simulators"):
    sys.path.pop(0)

from holosoma.config_types.light import DEFAULT_LIGHT_KEY, DefaultLightConfig
from holosoma.config_types.simulator import IsaacSimRenderConfig
from holosoma.simulator.shared.object_registry import ObjectType
from tests.simulators import _scene_presets
from tests.simulators._sim_harness import build_run_sim_config, launch_simulator, run_and_hard_exit

_KIT_ARG_SETTING = "/holosoma/tests/launcherKitArg"
_DEFAULT_SUN_INTENSITY = 1000.0
_DEFAULT_SUN_COLOR = (1.0, 1.0, 1.0)


def _object_total_mass(sim, name, env_id):
    """Total mass of object ``name`` in env ``env_id``, read from the live backend.

    Reads each backend's native property so a configured ``physics.mass`` override can be
    verified end-to-end at spawn. Returns ``None`` on a backend without a mass read here.
    """
    from holosoma.utils.simulator_config import SimulatorType

    sim_type = sim.get_simulator_type()
    if sim_type == SimulatorType.ISAACSIM:
        # IsaacLab RigidObject: per-body masses from the PhysX view, shape [num_envs, num_bodies].
        masses = sim.scene.rigid_objects[name].root_physx_view.get_masses()
        return float(masses[env_id].sum())
    if sim_type == SimulatorType.MUJOCO:
        import mujoco

        model = sim.backend.model
        root = sim.scene_manager.rigid_object_root_bodies.get(name)
        if root is None:
            return None
        root_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, root)
        # Sum the root body and its descendant subtree (single-body objects -> just the root).
        total = 0.0
        for bid in range(model.nbody):
            anc = bid
            while anc not in (0, root_id):
                anc = int(model.body_parentid[anc])
            if anc == root_id:
                total += float(model.body_mass[bid])
        return total
    return None


def _object_sliding_friction(sim, name, env_id):
    """Sliding/static friction of object ``name`` in env ``env_id``, read from the live backend.

    Each backend stores friction in its own form, all reduced to the single sliding/static
    coefficient: IsaacSim material ``static_friction`` (column 0),
    MuJoCo geom ``friction[0]``. Returns ``None`` on a backend without a read here. Reads the
    first shape/geom of the object (the preset's box is a single uniform-friction geom).
    """
    from holosoma.utils.simulator_config import SimulatorType

    sim_type = sim.get_simulator_type()
    if sim_type == SimulatorType.ISAACSIM:
        # Friction is a physics material bound to the object's collider prim at spawn. Read the
        # bound material's static friction from the live composed stage. The behavioral
        # friction-slide preset is the independent confirmation that PhysX integrates it.
        import omni.usd
        from pxr import UsdPhysics, UsdShade

        stage = omni.usd.get_context().get_stage()
        prefix = f"/World/envs/env_{env_id}/{name}"
        for prim in stage.Traverse():
            if not str(prim.GetPath()).startswith(prefix) or not prim.HasAPI(UsdPhysics.CollisionAPI):
                continue
            rel = UsdShade.MaterialBindingAPI(prim).GetDirectBindingRel(materialPurpose="physics")
            for mp in [str(t) for t in rel.GetTargets()] if rel else []:
                mat = stage.GetPrimAtPath(mp)
                if mat and mat.HasAPI(UsdPhysics.MaterialAPI):
                    return float(UsdPhysics.MaterialAPI(mat).GetStaticFrictionAttr().Get())
        return None
    if sim_type == SimulatorType.MUJOCO:
        import mujoco

        model = sim.backend.model
        root = sim.scene_manager.rigid_object_root_bodies.get(name)
        if root is None:
            return None
        root_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, root)
        for g in range(model.ngeom):
            if int(model.geom_bodyid[g]) == root_id:
                return float(model.geom_friction[g][0])  # axis 0 = sliding
        return None
    return None


def main() -> int:
    # Register the test-only scene presets into scene.DEFAULTS so `scene:<testkey>` resolves through
    # the normal tyro path inside this (sub)process. Core never imports these; tests register them.
    _scene_presets.register()

    parser = argparse.ArgumentParser()
    parser.add_argument("--simulator", required=True, choices=["mujoco", "mjwarp", "isaacsim"])
    parser.add_argument("--scene", default="g1-largebox")
    parser.add_argument("--robot", default="g1-29dof")
    parser.add_argument("--terrain", default="terrain_locomotion_plane")
    parser.add_argument("--steps", type=int, default=40)
    # >1 spreads each env to a distinct origin and checks per-env placement (the offset/fall/
    # hold/velocity asserts iterate over every env, not just env 0). MuJoCo ClassicBackend
    # rejects >1 (use mjwarp); IsaacSim/Warp support it.
    parser.add_argument("--num-envs", type=int, default=1)
    # The real run_sim loop calls sim.render() every step regardless of headless, so the
    # harness does too — this is the only path that exercises render() + setup_viewer().
    # --headless false opens a real window (needs a display) and drives the headful render;
    # --headless true drives the headless render (viewer is None — must not crash).
    parser.add_argument("--headless", choices=["true", "false"], default="true")
    # IsaacSim-only configuration probe. It builds the real AppLauncher + simulator, checks
    # launcher settings in Carb and scene lighting on the composed USD stage, then exits before
    # the general physics assertions below.
    parser.add_argument("--probe-isaacsim-render-config", action="store_true")
    parser.add_argument("--rendering-mode", choices=["performance", "balanced", "quality"])
    parser.add_argument("--kit-arg-sentinel")
    parser.add_argument("--scene-lights", choices=["default", "empty"])
    parser.add_argument("--result-file", default=None, help="write OK here once every check passes")
    args = parser.parse_args()
    code = _check(args, parser)
    if code == 0 and args.result_file:
        with open(args.result_file, "w") as fh:
            fh.write("OK")
    return code


def _check(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    """Build the sim for ``args`` and run its checks; returns 0 when all pass."""
    headless = args.headless == "true"

    config = build_run_sim_config(args.simulator, args.scene, args.robot, args.terrain)
    if args.probe_isaacsim_render_config:
        if args.simulator != "isaacsim":
            parser.error("--probe-isaacsim-render-config requires --simulator isaacsim")
        render_config = IsaacSimRenderConfig(
            rendering_mode=args.rendering_mode,
            kit_args=(f"--{_KIT_ARG_SETTING}={args.kit_arg_sentinel}" if args.kit_arg_sentinel is not None else ""),
        )
        simulator = dataclasses.replace(
            config.simulator,
            config=dataclasses.replace(config.simulator.config, isaacsim=render_config),
        )
        scene = config.scene
        if args.scene_lights == "empty":
            # No rig: no default sun, only the scene's baked lights remain.
            scene = dataclasses.replace(scene, lights={})
        elif args.scene_lights == "default":
            # The default rig: its "default_light" sun makes an unlit scene visible.
            scene = dataclasses.replace(scene, lights={DEFAULT_LIGHT_KEY: DefaultLightConfig()})
        config = dataclasses.replace(config, simulator=simulator, scene=scene)
    device = "cuda:0" if args.simulator != "mujoco" else "cpu"
    # num_envs must be set on the training config too: backends size their per-env state
    # tensors (Warp qpos/qvel, IsaacSim buffers) from training_config.num_envs at
    # setup()/load_assets(), before create_envs(n,...) runs. Passing n only to create_envs
    # leaves the tensors sized for 1 env and indexing env 1..n-1 is out of bounds.
    config = dataclasses.replace(
        config,
        device=device,
        training=dataclasses.replace(config.training, num_envs=args.num_envs),
    )

    sim, device, _app = launch_simulator(config, device=device)
    if args.probe_isaacsim_render_config:
        import carb
        import omni.usd

        settings = carb.settings.get_settings()
        if args.rendering_mode is not None:
            actual_mode = settings.get("/isaaclab/rendering/rendering_mode")
            if actual_mode != args.rendering_mode:
                print(f"FAIL: rendering mode {actual_mode!r} != configured {args.rendering_mode!r}")
                return 1
        if args.kit_arg_sentinel is not None:
            actual_sentinel = settings.get(_KIT_ARG_SETTING)
            if actual_sentinel != args.kit_arg_sentinel:
                print(f"FAIL: Kit arg setting {actual_sentinel!r} != configured {args.kit_arg_sentinel!r}")
                return 1
        from pxr import UsdLux

        stage = omni.usd.get_context().get_stage()
        sun_path = f"/World/Lights/{DEFAULT_LIGHT_KEY}"
        sun_prim = stage.GetPrimAtPath(sun_path)
        has_default_sun = sun_prim.IsValid()
        # The default rig (a DefaultLightConfig entry) authors a sun; an empty rig authors none.
        expected_sun = any(isinstance(cfg, DefaultLightConfig) for cfg in config.scene.lights.values())
        if has_default_sun != expected_sun:
            print(f"FAIL: {sun_path} existence={has_default_sun} != expected {expected_sun}")
            return 1
        if expected_sun:
            sun_light = UsdLux.DistantLight(sun_prim)
            if not sun_light:
                print(f"FAIL: {sun_path} type {sun_prim.GetTypeName()!r} is not DistantLight")
                return 1
            intensity = float(sun_light.GetIntensityAttr().Get())
            if abs(intensity - _DEFAULT_SUN_INTENSITY) > 1e-6:
                print(f"FAIL: {sun_path} intensity={intensity} != {_DEFAULT_SUN_INTENSITY}")
                return 1
            color = tuple(float(channel) for channel in sun_light.GetColorAttr().Get())
            if any(abs(actual - expected) > 1e-6 for actual, expected in zip(color, _DEFAULT_SUN_COLOR, strict=False)):
                print(f"FAIL: {sun_path} color={color} != {_DEFAULT_SUN_COLOR}")
                return 1
        print("PASS: IsaacSim launcher settings and scene lighting match configuration")
        return 0

    sim.set_headless(headless)
    sim.setup()
    sim.setup_terrain()
    sim.load_assets()
    import torch

    # Distinct per-env origins on a line in x (spacing 5m), so per-env placement is
    # observable: each env's objects must sit at their own origin, not all stacked at one
    # world point. num_envs=1 keeps the origin at zero (the original single-env behavior).
    n = args.num_envs
    env_origins = torch.zeros(n, 3, device=device)
    if n > 1:
        env_origins[:, 0] = torch.arange(n, device=device, dtype=torch.float32) * 5.0
    init = config.robot.init_state
    base_init = torch.tensor(
        init.root_state_list(),
        device=device,
        dtype=torch.float32,
    )
    # Park the un-actuated robot 20 m along -y, clear of every scene object (within ~2 m of each env
    # origin) and off the +x axis the env origins spread along, so its collapse can't strike them.
    _ROBOT_PARK_Y = -20.0
    base_init[1] = _ROBOT_PARK_Y
    sim.create_envs(n, env_origins, base_init)
    # IsaacSim owns its environment grid and exposes those authoritative origins through
    # sim.env_origins; MuJoCo exposes the origins requested above.
    actual_env_origins = sim.env_origins
    sim.prepare_sim()

    # Mirror BaseTask: open the interactive viewer only when headful. When headless
    # this is skipped, so render() below must tolerate a None viewer.
    if not headless:
        sim.setup_viewer()

    free_names = sim.object_registry.get_names_by_type(ObjectType.INDIVIDUAL)
    static_names = sim.object_registry.get_names_by_type(ObjectType.SCENE)
    env_ids = torch.arange(sim.num_envs, device=sim.sim_device)

    mode = "headless" if headless else "headful"
    print(f"[{args.simulator}/{mode}] free(INDIVIDUAL)={free_names} static(SCENE)={static_names}")
    if not free_names and not static_names:
        print("FAIL: no scene assets registered")
        return 1

    # All snapshots keep the full env dimension; per-env checks below index every row.
    z0 = {nm: sim.get_actor_states([nm], env_ids)[:, 2].clone() for nm in free_names + static_names}
    p0 = {nm: sim.get_actor_states([nm], env_ids)[:, :3].clone() for nm in free_names}
    q0 = {nm: sim.get_actor_states([nm], env_ids)[:, 3:7].clone() for nm in free_names}
    for nm in free_names + static_names:
        st = sim.get_actor_states([nm], env_ids)
        assert st.shape == (sim.num_envs, 13), f"{nm}: get_actor_states shape {st.shape} != [{sim.num_envs},13]"

    # Per-env origin placement: each free object must spawn at its own env_origin (object
    # world pos = env_origin + the object's configured local position), so the objects are
    # NOT all stacked at one world point. Checked on x/y (the spread axes); z is left to the
    # fall check. At num_envs=1 origins are zero and this reduces to the original placement.
    free_cfg = {name: o for name, o in config.scene.rigid_objects.items() if not o.fixed}
    if n > 1:
        unique_origins = torch.unique(actual_env_origins, dim=0)
        if unique_origins.shape[0] != n:
            print(f"FAIL: only {unique_origins.shape[0]} distinct environment origins for {n} environments")
            return 1
        for nm in free_names:
            obj = free_cfg.get(nm)
            if obj is None:  # scene-file body (no standalone RigidObjectConfig) — skip here
                continue
            pos = sim.get_actor_states([nm], env_ids)[:, :3]
            for axis in (0, 1):
                expected = actual_env_origins[:, axis] + obj.position[axis]
                ok_axis = torch.allclose(pos[:, axis], expected, atol=1e-2)
                spread = [round(float(v), 3) for v in pos[:, axis].tolist()]
                # ``expected`` is a torch.Tensor at runtime; mypy loses that in per-file checking (it
                # sees ``sim.env_origins`` as Any and collapses the sum to a dict), so ignore the bogus
                # attr-defined here.
                exp_round = [round(float(v), 3) for v in expected.tolist()]  # type: ignore[attr-defined]
                print(f"  origin {nm}: axis{axis} {spread} (expected {exp_round})  ok={ok_axis}")
                if not ok_axis:
                    print(f"FAIL: {nm} at wrong per-env origin axis{axis}: {spread} != {expected.tolist()}")  # type: ignore[attr-defined]
                    return 1

    # Configured initial velocities (world frame) per standalone free object; get_actor_states
    # reads velocity back in the world frame on every backend.
    vel_cfg = {
        name: (list(o.linear_velocity), list(o.angular_velocity))
        for name, o in config.scene.rigid_objects.items()
        if not o.fixed
    }
    moving = {nm: v for nm, v in vel_cfg.items() if (any(v[0]) or any(v[1])) and nm in free_names}
    for nm, (lin, ang) in moving.items():
        st = sim.get_actor_states([nm], env_ids)  # [num_envs, 13] — check every env
        lin_t = torch.tensor(lin, device=sim.sim_device).expand(sim.num_envs, 3)
        ang_t = torch.tensor(ang, device=sim.sim_device).expand(sim.num_envs, 3)
        lin_ok = torch.allclose(st[:, 7:10], lin_t, atol=5e-2)
        ang_ok = torch.allclose(st[:, 10:13], ang_t, atol=5e-2)
        print(
            f"  vel   {nm}: lin {st[0, 7:10].tolist()} (cfg {lin})  "
            f"ang {st[0, 10:13].tolist()} (cfg {ang})  ok={lin_ok and ang_ok}"
        )
        if not (lin_ok and ang_ok):
            print(
                f"FAIL: {nm} initial velocity read-back "
                f"lin={st[:, 7:10].tolist()}/{lin} ang={st[:, 10:13].tolist()}/{ang}"
            )
            return 1

    # Multi-body 1->N: the file's two bodies must keep their authored relative offset,
    # identically across backends AND in every env. The multibody asset authors static_post
    # at +0.5m x from free_box; with the file at an axis-aligned world pose the body-to-body
    # translation must be [0.5, 0, 0] in each env (cross-backend + per-env consistency). The
    # relative offset must survive per-env origin translation: a bug that offsets one body by
    # env_origin but not the other would break this in envs 1..N while passing in env 0.
    if "scene_free_box" in (free_names + static_names) and "scene_static_post" in (free_names + static_names):
        p_free = sim.get_actor_states(["scene_free_box"], env_ids)[:, :3]  # [num_envs, 3]
        p_static = sim.get_actor_states(["scene_static_post"], env_ids)[:, :3]
        offset = p_static - p_free  # [num_envs, 3]
        expected = torch.tensor([0.5, 0.0, 0.0], device=sim.sim_device).expand(sim.num_envs, 3)
        offset_ok = torch.allclose(offset, expected, atol=1e-2)
        offset_env0 = [round(float(v), 4) for v in offset[0].tolist()]
        print(f"OFFSET scene_static_post-scene_free_box env0={offset_env0} all_envs_ok={offset_ok}")
        if not offset_ok:
            print(f"FAIL: body-to-body offset per env {offset.tolist()} != expected [0.5,0,0]")
            return 1

    # Per-object physics override: a configured ``physics`` must reach the spawned body on every
    # backend. Read the live mass and sliding friction back and compare to the config (verifies
    # the physics override path end-to-end, free bodies only).
    from holosoma.utils.simulator_config import SimulatorType

    sim_type = sim.get_simulator_type()

    def _configured_sliding_friction(physics):
        """The sliding/static friction this backend should apply, from its own sub-config."""
        if sim_type == SimulatorType.ISAACSIM:
            return physics.isaacsim.static_friction if physics.isaacsim is not None else None
        if sim_type == SimulatorType.MUJOCO:
            return physics.mujoco.friction[0] if (physics.mujoco is not None and physics.mujoco.friction) else None
        return None

    for nm in free_names:
        obj = free_cfg.get(nm)
        if obj is None or obj.physics is None:
            continue

        if obj.physics.mass is not None:
            for e in range(sim.num_envs):
                got = _object_total_mass(sim, nm, e)
                if got is None:
                    print(f"  mass  {nm}: read-back unsupported on {args.simulator}, skipping")
                    break
                if abs(got - obj.physics.mass) > 1e-3:
                    print(f"FAIL: {nm} env{e} mass {got:.4f} != configured {obj.physics.mass}")
                    return 1
            else:
                print(f"  mass  {nm}: {obj.physics.mass} applied across {sim.num_envs} env(s) OK")

        want_friction = _configured_sliding_friction(obj.physics)
        if want_friction is not None:
            for e in range(sim.num_envs):
                got = _object_sliding_friction(sim, nm, e)
                if got is None:
                    print(f"  fric  {nm}: read-back unsupported on {args.simulator}, skipping")
                    break
                if abs(got - want_friction) > 1e-3:
                    print(f"FAIL: {nm} env{e} sliding friction {got:.4f} != configured {want_friction}")
                    return 1
            else:
                print(f"  fric  {nm}: {want_friction} applied across {sim.num_envs} env(s) OK")

    ok = True
    # Track the MINIMUM z each free body reaches over the window. A free body under gravity
    # always dips below its spawn height; asserting the per-step minimum (rather than only the
    # final z) makes the fall check robust to a transient upward nudge from the un-actuated
    # robot collapsing onto a nearby object near the end of the window — a test-rig artifact
    # (no policy drives the robot here), not a spawn defect. The per-env origin spread above
    # is what this multi-env scenario actually validates.
    z_min = {nm: z0[nm].clone() for nm in free_names}
    for _ in range(args.steps):
        sim.simulate_at_each_physics_step()
        # Drive the render path every step, exactly as the run_sim loop does. Headless: this
        # must be a no-op that does not touch a None viewer. Headful: it draws to the window.
        sim.render()
        for nm in free_names:
            z_min[nm] = torch.minimum(z_min[nm], sim.get_actor_states([nm], env_ids)[:, 2])

    for nm in free_names:
        z1 = sim.get_actor_states([nm], env_ids)[:, 2]  # [num_envs]
        fell = bool(torch.all(z_min[nm] < z0[nm] - 1e-3))  # dipped below spawn height in every env
        print(f"  free  {nm}: z {z0[nm][0]:.4f} -> {z1[0]:.4f} (min {z_min[nm].min():.4f})  fell_all_envs={fell}")
        ok = ok and fell

    # Integrated-motion check: a read-back can pass even if the sim ignored the value, so also
    # confirm the configured velocity moved the body, in every env. Assert the net horizontal
    # displacement magnitude rather than its projection onto lin_h: a spinning box in ground contact
    # can curve away from its launch direction, and the magnitude still fails if the velocity was dropped.
    for nm, (lin, ang) in moving.items():
        st1 = sim.get_actor_states([nm], env_ids)  # [num_envs, 13]
        lin_h = torch.tensor(lin[:2], device=sim.sim_device)  # configured horizontal velocity
        if torch.linalg.norm(lin_h) > 1e-6:
            disp_h = st1[:, :2] - p0[nm][:, :2]  # [num_envs, 2] net horizontal displacement
            dist_h = torch.linalg.norm(disp_h, dim=1)  # [num_envs] direction-agnostic distance
            moved = bool(torch.all(dist_h > 1e-2))
            print(
                f"  move  {nm}: horiz-dist {[round(float(d), 4) for d in dist_h.tolist()]} "
                f"(cfg lin_h {lin[:2]})  ok_all_envs={moved}"
            )
            ok = ok and moved
        if any(ang):
            st1 = sim.get_actor_states([nm], env_ids)  # [num_envs, 13]
            dq = (st1[:, 3:7] - q0[nm]).abs().amax(dim=1)  # [num_envs]
            spun = bool(torch.all(dq > 1e-2))
            print(f"  spin  {nm}: max|dquat|_env0 {float(dq[0]):.4f} (ang_vel {ang})  spun_all_envs={spun}")
            ok = ok and spun
    for nm in static_names:
        z1 = sim.get_actor_states([nm], env_ids)[:, 2]  # [num_envs]
        fixed = bool(torch.all((z1 - z0[nm]).abs() < 1e-3))
        print(f"  static {nm}: z {z0[nm][0]:.4f} -> {z1[0]:.4f}  fixed_all_envs={fixed}")
        ok = ok and fixed

    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    run_and_hard_exit(main)
