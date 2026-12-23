"""Headless cross-backend assertion harness for scene-asset spawning.

Builds a sim for a chosen backend + scene preset WITHOUT the infinite run_sim loop,
steps it a few times, and asserts the configured objects spawned and behave correctly
(free bodies fall under gravity; get_actor_states returns the right shape). Exits 0 on
success, non-zero with a message on failure — so it works as a live integration test
under each backend's launcher (MuJoCo venv, IsaacSim CUDA/EULA).

Usage:
  python scripts/scene_spawn_assert.py --simulator mujoco   --scene g1-largebox
  python scripts/scene_spawn_assert.py --simulator isaaclab2 --scene g1-largebox --num-envs 4
  python scripts/scene_spawn_assert.py --simulator isaaclab2 --scene g1-largebox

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
import math
import sys
from collections.abc import Callable
from pathlib import Path

# This file lives in tests/simulators/, which contains an ``isaacsim/`` subpackage.
# Run as a script, that dir lands on sys.path[0] and shadows the real IsaacSim
# ``isaacsim`` package (breaking ``from isaacsim import SimulationApp``). Drop it; the
# package is imported via its installed location / PYTHONPATH=src/holosoma instead.
if sys.path and sys.path[0].endswith("tests/simulators"):
    sys.path.pop(0)

from holosoma.config_types.light import (
    DEFAULT_LIGHT_KEY,
    DefaultLightConfig,
    DistantLightConfig,
    DomeLightConfig,
    LightConfig,
    RectLightConfig,
    SphereLightConfig,
)
from holosoma.config_types.run_sim import RunSimConfig
from holosoma.config_types.simulator import ISAACLAB_NAMES, IsaacSimRenderConfig, canonical_simulator_name
from holosoma.simulator.shared.object_registry import ObjectType
from tests.simulators import _scene_presets
from tests.simulators._sim_harness import (
    add_isaaclab3_arguments,
    build_run_sim_config,
    configure_isaaclab3,
    launch_simulator,
    run_and_hard_exit,
)

_KIT_ARG_SETTING = "/holosoma/tests/launcherKitArg"
# A setting every rendering-mode preset also sets (to 1.0), so the preset would revert it.
_PRESET_SETTING, _PRESET_OVERRIDE = "/rtx/sceneDb/ambientLightIntensity", 0.25
_DEFAULT_SUN_INTENSITY = 1000.0
_DEFAULT_SUN_COLOR = (1.0, 1.0, 1.0)


def _build_run_sim_config(simulator: str, scene: str, robot: str, terrain: str, record_dir: str | None) -> RunSimConfig:
    """Bridge/gantry-disabled RunSimConfig with optional (default-camera) video — see _sim_harness."""
    return build_run_sim_config(simulator, scene, robot, terrain, record_dir=record_dir)


def _video_panel_centroid(frame) -> tuple[float, float]:
    import numpy as np

    assert frame.ndim == 3 and frame.shape[-1] == 3 and frame.dtype == np.uint8
    channels = frame.astype(np.int16)
    mask = (channels[..., 0] > channels[..., 1] + 40) & (channels[..., 0] > channels[..., 2] + 40)
    rows, cols = np.nonzero(mask)
    assert cols.size > 0.02 * mask.size, f"video panel is missing or black: {cols.size} red pixels"
    assert abs(float(rows.mean()) - (frame.shape[0] - 1) / 2) < frame.shape[0] / 10, (
        "video camera vertical orientation is wrong"
    )
    return float(rows.mean()), float(cols.mean())


def _check_saved_video(movie, snapshots, expected_frame_count: int) -> None:
    """Check the delivered movie against independently retained capture observations."""
    import cv2

    decoder = cv2.VideoCapture(str(movie))
    external_decoder = None
    if not decoder.isOpened():
        # Kit 6.2's OpenCV bundle cannot decode movies. Use the independently
        # delivered artifact through the video extra's external FFmpeg.
        import imageio_ffmpeg
        import numpy as np

        external_decoder = imageio_ffmpeg.read_frames(str(movie), pix_fmt="rgb24")
        metadata = next(external_decoder)
        width, height = metadata["size"]
    frame_count = 0
    try:
        while True:
            if external_decoder is None:
                available, bgr = decoder.read()
                if not available:
                    break
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            else:
                raw_frame = next(external_decoder, None)
                if raw_frame is None:
                    break
                rgb = np.frombuffer(raw_frame, dtype=np.uint8).reshape(height, width, 3)
            if frame_count in snapshots:
                actual_row, actual_col = _video_panel_centroid(rgb)
                expected_row, expected_col = _video_panel_centroid(snapshots[frame_count])
                # Lossy encoding can move boundary pixels. A three-pixel tolerance
                # still rejects a frozen or reordered phase (>20 pixels apart).
                assert abs(actual_row - expected_row) < 3 and abs(actual_col - expected_col) < 3, (
                    f"saved video frame {frame_count} lost panel motion: "
                    f"({actual_row:.1f}, {actual_col:.1f}) != ({expected_row:.1f}, {expected_col:.1f})"
                )
            frame_count += 1
    finally:
        decoder.release()
        if external_decoder is not None:
            external_decoder.close()
    assert frame_count == expected_frame_count, (
        f"saved video contains {frame_count} frames, expected {expected_frame_count}"
    )


def _check_video_freshness(sim, advance_frame: Callable[[], None], *, memory_stage: bool = False) -> None:
    """Move a red panel across a fixed video camera and check the recorded silhouette."""
    from pathlib import Path

    import numpy as np
    import torch

    from holosoma.config_types.video import CartesianCameraConfig, FixedCameraConfig
    from holosoma.hooks import Phase

    recorder = sim.video_recorder
    assert recorder is not None and recorder.is_recording, "video recording did not start"
    assert not sim.tiled_cameras, "video-only probe must not be pumped by a mounted RTX camera"
    if sim.backend.is_isaaclab3 and sim.backend.uses_kit:
        assert sim.backend.is_rendering(sim.sim), "the SDK movie camera did not enable RTX rendering"
        assert sim.sim.get_setting("/isaaclab/video/enabled"), "native headless video intent was not enabled"
        assert sim.sim.cfg.create_stage_in_memory is memory_stage, "requested native stage mode was not applied"
        assert sim.sim.stage.GetPrimAtPath("/World/envs/env_0/holosoma_video_camera").IsValid(), (
            "video camera was authored outside the active simulation stage"
        )
    env_id = recorder.config.record_env_id
    env_ids = torch.tensor([env_id], device=sim.sim_device)
    origin = sim.env_origins[env_id]
    snapshots = {}
    if not sim.backend.is_isaaclab3:
        assert recorder.camera.num_instances == 1, "Lab 2 movies must not allocate a view per training environment"

    def _assert_camera_pose(position, expected_quat=None):
        if not sim.backend.is_isaaclab3:
            # Lab 2 tiled-camera poses are cached unless explicitly requested.
            recorder.camera.cfg.update_latest_camera_pose = True
            recorder.camera.update(dt=0.0, force_recompute=True)
        data = recorder.camera.data
        index = recorder.camera_index
        positions = sim.backend.tensor(data.pos_w)[index : index + 1]
        orientations = sim.backend.quat_from_native(sim.backend.tensor(data.quat_w_opengl))[index : index + 1]
        expected_position = torch.tensor([position], device=positions.device, dtype=positions.dtype)
        assert positions.shape == (1, 3), "record_env_id did not select exactly one camera instance"
        assert torch.allclose(positions, expected_position, atol=1e-5), "video camera pose did not update"
        if expected_quat is not None:
            expected = torch.tensor([expected_quat], device=orientations.device, dtype=orientations.dtype)
            assert orientations.shape == (1, 4)
            assert torch.allclose(
                (orientations * expected).sum(-1).abs(), torch.ones(1, device=orientations.device), atol=1e-5
            ), "video camera orientation does not follow the OpenGL look-at convention"

    origin_xyz = origin.tolist()
    forward_x_quat = [0.5, -0.5, -0.5, 0.5]
    robot_state = sim.get_actor_states(["robot"], env_ids).clone()
    camera_offset = [0.1, -0.2, 0.3]
    recorder.camera_controller.config = CartesianCameraConfig(
        offset=camera_offset,
        target_offset=[1.1, -0.2, 0.3],
        smoothing=0.0,
        tracking_body_name=sim.robot_config.body_names[0],
    )
    for root_offset in [[0.4, -20.0, 3.0], [0.8, -19.0, 3.2]]:
        moved_robot = robot_state.clone()
        moved_robot[0, :3] = origin + torch.tensor(root_offset, device=sim.sim_device)
        moved_robot[0, 7:] = 0.0
        sim.set_actor_states(["robot"], env_ids, moved_robot)
        sim.forward_kinematics()
        sim.hooks.emit(Phase.FRAME_END)
        expected_eye = [origin_xyz[axis] + root_offset[axis] + camera_offset[axis] for axis in range(3)]
        _assert_camera_pose(expected_eye, forward_x_quat)
    # Keep the uncontrolled robot clear of the panel after checking tracking.
    # IsaacSim's scene spawn pose does not use create_envs' base_init_state.
    parked_robot = robot_state.clone()
    parked_robot[0, :3] = origin + torch.tensor([0.0, -20.0, 3.0], device=sim.sim_device)
    parked_robot[0, 7:] = 0.0
    sim.set_actor_states(["robot"], env_ids, parked_robot)
    recorder.camera_controller.reset()

    # Independent OpenGL solutions: local -Z looks along world +X or +Y, and local +Y stays +Z.
    # A frozen view, WXYZ write into the native XYZW view, or transposed look-at rotation fails.
    for forward, expected_quat in [
        ([1.0, 0.0, 0.0], forward_x_quat),
        ([0.0, 1.0, 0.0], [2**-0.5, 0.0, 0.0, 2**-0.5]),
    ]:
        position = [origin_xyz[0] + 0.1, origin_xyz[1] - 0.2, origin_xyz[2] + 0.79]
        target = [position[axis] + forward[axis] for axis in range(3)]
        recorder.camera_controller.config = FixedCameraConfig(position=position, target=target)
        sim.hooks.emit(Phase.FRAME_END)
        _assert_camera_pose(position, expected_quat)

    pose_probe_frames = 4
    assert len(recorder.video_frames) == pose_probe_frames, "Each pose probe must capture one frame."
    if sim.backend.is_isaaclab3 and sim.backend.uses_newton and sim.backend.options.renderer == "newton_warp":
        # In the +X view the bottom strip sees only the checkerboard floor.
        # A camera that traces the cyan collision plane returns a uniform strip.
        floor = recorder.video_frames[pose_probe_frames - 2][-8:, 8:-8]
        assert np.ptp(floor, axis=(0, 1)).min() >= 20, "Warp video did not show the floor's checkerboard texture."

    def _capture_at_y(y, *, camera_y=0.0):
        position = [origin_xyz[0], origin_xyz[1] + camera_y, origin_xyz[2] + 0.79]
        recorder.camera_controller.config = FixedCameraConfig(
            position=position,
            target=[origin_xyz[0] + 1.0, origin_xyz[1] + camera_y, origin_xyz[2] + 0.79],
        )
        state = sim.get_actor_states(["panel"], env_ids).clone()
        state[0, :3] = origin + torch.tensor([1.0, y, 0.79], device=sim.sim_device)
        state[0, 7:] = 0.0
        sim.set_actor_states(["panel"], env_ids, state)
        # Use the same lifecycle/cadence as direct simulation. An explicit
        # sim.render() here would conceal a broken headless video render path.
        for _ in range(12):
            advance_frame()
        _assert_camera_pose(position, forward_x_quat)
        frame = recorder.video_frames[-1].copy()
        snapshots[len(recorder.video_frames) - 1] = frame
        return _video_panel_centroid(frame)[1]

    right = _capture_at_y(-0.25)
    left = _capture_at_y(0.25)
    returned = _capture_at_y(-0.25)
    # Looking along +X with +Z up, +Y is image-left. A frozen frame, an empty
    # annotator, mirrored camera, or wrong env camera cannot satisfy both moves.
    assert right - left > 20, f"video did not track +Y panel movement: right={right:.1f}, left={left:.1f}"
    assert abs(returned - right) < 4, f"video did not return to its original view: {returned:.1f} vs {right:.1f}"
    camera_left = _capture_at_y(0.0, camera_y=-0.25)
    camera_right = _capture_at_y(0.0, camera_y=0.25)
    camera_returned = _capture_at_y(0.0, camera_y=-0.25)
    assert camera_right - camera_left > 20, "moving the video camera did not change the rendered panel position"
    assert abs(camera_returned - camera_left) < 4, "video did not return after the camera moved back"
    expected_frames = pose_probe_frames + 72
    assert len(recorder.video_frames) == expected_frames, "FRAME_END did not capture one frame per control step"
    for index, snapshot in snapshots.items():
        np.testing.assert_array_equal(
            recorder.video_frames[index], snapshot, err_msg=f"stored video frame {index} changed after capture"
        )
    sim.hooks.emit(Phase.EPISODE_END, env_ids)
    movies = list(Path(recorder.config.save_dir).glob("**/*.mp4"))
    assert movies and all(movie.stat().st_size > 0 for movie in movies), "video encoder did not save a movie"
    assert len(movies) == 1, "The recording should produce one movie."
    _check_saved_video(movies[0], snapshots, expected_frame_count=expected_frames)
    print(
        f"PASS: video-only panel motion right={right:.1f} left={left:.1f} returned={returned:.1f}; "
        f"camera motion left={camera_left:.1f} right={camera_right:.1f}; movie saved"
    )


def _check_lab3_movie(config: RunSimConfig, args: argparse.Namespace) -> int:
    with config.create_task() as task:
        from holosoma.simulator.isaacsim.isaacsim import IsaacSim
        from holosoma.simulator.isaacsim.video_recorder import IsaacSimVideoRecorder

        sim = task.simulator
        assert isinstance(sim, IsaacSim)
        recorder = sim.video_recorder
        assert isinstance(recorder, IsaacSimVideoRecorder)
        uses_kit = sim.backend.uses_kit
        task.reset_envs_idx()
        _check_video_freshness(sim, task.step, memory_stage=args.create_stage_in_memory)
        task.close()
        assert recorder.camera is None and recorder.worker_stopped, "SDK movie recorder did not close."
        assert recorder._usd_view is None, "SDK movie pose view remained open."
        if uses_kit and args.result_file:
            # Kit can exit the child during application close.
            Path(args.result_file).write_text("OK\n")

    if not uses_kit:
        from isaaclab.sim import SimulationContext

        assert SimulationContext.instance() is None, "The standalone simulation context remained open."
    return 0


def _object_total_mass(sim, name, env_id):
    """Total mass of object ``name`` in env ``env_id``, read from the live backend.

    Reads each backend's native property so a configured ``physics.mass`` override can be
    verified end-to-end at spawn. Returns ``None`` on a backend without a mass read here.
    """
    from holosoma.utils.simulator_config import SimulatorType

    sim_type = sim.get_simulator_type()
    if sim_type == SimulatorType.ISAACSIM:
        # IsaacLab RigidObject: per-body masses from the PhysX view, shape [num_envs, num_bodies].
        asset = sim.scene.rigid_objects[name]
        if sim.backend.is_isaaclab3:
            import warp as wp

            if sim.simulator_config.sim.isaaclab3.physics_backend == "newton":
                model = sim.sim.physics_manager.backend.model
                masses = wp.to_torch(asset.root_view.get_attribute("body_mass", model)[:, 0])
            elif not sim.backend.uses_kit:
                from isaaclab_ov import tensor_types as TT

                masses = wp.to_torch(asset.root_view.get_attribute(TT.RIGID_BODY_MASS))
            else:
                masses = wp.to_torch(asset.root_view.get_masses())
        else:
            masses = asset.root_physx_view.get_masses()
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
        from pxr import UsdPhysics, UsdShade

        stage = sim.backend.stage_utils.get_current_stage()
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
    parser.add_argument(
        "--simulator", required=True, type=canonical_simulator_name, choices=["mujoco", "mjwarp", *ISAACLAB_NAMES]
    )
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
    # IsaacSim-only lighting probe: inject a SceneConfig.lights rig (one of each supported type), launch,
    # then assert each environment got its own authored UsdLux lights, and exit.
    parser.add_argument("--probe-lights", action="store_true")
    # Save a movie of the run to this directory (records every episode, headless or headful).
    # Uses the backend's own video recorder, so it works on every backend.
    parser.add_argument("--record", default=None, metavar="DIR", help="save a video of the run to DIR")
    parser.add_argument("--probe-video-freshness", action="store_true", help="check video-only headless motion")
    parser.add_argument("--create-stage-in-memory", action="store_true", help="use the native Lab 3 memory stage")
    add_isaaclab3_arguments(parser)
    parser.add_argument("--result-file", default=None, help="write 'OK' after all checks pass")
    args = parser.parse_args()
    code = _check(args, parser)
    if code == 0 and args.result_file:
        with open(args.result_file, "w") as fh:
            fh.write("OK")
    return code


def _check(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    """Build the sim for ``args`` and run its checks; returns 0 when all pass."""
    headless = args.headless == "true"

    if args.probe_video_freshness:
        if args.simulator not in ISAACLAB_NAMES or args.record is None:
            parser.error("--probe-video-freshness requires an Isaac Sim preset and --record DIR")
        from tests.simulators import _camera_presets  # noqa: F401  # Registers the panel-target scene.

        args.scene = "panel-target"
    config = _build_run_sim_config(args.simulator, args.scene, args.robot, args.terrain, args.record)
    config = configure_isaaclab3(config, args)
    if args.probe_video_freshness:
        from holosoma.config_types.video import FixedCameraConfig

        video = dataclasses.replace(
            config.logger.video,
            width=128,
            height=96,
            vertical_fov=60.0,
            record_env_id=args.num_envs - 1,
            show_command_overlay=False,
            use_recording_thread=False,
            camera=FixedCameraConfig(position=[0.0, 0.0, 0.79], target=[1.0, 0.0, 0.79]),
        )
        config = dataclasses.replace(config, logger=dataclasses.replace(config.logger, video=video))
    if args.create_stage_in_memory:
        simulator_config = dataclasses.replace(
            config.simulator.config,
            sim=dataclasses.replace(
                config.simulator.config.sim,
                isaaclab3=dataclasses.replace(config.simulator.config.sim.isaaclab3, create_stage_in_memory=True),
            ),
        )
        config = dataclasses.replace(config, simulator=dataclasses.replace(config.simulator, config=simulator_config))
    if args.probe_isaacsim_render_config:
        if args.simulator not in ISAACLAB_NAMES:
            parser.error("--probe-isaacsim-render-config requires an Isaac Sim preset")
        render_config = IsaacSimRenderConfig(
            rendering_mode=args.rendering_mode,
            kit_args=(
                f"--{_KIT_ARG_SETTING}={args.kit_arg_sentinel} --{_PRESET_SETTING}={_PRESET_OVERRIDE}"
                if args.kit_arg_sentinel is not None
                else ""
            ),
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
    if args.probe_lights:
        if args.simulator not in ISAACLAB_NAMES:
            parser.error("--probe-lights requires an Isaac Sim preset")
        # One light per type, each exercising a distinct field the probe then checks on the authored
        # prim: distant carries color-temperature + angle, dome an HDRI texture, sphere a radius, rect
        # an exposure. sun/panel also carry a 90°-about-X orientation and lamp/panel a position, so the
        # probe verifies the translate/orient ops (not just the prim type + photometrics).
        _ROT_X_90 = (0.70710678, 0.70710678, 0.0, 0.0)  # rotates the default -Z emission axis to +Y
        rig: dict[str, LightConfig] = {
            "sun": DistantLightConfig(intensity=2000.0, angle=1.0, color_temperature_k=6500.0, orientation=_ROT_X_90),
            "dome": DomeLightConfig(intensity=800.0, texture_file="/tmp/probe_env.exr", orientation=_ROT_X_90),
            "lamp": SphereLightConfig(radius=0.4, position=(0.0, 0.0, 3.0), intensity=1500.0, color=(0.2, 0.4, 0.6)),
            "panel": RectLightConfig(
                width=0.2, height=0.3, position=(1.0, 0.0, 3.0), exposure=2.0, orientation=_ROT_X_90, normalize=False
            ),
        }
        config = dataclasses.replace(
            config,
            scene=dataclasses.replace(config.scene, lights=rig),
        )
    device = "cuda:0" if args.simulator != "mujoco" else "cpu"
    # num_envs must be set on the training config too: backends size their per-env state
    # tensors (Warp qpos/qvel, IsaacSim buffers) from training_config.num_envs at
    # setup()/load_assets(), before create_envs(n,...) runs. Passing n only to create_envs
    # leaves the tensors sized for 1 env and indexing env 1..n-1 is out of bounds.
    config = dataclasses.replace(
        config,
        device=device,
        training=dataclasses.replace(config.training, num_envs=args.num_envs, headless=headless),
    )

    if args.probe_video_freshness and args.simulator == "isaaclab3":
        return _check_lab3_movie(config, args)

    sim, device, _app = launch_simulator(config, device=device)
    if args.probe_isaacsim_render_config:
        if args.rendering_mode is not None or args.kit_arg_sentinel is not None:
            import carb

            settings = carb.settings.get_settings()
        if args.rendering_mode is not None:
            if sim.backend.is_isaaclab3:
                expected_dlss = {"performance": 0, "balanced": 1, "quality": 2}[args.rendering_mode]
                quality = args.rendering_mode == "quality"
                for path, expected in (
                    ("/rtx/post/dlss/execMode", expected_dlss),
                    ("/rtx/reflections/enabled", quality),
                    ("/rtx/indirectDiffuse/enabled", quality),
                ):
                    actual = settings.get(path)
                    if actual != expected:
                        print(f"FAIL: rendering setting {path}={actual!r} != configured {expected!r}")
                        return 1
            else:
                actual_mode = settings.get("/isaaclab/rendering/rendering_mode")
                if actual_mode != args.rendering_mode:
                    print(f"FAIL: rendering mode {actual_mode!r} != configured {args.rendering_mode!r}")
                    return 1
        if args.kit_arg_sentinel is not None:
            actual_sentinel = settings.get(_KIT_ARG_SETTING)
            if actual_sentinel != args.kit_arg_sentinel:
                print(f"FAIL: Kit arg setting {actual_sentinel!r} != configured {args.kit_arg_sentinel!r}")
                return 1
            actual_override = settings.get(_PRESET_SETTING)
            if actual_override != _PRESET_OVERRIDE:
                print(f"FAIL: Kit arg {_PRESET_SETTING} {actual_override!r} != configured {_PRESET_OVERRIDE!r}")
                return 1
        from pxr import UsdLux

        stage = sim.backend.stage_utils.get_current_stage()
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
        if args.result_file:
            Path(args.result_file).write_text("OK\n")
        return 0

    if args.probe_lights:
        from pxr import Gf, UsdGeom, UsdLux

        stage = sim.backend.stage_utils.get_current_stage()

        def _local_xf(prim):
            return UsdGeom.Xformable(prim).GetLocalTransformation()

        def _emit_dir(prim):
            # The light's local -Z emission axis after its orientation; sign-invariant, so it verifies
            # the orient op regardless of which quaternion sign the spawner stored.
            d = _local_xf(prim).TransformDir(Gf.Vec3d(0.0, 0.0, -1.0))
            return (d[0], d[1], d[2])

        # Global lights (dome, distant) illuminate the whole stage and are authored once at /World.
        global_expected = {"sun": UsdLux.DistantLight, "dome": UsdLux.DomeLight}
        # Positioned lights (sphere, rect) are authored per environment by cloning.
        per_env_expected = {"lamp": UsdLux.SphereLight, "panel": UsdLux.RectLight}

        global_base = "/World/Lights"
        for name, schema in global_expected.items():
            path = f"{global_base}/{name}"
            prim = stage.GetPrimAtPath(path)
            if not prim.IsValid():
                print(f"FAIL: {path} missing")
                return 1
            if not schema(prim):
                print(f"FAIL: {path} type {prim.GetTypeName()!r} is not {schema.__name__}")
                return 1
            # A global light must NOT be duplicated per environment (that would multiply its intensity).
            if stage.GetPrimAtPath(f"/World/envs/env_0/Lights/{name}").IsValid():
                print(f"FAIL: global light {name!r} was also authored per-env")
                return 1

        # Every environment must have its own copy of each positioned light, with the right UsdLux type.
        for env in range(args.num_envs):
            for name, schema in per_env_expected.items():
                path = f"/World/envs/env_{env}/Lights/{name}"
                prim = stage.GetPrimAtPath(path)
                if not prim.IsValid():
                    print(f"FAIL: {path} missing")
                    return 1
                if not schema(prim):
                    print(f"FAIL: {path} type {prim.GetTypeName()!r} is not {schema.__name__}")
                    return 1

        # Photometrics + geometry are checked on the single global copy / each positioned light's env_0
        # copy, so a builder that authored the right prim type but dropped attributes is caught.
        per_env_base = "/World/envs/env_0/Lights"
        sun = UsdLux.DistantLight(stage.GetPrimAtPath(f"{global_base}/sun"))
        if abs(float(sun.GetIntensityAttr().Get()) - 2000.0) > 1e-3:
            print(f"FAIL: sun intensity={sun.GetIntensityAttr().Get()} != 2000")
            return 1
        # angle is configured in radians (1.0) and authored to UsdLux in its native degrees.
        expected_angle_deg = math.degrees(1.0)
        if abs(float(sun.GetAngleAttr().Get()) - expected_angle_deg) > 1e-4:
            print(f"FAIL: sun angle={sun.GetAngleAttr().Get()} != {expected_angle_deg}")
            return 1
        if not sun.GetEnableColorTemperatureAttr().Get():
            print("FAIL: sun color temperature not enabled")
            return 1
        if abs(float(sun.GetColorTemperatureAttr().Get()) - 6500.0) > 1e-3:
            print(f"FAIL: sun colorTemperature={sun.GetColorTemperatureAttr().Get()} != 6500")
            return 1
        sun_dir = _emit_dir(sun.GetPrim())
        if max(abs(a - b) for a, b in zip(sun_dir, (0.0, 1.0, 0.0), strict=False)) > 1e-6:
            print(f"FAIL: sun emission dir={sun_dir} != (0, 1, 0)")
            return 1

        lamp = UsdLux.SphereLight(stage.GetPrimAtPath(f"{per_env_base}/lamp"))
        if abs(float(lamp.GetRadiusAttr().Get()) - 0.4) > 1e-4:
            print(f"FAIL: lamp radius={lamp.GetRadiusAttr().Get()} != 0.4")
            return 1
        if abs(float(lamp.GetIntensityAttr().Get()) - 1500.0) > 1e-3:
            print(f"FAIL: lamp intensity={lamp.GetIntensityAttr().Get()} != 1500")
            return 1
        lamp_pos = _local_xf(lamp.GetPrim()).ExtractTranslation()
        if max(abs(a - b) for a, b in zip(lamp_pos, (0.0, 0.0, 3.0), strict=False)) > 1e-5:
            print(f"FAIL: lamp position={tuple(lamp_pos)} != (0, 0, 3)")
            return 1
        lamp_color = tuple(float(channel) for channel in lamp.GetColorAttr().Get())
        if max(abs(a - b) for a, b in zip(lamp_color, (0.2, 0.4, 0.6), strict=False)) > 1e-5:
            print(f"FAIL: lamp color={lamp_color} != (0.2, 0.4, 0.6)")
            return 1

        panel = UsdLux.RectLight(stage.GetPrimAtPath(f"{per_env_base}/panel"))
        if abs(float(panel.GetWidthAttr().Get()) - 0.2) > 1e-6:
            print(f"FAIL: panel width={panel.GetWidthAttr().Get()} != 0.2")
            return 1
        if abs(float(panel.GetHeightAttr().Get()) - 0.3) > 1e-6:
            print(f"FAIL: panel height={panel.GetHeightAttr().Get()} != 0.3")
            return 1
        if abs(float(panel.GetExposureAttr().Get()) - 2.0) > 1e-3:
            print(f"FAIL: panel exposure={panel.GetExposureAttr().Get()} != 2.0")
            return 1
        panel_pos = _local_xf(panel.GetPrim()).ExtractTranslation()
        if max(abs(a - b) for a, b in zip(panel_pos, (1.0, 0.0, 3.0), strict=False)) > 1e-5:
            print(f"FAIL: panel position={tuple(panel_pos)} != (1, 0, 3)")
            return 1
        panel_dir = _emit_dir(panel.GetPrim())
        if max(abs(a - b) for a, b in zip(panel_dir, (0.0, 1.0, 0.0), strict=False)) > 1e-6:
            print(f"FAIL: panel emission dir={panel_dir} != (0, 1, 0)")
            return 1
        if panel.GetNormalizeAttr().Get():
            print("FAIL: panel normalize is True, expected False")
            return 1

        dome = UsdLux.DomeLight(stage.GetPrimAtPath(f"{global_base}/dome"))
        dome_tex = dome.GetTextureFileAttr().Get()
        if dome_tex is None or dome_tex.path != "/tmp/probe_env.exr":
            print(f"FAIL: dome texture={dome_tex!r} != /tmp/probe_env.exr")
            return 1
        dome_dir = _emit_dir(dome.GetPrim())
        if max(abs(a - b) for a, b in zip(dome_dir, (0.0, 1.0, 0.0), strict=False)) > 1e-6:
            print(f"FAIL: dome emission dir={dome_dir} != (0, 1, 0)")
            return 1

        if stage.GetPrimAtPath(f"{global_base}/{DEFAULT_LIGHT_KEY}").IsValid():
            print(f"FAIL: default '{DEFAULT_LIGHT_KEY}' sun present despite a configured lights rig")
            return 1
        print(f"PASS: SceneConfig.lights authored the expected UsdLux prims in each of {args.num_envs} envs")
        if args.result_file:
            Path(args.result_file).write_text("OK\n")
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
    # Park the robot far from the objects. This harness spawns a full robot alongside the scene
    # but drives NO policy, so it collapses under gravity; a free object near its footprint gets
    # struck by the falling limbs, producing chaotic per-env/per-run displacement that corrupts the
    # fall/velocity checks (a test-rig artifact, not a spawn defect). Objects live within ~2m of
    # each env origin, so shove the robot 20m along -y — away from every scene object AND off the
    # +x axis the per-env origins spread along (so it can't land in a neighbour env). One lever
    # here immunises every scene preset, present and future, instead of tuning each object's pose.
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

    # Backends set up their recorder during simulator preparation. FRAME_END
    # captures recorded frames; on_episode_end encodes and writes the file.
    if sim.video_recorder is not None:
        sim.video_recorder.setup_recording()
        sim.video_recorder.on_episode_start(torch.tensor([sim.video_recorder.config.record_env_id]))
    if args.probe_video_freshness:
        from holosoma.hooks import Phase

        recorder = sim.video_recorder
        decimation = sim.simulator_config.sim.control_decimation_steps

        def advance_frame() -> None:
            sim.hooks.emit(Phase.FRAME_BEGIN)
            for _ in range(decimation):
                sim.simulate_at_each_physics_step()
            sim.hooks.emit(Phase.FRAME_END)

        _check_video_freshness(sim, advance_frame, memory_stage=args.create_stage_in_memory)
        recorder.cleanup()
        assert recorder.camera is None and recorder.worker_stopped, "SDK movie recorder did not close"
        return 0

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
    free_cfg = {name: o for name, o in config.scene.objects.items() if not o.fixed}
    if n > 1:
        unique_origins = torch.unique(actual_env_origins, dim=0)
        if unique_origins.shape[0] != n:
            print(f"FAIL: only {unique_origins.shape[0]} distinct environment origins for {n} environments")
            return 1
        for nm in free_names:
            obj = free_cfg.get(nm)
            if obj is None:  # scene-file body (no standalone ObjectConfig) — skip here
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

    # Configured initial velocities (world frame) per standalone free object. The preset
    # uses an identity initial orientation, so world == body frame and the read-back here
    # matches the config directly on every backend (MuJoCo returns body-local velocity).
    vel_cfg = {
        name: (list(o.linear_velocity), list(o.angular_velocity))
        for name, o in config.scene.objects.items()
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
        if sim.video_recorder is not None:
            from holosoma.hooks import Phase

            sim.hooks.emit(Phase.FRAME_END)
        for nm in free_names:
            z_min[nm] = torch.minimum(z_min[nm], sim.get_actor_states([nm], env_ids)[:, 2])

    for nm in free_names:
        z1 = sim.get_actor_states([nm], env_ids)[:, 2]  # [num_envs]
        fell = bool(torch.all(z_min[nm] < z0[nm] - 1e-3))  # dipped below spawn height in every env
        print(f"  free  {nm}: z {z0[nm][0]:.4f} -> {z1[0]:.4f} (min {z_min[nm].min():.4f})  fell_all_envs={fell}")
        ok = ok and fell

    # Integrated-motion check: a read-back can pass even if the sim ignored the value, so also
    # confirm the configured velocity actually moved the body, in every env. We assert the net
    # HORIZONTAL displacement MAGNITUDE (gravity excludes z), not the signed projection onto the
    # configured velocity direction: the freejoint velocity is body-local, so a strong angular
    # velocity (here 3 rad/s about z) rotates the linear-velocity direction over the window and
    # the body traces a near-circular arc whose net displacement no longer points along the
    # initial lin_h. A signed projection onto lin_h therefore shrinks toward (or past) zero even
    # though the body clearly moved. The magnitude is direction-agnostic: it can't be cancelled by
    # rotation, still fails loud if the velocity were dropped (a stationary body stays put), and
    # z is excluded so gravity/fall never contributes. (The velocity_box preset also spawns the
    # box clear of the robot so the falling un-actuated robot can't perturb this measurement.)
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

    # Behavioral friction probe: two boxes pushed identically, differing ONLY in friction, must
    # slide different distances — the low-friction box farther. This proves the configured
    # friction governs what PhysX/MuJoCo integrate at contact, independent of which buffer a
    # read-back inspects. Net horizontal travel from spawn; checked in every env.
    if "box_lowfric" in free_names and "box_highfric" in free_names:
        lo = sim.get_actor_states(["box_lowfric"], env_ids)[:, :2] - p0["box_lowfric"][:, :2]
        hi = sim.get_actor_states(["box_highfric"], env_ids)[:, :2] - p0["box_highfric"][:, :2]
        lo_d = torch.linalg.norm(lo, dim=1)  # [num_envs] slide distance, low friction
        hi_d = torch.linalg.norm(hi, dim=1)  # [num_envs] slide distance, high friction
        # Require a clear separation (not just >) so numerical noise can't pass it.
        slid_farther = bool(torch.all(lo_d > hi_d + 0.05))
        print(
            f"  fric-slide: low={[round(float(v), 3) for v in lo_d.tolist()]} "
            f"high={[round(float(v), 3) for v in hi_d.tolist()]}  low>high_all_envs={slid_farther}"
        )
        if not slid_farther:
            print("FAIL: low-friction box did not slide measurably farther than high-friction box")
            ok = False

    print("PASS" if ok else "FAIL")
    code = 0 if ok else 1

    # Finalize the movie (encode + write) BEFORE any hard-exit below, which would skip it.
    if sim.video_recorder is not None:
        sim.video_recorder.on_episode_end(torch.tensor([sim.video_recorder.config.record_env_id]))
        print(f"VIDEO saved under {args.record}")

    return code


if __name__ == "__main__":
    if "--probe-video-freshness" in sys.argv and {"isaaclab3", "--simulator=isaaclab3"}.intersection(sys.argv):
        sys.exit(main())
    run_and_hard_exit(main)
