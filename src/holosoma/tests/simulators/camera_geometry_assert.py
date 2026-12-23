"""Quantitative cross-backend camera-geometry assertions.

Verifies the camera's projection is geometrically correct, with numeric thresholds applied
identically on every backend:

  1. Centering: the panel's silhouette centroid sits at the principal point (within tol).
  2. Resolution: the frame is exactly W x H.
  3. Field of view: the panel's measured pixel extents match the pinhole projection predicted from
     the camera's intrinsics (``vertical_fov``, or ``intrinsics`` with ``--intrinsics``), the
     camera-to-panel distance, and the panel's real size: px = f * size / d
  4. No distortion: the silhouette is symmetric about the principal point, and its aspect ratio
     is fx / fy for the (square) panel.

The panel is a flat bright-red rectangle of known size at a known distance directly ahead,
segmentable by R dominance.

Run per backend:
    python tests/simulators/camera_geometry_assert.py --simulator mujoco
    python tests/simulators/camera_geometry_assert.py --simulator mjwarp --num-envs 2
Exits 0 PASS, 1 FAIL, 77 SKIP.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from typing import TYPE_CHECKING, cast

if sys.path and sys.path[0].endswith("simulators"):
    sys.path.pop(0)

from holosoma.config_types.simulator import ISAACLAB_NAMES, canonical_simulator_name
from tests.simulators._sim_harness import (
    add_isaaclab3_arguments,
    build_run_sim_config,
    configure_isaaclab3,
    launch_simulator,
    run_and_hard_exit,
    step,
    steps_for_seconds,
)

if TYPE_CHECKING:
    from holosoma.config_types.sensor import CameraSensorConfig
    from holosoma.utils.simulator_config import SimulatorType

SKIP_EXIT_CODE = 77
_ROLLED_CAM = "front_cam_rolled"


def _red_mask(env_img):
    """Boolean [H,W] mask of red-panel pixels (R clearly dominant over G and B)."""
    r = env_img[..., 0].to(int)
    g = env_img[..., 1].to(int)
    b = env_img[..., 2].to(int)
    return (r > g + 40) & (r > b + 40)


def _measure(mask):
    """Return (count, row_centroid, col_centroid, row_extent, col_extent) of a boolean mask."""
    import torch

    ys, xs = torch.nonzero(mask, as_tuple=True)
    if ys.numel() == 0:
        return 0, 0.0, 0.0, 0.0, 0.0
    return (
        int(ys.numel()),
        float(ys.float().mean()),
        float(xs.float().mean()),
        float(ys.max() - ys.min() + 1),
        float(xs.max() - xs.min() + 1),
    )


def _check_geometry(img, cam, simulator_type: SimulatorType, cam_to_panel_dist, panel_half_size, label):
    """All geometry assertions on one env's frame. Returns list of failure strings."""
    fails = []
    h, w, _ = img.shape
    mask = _red_mask(img)
    count, rc, cc, r_ext, c_ext = _measure(mask)

    # Require the panel to cover at least 2% of the frame before measuring geometry.
    if count < 0.02 * h * w:
        return [f"{label}: panel barely visible ({count}/{h * w} red px); cannot assert geometry"]

    # The panel center lies on the optical axis, so it projects to the principal point.
    fx, fy, center_c, center_r = cam.rendered_pinhole_intrinsics(simulator_type)

    # 1. Centering: silhouette centroid at the principal point within 8% of the dimension.
    cx_tol, cy_tol = 0.08 * w, 0.08 * h
    if abs(cc - center_c) > cx_tol:
        fails.append(f"{label}: horizontal centroid {cc:.1f} not at principal point {center_c:.1f} (tol {cx_tol:.1f})")
    if abs(rc - center_r) > cy_tol:
        fails.append(f"{label}: vertical centroid {rc:.1f} not at principal point {center_r:.1f} (tol {cy_tol:.1f})")

    # 3. Field of view: predicted pixel extents for a pinhole camera, f * size / distance.
    predicted_px_height = fy * (2 * panel_half_size) / cam_to_panel_dist
    predicted_px_width = fx * (2 * panel_half_size) / cam_to_panel_dist
    # 15% tolerance absorbs per-engine silhouette bleed of ~1-2px/side at 64px.
    if abs(r_ext - predicted_px_height) > 0.15 * predicted_px_height:
        fails.append(
            f"{label}: panel pixel height {r_ext:.1f} != predicted {predicted_px_height:.1f} "
            f"(fy={fy:.2f}px, d={cam_to_panel_dist:.2f}m, size={2 * panel_half_size}m); projection mismatch"
        )
    if abs(c_ext - predicted_px_width) > 0.15 * predicted_px_width:
        fails.append(
            f"{label}: panel pixel width {c_ext:.1f} != predicted {predicted_px_width:.1f} "
            f"(fx={fx:.2f}px, d={cam_to_panel_dist:.2f}m, size={2 * panel_half_size}m); projection mismatch"
        )

    # 4. No distortion: the square panel's silhouette aspect is fx / fy, and its margins are
    # symmetric about the principal point.
    aspect = (c_ext / max(1.0, r_ext)) / (fx / fy)
    if not (0.85 <= aspect <= 1.18):
        fails.append(f"{label}: silhouette aspect {aspect:.2f} of fx/fy not ~1.0 (square panel) -> distortion/shear")
    ys, xs = mask.nonzero(as_tuple=True)
    left_m, right_m = float(xs.min()), float(w - 1 - xs.max())
    top_m, bot_m = float(ys.min()), float(h - 1 - ys.max())
    if abs((left_m - right_m) - (2 * center_c - (w - 1))) > 0.10 * w:
        fails.append(f"{label}: L/R margins {left_m:.1f}/{right_m:.1f} not symmetric about cx={center_c:.1f}")
    if abs((top_m - bot_m) - (2 * center_r - (h - 1))) > 0.10 * h:
        fails.append(f"{label}: T/B margins {top_m:.1f}/{bot_m:.1f} not symmetric about cy={center_r:.1f}")
    return fails


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--simulator", required=True, type=canonical_simulator_name, choices=["mujoco", "mjwarp", *ISAACLAB_NAMES]
    )
    parser.add_argument("--robot", default="g1-29dof")
    parser.add_argument("--terrain", default="terrain_locomotion_plane")
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--headless", choices=["true", "false"], default="true")
    parser.add_argument("--result-file", default=None, help="write PASS/FAIL here before teardown")
    parser.add_argument(
        "--intrinsics", action="store_true", help="use calibrated intrinsics with an off-centre principal point"
    )
    parser.add_argument(
        "--non-square-pixels",
        choices=["fy", "fx", "mean"],
        default=None,
        help="with --intrinsics on Isaac Sim, give fx != fy and render them with this isaacsim.non_square_pixels",
    )
    add_isaaclab3_arguments(parser)
    args = parser.parse_args()

    from holosoma.config_types.sensor import CameraIntrinsicsConfig
    from holosoma.utils.simulator_config import SimulatorType
    from tests.simulators import _camera_presets

    headless = args.headless == "true"
    sim_arg = "mujoco" if args.simulator == "mjwarp" else args.simulator
    simulator_type = SimulatorType.ISAACSIM if args.simulator in ISAACLAB_NAMES else SimulatorType(sim_arg)
    sensors = _camera_presets.front_cam
    if args.intrinsics:
        # Isaac Sim renders square pixels, so it gets fx == fy unless --non-square-pixels picks the rendered
        # focal length. On MuJoCo, fx/fy = 0.75 puts a square-pixel render outside the size and aspect tolerances.
        square = args.simulator in ISAACLAB_NAMES and args.non_square_pixels is None
        intrinsics = CameraIntrinsicsConfig(fx=55.0 if square else 45.0, fy=55.0 if square else 60.0, cx=40.0, cy=26.0)
        cam = dataclasses.replace(sensors["front_cam"], intrinsics=intrinsics)
        if args.non_square_pixels is not None:
            isaacsim = dataclasses.replace(cam.isaacsim, non_square_pixels=args.non_square_pixels)
            cam = dataclasses.replace(cam, isaacsim=isaacsim)
        # Twin rolled 180 deg about the optical axis (camera -Z): its image is the first one rotated
        # about the rendered principal point.
        import torch

        from holosoma.utils.rotations import quat_mul

        rolled = quat_mul(torch.tensor(cam.mount.orientation), torch.tensor([0.0, 0.0, 0.0, 1.0]), w_last=False)
        rolled_mount = dataclasses.replace(cam.mount, orientation=rolled.tolist())
        sensors = {"front_cam": cam, _ROLLED_CAM: dataclasses.replace(cam, mount=rolled_mount)}
    config = build_run_sim_config(sim_arg, "panel-target", args.robot, args.terrain, sensors=sensors)
    if args.simulator == "mjwarp":
        config = _camera_presets.as_mjwarp(config)
    config = configure_isaaclab3(config, args)

    device = "cuda:0" if args.simulator != "mujoco" else "cpu"
    config = dataclasses.replace(
        config, device=device, training=dataclasses.replace(config.training, num_envs=args.num_envs)
    )

    sim, device, _app = launch_simulator(config, device=device)
    sim.set_headless(headless)
    sim.setup()
    sim.setup_terrain()
    sim.load_assets()
    import torch

    n = args.num_envs
    # All envs co-located at the origin so every env's robot and panel align.
    env_origins = torch.zeros(n, 3, device=device)
    init = config.robot.init_state
    base_init = torch.tensor(init.root_state_list(), device=device, dtype=torch.float32)
    sim.create_envs(n, env_origins, base_init)
    sim.prepare_sim()

    # Pin the robot to a known upright pose at each env origin so the (pelvis-mounted) camera aligns
    # with the panel placed ahead (backends that jitter the spawn xy need it; others are at origin).
    # Use the origins the simulator ACTUALLY placed the envs at (IsaacSim clones onto its own grid and
    # ignores the requested env_origins; sim.env_origins is reconciled to the real placement).
    env_origins = sim.env_origins
    import torch as _torch

    _all_ids = _torch.arange(n, device=device)
    # Capture the spawn joint pose once so the pin can restore it: the robot is un-actuated, so
    # holding only the ROOT still lets the JOINTS sag over the settle steps, tilting the pelvis a
    # few degrees and shifting the pelvis-mounted camera a few px off-axis (a rare multi-env L/R
    # asymmetry flake). Holding the joints rigid too removes the settle at its source.
    _spawn_dof_pos = sim.dof_pos.clone()

    def _hold_dof() -> None:
        # Restore joints to the spawn pose with zero velocity. MuJoCo is unaffected by this flake.
        if args.simulator in ISAACLAB_NAMES:
            sim.dof_pos[_all_ids] = _spawn_dof_pos
            sim.dof_vel[_all_ids] = 0.0
            sim.forward_kinematics()

    def _pin_robot() -> None:
        # Set the target root pose AND zero all velocities, hold the joints rigid, then read back to
        # verify the write landed before we rely on it: any residual root velocity, joint sag, or a
        # dropped write lets the pelvis drift and drags its mounted camera off the panel (the
        # multi-env flake where a random env's panel leaves frame / lands off-center). Retry until it
        # sticks.
        target_pos = env_origins + _torch.tensor(list(init.position), device=device)
        target_rot = _torch.tensor(list(init.orientation_xyzw), device=device)
        for _ in range(3):
            robot_states = sim.get_actor_states(["robot"], _all_ids).clone()
            robot_states[:, :3] = target_pos
            robot_states[:, 3:7] = target_rot
            robot_states[:, 7:] = 0.0
            sim.set_actor_states(["robot"], _all_ids, robot_states)
            _hold_dof()
            back = sim.get_actor_states(["robot"], _all_ids)
            if _torch.allclose(back[:, :3], target_pos, atol=1e-3) and back[:, 7:].abs().max() < 1e-3:
                break

    _pin_robot()
    step(sim, 2)

    names = sim.sensor_manager.camera_names
    if not names:
        print(f"[{args.simulator}] FAIL: no sensors created")
        return 1

    step(sim, max(2, steps_for_seconds(sim, 0.05)))
    # Re-pin before capture, then step a few frames: the robot is un-actuated, so the settle steps
    # above let the pelvis drift and drag its mounted camera off the panel. Re-pinning restores the
    # exact pose, but on IsaacSim a root/joint write does NOT reach the render until physics has
    # stepped a few times to propagate it (an immediate render_sensors() after the write still shows
    # the pre-pin drifted pose — measured ~4px off, tripping the margin-symmetry check). Stepping ~4
    # frames with the joints held rigid (see _pin_robot) lands the corrected, centered pose in the
    # render on every backend without letting the robot drift again.
    _pin_robot()
    step(sim, 4)
    sim.render_sensors()

    cam_name, sensor = next(iter(config.sensor.items()))
    cam = cast("CameraSensorConfig", sensor)
    # Camera-to-panel-face distance: panel center at x=_PANEL_DISTANCE, minus the camera mount x
    # offset, minus the panel half-thickness (0.01 m).
    cam_to_panel = _camera_presets._PANEL_DISTANCE - cam.mount.position[0] - 0.01
    panel_half = _camera_presets._PANEL_HALF_SIZE

    fails: list[str] = []
    img_all = sim.get_camera_data(cam_name, "rgb")  # [N,H,W,3]
    if tuple(img_all.shape) != (n, cam.height, cam.width, 3) or img_all.dtype != torch.uint8:
        print(f"[{args.simulator}] FAIL: shape/dtype {tuple(img_all.shape)} {img_all.dtype}")
        return 1
    for e in range(n):
        env_fails = _check_geometry(
            img_all[e], cam, simulator_type, cam_to_panel, panel_half, f"{args.simulator}/env{e}"
        )
        for f in env_fails:
            print(f"[{args.simulator}] FAIL: {f}")
        fails += env_fails
        if not env_fails:
            print(f"[{args.simulator}] env{e}: geometry OK (at the principal point, projection-consistent silhouette)")

    if args.intrinsics:
        # The mean of the twin centroids is the rendered principal point, wherever the panel sits.
        _, _, cx, cy = cam.pinhole_intrinsics()
        # MuJoCo renders the twins exactly; Isaac RTX centroids vary by up to ~0.3 px between runs.
        tol = 0.4 if args.simulator in ISAACLAB_NAMES else 0.1
        rolled_all = sim.get_camera_data(_ROLLED_CAM, "rgb")
        for e in range(n):
            _, rc_a, cc_a, _, _ = _measure(_red_mask(img_all[e]))
            _, rc_b, cc_b, _, _ = _measure(_red_mask(rolled_all[e]))
            u, v = (cc_a + cc_b) / 2, (rc_a + rc_b) / 2
            if abs(u - cx) > tol or abs(v - cy) > tol:
                fail = (
                    f"{args.simulator}/env{e}: principal point rendered at ({u:.2f}, {v:.2f}), "
                    f"configured ({cx}, {cy}), tol {tol} px"
                )
                print(f"[{args.simulator}] FAIL: {fail}")
                fails.append(fail)

    # Persist the verdict before teardown (it can mask the exit code): "OK" on success per the
    # run_harness convention, else the failure detail.
    if args.result_file:
        with open(args.result_file, "w") as fh:
            fh.write("OK" if not fails else "FAIL\n" + "\n".join(fails))
    if fails:
        return 1
    print(f"[{args.simulator}] PASS: camera geometry correct across {n} env(s)")
    return 0


if __name__ == "__main__":
    run_and_hard_exit(main)
