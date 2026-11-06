"""Cross-backend actor-mount camera assertion harness.

Exercises the ``target_kind="actor"`` mount resolver (a camera mounted on a spawned scene
object rather than a robot link). A camera outside its parent panel observes a separate,
stationary reference panel. Moving the parent must change the reference's measured depth by
the same distance in every environment. Exits 0 PASS or 1 FAIL.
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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--simulator", required=True, type=canonical_simulator_name, choices=["mujoco", "mjwarp", *ISAACLAB_NAMES]
    )
    parser.add_argument("--robot", default="g1-29dof")
    parser.add_argument("--terrain", default="terrain_locomotion_plane")
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--headless", choices=["true", "false"], default="true")
    parser.add_argument("--result-file", default=None, help="write OK/FAIL here before teardown")
    add_isaaclab3_arguments(parser)
    args = parser.parse_args()

    from tests.simulators import _camera_presets

    headless = args.headless == "true"
    sim_arg = "mujoco" if args.simulator == "mjwarp" else args.simulator
    config = build_run_sim_config(sim_arg, "panel-target", args.robot, args.terrain, sensors=_camera_presets.actor_cam)
    camera = cast("CameraSensorConfig", config.sensor["panel_cam"])
    reference = dataclasses.replace(config.scene.objects["panel"], position=[2.0, 0.0, _camera_presets._BASE_Z])
    config = dataclasses.replace(
        config,
        sensor={
            "panel_cam": dataclasses.replace(
                camera,
                mount=dataclasses.replace(
                    camera.mount, position=[0.1, 0.0, 0.0], orientation=_camera_presets._LOOK_FORWARD_WXYZ
                ),
                data_types=["rgb", "depth"],
            )
        },
        scene=dataclasses.replace(config.scene, objects={**config.scene.objects, "reference_panel": reference}),
        robot=dataclasses.replace(
            config.robot,
            init_state=dataclasses.replace(config.robot.init_state, position=[-5.0, 0.0, _camera_presets._BASE_Z]),
        ),
    )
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
    env_origins = torch.zeros(n, 3, device=device)
    init = config.robot.init_state
    base_init = torch.tensor(init.root_state_list(), device=device, dtype=torch.float32)
    sim.create_envs(n, env_origins, base_init)
    sim.prepare_sim()

    names = sim.sensor_manager.camera_names
    if names != ["panel_cam"]:
        print(f"[{args.simulator}] FAIL: actor-mount camera not created (got {names})")
        return 1

    step(sim, max(2, steps_for_seconds(sim, 0.05)))
    sim.render_sensors()

    fails: list[str] = []
    img = sim.get_camera_data("panel_cam", "rgb")  # [N,H,W,3] uint8
    cam = cast("CameraSensorConfig", next(iter(config.sensor.values())))
    if tuple(img.shape) != (n, cam.height, cam.width, 3) or img.dtype != torch.uint8:
        fails.append(f"{args.simulator}: actor-mount frame shape/dtype {tuple(img.shape)} {img.dtype}")
    for e in range(n):
        lum = img[e].float().mean(dim=-1)
        if float(lum.max()) - float(lum.min()) < 1.0:
            fails.append(f"{args.simulator}/env{e}: actor-mount frame ~uniform; renderer saw nothing")

    from tests.simulators.camera_follow_assert import _panel_median_depth

    def reference_depths():
        rgb = sim.get_camera_data("panel_cam", "rgb")
        depth = sim.get_camera_data("panel_cam", "depth")
        return [_panel_median_depth(rgb[e], depth[e]) for e in range(n)]

    # The stationary reference panel constrains the camera's movement with its parent.
    before = reference_depths()
    for e, distance in enumerate(before):
        if distance is None or abs(distance - 0.89) > 0.04:
            fails.append(f"{args.simulator}/env{e}: reference depth {distance}, expected 0.89 m")
    panel_states = sim.get_actor_states(["panel"], torch.arange(n, device=device)).clone()
    move = 0.15
    selected = torch.arange(0, n, 2, device=device)
    panel_states[selected, 0] += move
    old_rgb = sim.get_camera_data("panel_cam", "rgb", device=device)
    old_depth = sim.get_camera_data("panel_cam", "depth", device=device)
    owned_rgb, owned_depth = old_rgb.clone(), old_depth.clone()
    sim.set_actor_states(["panel"], selected, panel_states[selected])
    step(sim, max(2, steps_for_seconds(sim, 0.05)))
    sim.render_sensors()
    after = reference_depths()
    for e, (old, new) in enumerate(zip(before, after, strict=True)):
        expected = move if e % 2 == 0 else 0.0
        if old is None or new is None or abs((old - new) - expected) > 0.04:
            fails.append(f"{args.simulator}/env{e}: reference depth {old} -> {new}, expected a {expected} m decrease")
    if not torch.equal(old_rgb, owned_rgb) or not torch.equal(old_depth, owned_depth):
        fails.append("retained actor-mount output mutated after the next capture")

    if args.result_file:
        with open(args.result_file, "w") as fh:
            fh.write("OK" if not fails else "FAIL\n" + "\n".join(fails))
    if fails:
        for f in fails:
            print(f"[{args.simulator}] FAIL: {f}")
        return 1
    print(f"[{args.simulator}] PASS: actor-mounted camera resolves, renders, and follows across {n} env(s)")
    return 0


if __name__ == "__main__":
    run_and_hard_exit(main)
