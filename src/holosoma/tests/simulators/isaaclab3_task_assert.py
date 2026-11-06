"""Drive the fixed-base task, render a falling prop, and reset one environment in the same Lab 3 session."""

from __future__ import annotations

import argparse
import dataclasses
import math
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Literal

if sys.path and sys.path[0].endswith("tests/simulators"):
    sys.path.pop(0)

from holosoma.config_types.randomization import RandomizationManagerCfg
from holosoma.config_types.sensor import SensorMountConfig
from holosoma.config_types.simulator import IsaacLab3Config
from tests.simulators import _camera_presets
from tests.simulators._fixed_base_env import fixed_base_arm_experiment
from tests.simulators._native_runtime_assertions import assert_native_runtime, assert_render_preserves_physics
from tests.simulators.camera_geometry_assert import _measure, _red_mask

if TYPE_CHECKING:
    from holosoma.config_types.experiment import ExperimentConfig

_NUM_ENVS = 3
_CAMERA_POSITION = (0.1, 0.0, _camera_presets._BASE_Z)
_SLIDER = "slide_joint"
_DOF_ORDER = ["elbow_joint", _SLIDER, "shoulder_joint"]
_SUBSTEPS = 4
_FRAME_COUNT = 11
_PANEL_WIDTH = 2 * _camera_presets._PANEL_HALF_SIZE
_PANEL_HALF_THICKNESS = 0.01
_DEPTH_TOLERANCE_M = 0.02
_CENTROID_TOLERANCE_PX = 2.5


def _experiment(
    physics: Literal["physx", "ovphysx", "newton"],
    renderer: Literal["isaac_rtx", "ovrtx", "newton_warp"],
    log_root: Path,
) -> ExperimentConfig:
    base = fixed_base_arm_experiment("isaaclab3", _NUM_ENVS, log_root)
    init = base.robot.init_state
    robot = dataclasses.replace(
        base.robot,
        dof_names=list(_DOF_ORDER),
        init_state=dataclasses.replace(
            init,
            position=[0.0, 0.0, 0.02],
            default_joint_positions={**init.default_joint_positions, _SLIDER: 0.025},
        ),
    )
    panel = dataclasses.replace(_camera_presets.panel_target.objects["panel"], fixed=False)
    scene = dataclasses.replace(_camera_presets.panel_target, objects={"panel": panel})
    camera = dataclasses.replace(
        _camera_presets.front_cam_depth["front_cam"],
        mount=SensorMountConfig(
            target_kind="world",
            position=list(_CAMERA_POSITION),
            orientation=_camera_presets._LOOK_FORWARD_WXYZ,
        ),
        update_decimation=2,
    )
    simulator = base.simulator.config
    sim = dataclasses.replace(
        simulator.sim,
        fps=200,
        control_decimation=_SUBSTEPS,
        all_envs_reset_together=False,
        num_rerenders_on_reset=1,
        isaaclab3=IsaacLab3Config(physics_backend=physics, renderer=renderer),
    )
    return dataclasses.replace(
        base,
        device="cuda:0",
        simulator=dataclasses.replace(base.simulator, config=dataclasses.replace(simulator, sim=sim)),
        robot=robot,
        scene=scene,
        sensor={"world": camera},
        randomization=RandomizationManagerCfg(),
    )


def _check_projection(sim, rows, rgb, depth) -> None:
    import torch

    camera = sim.sensor_config["world"]
    height, width = rgb.shape[1:3]
    focal = height / (2 * math.tan(math.radians(camera.vertical_fov) / 2))
    world_position = sim.get_actor_states(["panel"], rows)[:, :3]
    local_position = world_position - sim.env_origins[rows]
    for index, (x, y, z) in zip(rows.tolist(), local_position.tolist(), strict=True):
        expected_depth = x - _CAMERA_POSITION[0] - _PANEL_HALF_THICKNESS
        # The camera looks along +X with image right along +Z and down along -Y.
        expected_row = (height - 1) / 2 - focal * (y - _CAMERA_POSITION[1]) / expected_depth
        expected_col = (width - 1) / 2 + focal * (z - _CAMERA_POSITION[2]) / expected_depth
        surface = torch.abs(depth[index, ..., 0] - expected_depth) < _DEPTH_TOLERANCE_M
        amount, row, col, _, _ = _measure(_red_mask(rgb[index]) & surface)
        label = f"env {index}, panel ({x:.3f}, {y:.3f}, {z:.3f})"
        expected_area = (focal * _PANEL_WIDTH / expected_depth) ** 2
        assert amount > 0.6 * expected_area, f"{label}: only {amount} red pixels at depth {expected_depth:.3f} m"
        assert abs(row - expected_row) < _CENTROID_TOLERANCE_PX, (label, row, expected_row)
        assert abs(col - expected_col) < _CENTROID_TOLERANCE_PX, (label, col, expected_col)


def _check_task(task) -> None:
    import torch

    sim = task.simulator
    env_ids = torch.arange(_NUM_ENVS, device=task.device)
    assert torch.unique(sim.env_origins, dim=0).shape[0] == _NUM_ENVS
    native_order = list(sim._robot.joint_names)
    assert set(native_order) == set(_DOF_ORDER)
    assert native_order != _DOF_ORDER, "Configure a nonidentity mapping for the native joint order."
    task.reset_envs_idx()
    initial_panel = sim.get_actor_states(["panel"], env_ids).clone()

    panel = initial_panel.clone()
    panel[:, 1] += torch.tensor([-0.12, 0.0, 0.12], device=task.device)
    sim.set_actor_states(["panel"], env_ids, panel)
    sim.forward_kinematics()
    slider = _DOF_ORDER.index(_SLIDER)
    initial_slider = sim.dof_pos[:, slider].clone()
    actions = torch.zeros((_NUM_ENVS, len(_DOF_ORDER)), device=task.device)
    actions[:2, slider] = torch.tensor([0.08, -0.08], device=task.device)
    initial_step = sim.sim.get_physics_step_count()
    for frame in range(_FRAME_COUNT):
        task.step({"actions": actions})
        if frame in (0, _FRAME_COUNT - 1):
            _check_projection(sim, env_ids, sim.get_camera_data("world"), sim.get_camera_data("world", "depth"))
    assert sim.sim.get_physics_step_count() - initial_step == _FRAME_COUNT * _SUBSTEPS
    falling_panel = sim.get_actor_states(["panel"], env_ids)
    assert ((panel[:, 2] - falling_panel[:, 2]) > 0.15).all(), falling_panel
    assert (falling_panel[:, 9] < -1.0).all(), falling_panel[:, 7:]
    displacement = sim.dof_pos[:, slider] - initial_slider
    assert displacement[0] > displacement[2] + 0.003, displacement
    assert displacement[1] < displacement[2] - 0.003, displacement

    records = [sim.get_camera_data("world", kind, device=task.device) for kind in ("rgb", "depth")]
    saved = [record.clone() for record in records]
    other_rows = env_ids[[0, 2]]
    moved = sim.get_actor_states(["panel"], other_rows).clone()
    moved[:, 1] += 0.2
    sim.set_actor_states(["panel"], other_rows, moved)
    sim.forward_kinematics()
    task.step({"actions": actions})
    for kind, original in zip(("rgb", "depth"), saved, strict=True):
        assert torch.equal(sim.get_camera_data("world", kind), original), f"{kind} published on a held frame."

    other_state = sim.get_actor_states(["panel"], other_rows).clone()
    selected = env_ids[1:2]
    step_before_reset = sim.sim.get_physics_step_count()
    task.reset_envs_idx(selected)
    assert sim.sim.get_physics_step_count() == step_before_reset
    torch.testing.assert_close(sim.get_actor_states(["panel"], selected), initial_panel[1:2], atol=1e-5, rtol=0)
    torch.testing.assert_close(sim.get_actor_states(["panel"], other_rows), other_state, atol=1e-6, rtol=0)
    rgb, depth = (sim.get_camera_data("world", kind) for kind in ("rgb", "depth"))
    _check_projection(sim, selected, rgb, depth)
    assert not torch.equal(rgb[1], saved[0][1]), "Reset did not publish a fresh camera view."
    for current, record, original in zip((rgb, depth), records, saved, strict=True):
        assert torch.equal(current[other_rows], original[other_rows]), "Reset published another environment's image."
        assert torch.equal(record, original), "A published device snapshot changed after reset."

    task.step({"actions": actions})
    assert sim.sim.get_physics_step_count() == step_before_reset + _SUBSTEPS
    _check_projection(sim, env_ids, sim.get_camera_data("world"), sim.get_camera_data("world", "depth"))
    objects = sim.get_actor_states(["panel"], env_ids).clone()
    assert_render_preserves_physics(sim, lambda: sim.render_sensors(num_renders=1))
    assert torch.equal(sim.get_actor_states(["panel"], env_ids), objects), "Capture changed the panel's physics state."


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulator", choices=["isaaclab3"], required=True)
    parser.add_argument("--physics", choices=["physx", "ovphysx", "newton"], required=True)
    parser.add_argument("--renderer", choices=["isaac_rtx", "ovrtx", "newton_warp"], required=True)
    parser.add_argument("--result-file", type=Path, required=True)
    args = parser.parse_args()

    config = _experiment(args.physics, args.renderer, args.result_file.parent)
    uses_kit = args.physics == "physx" or args.renderer == "isaac_rtx"
    with config.create_task() as task:
        from isaaclab.utils.string import string_to_callable

        from holosoma.simulator.isaacsim.isaacsim import IsaacSim

        sim = task.simulator
        assert isinstance(sim, IsaacSim)
        manager = string_to_callable(sim.sim.cfg.physics.class_type)
        engine_packages = {"physx": "isaaclab_isaacsim.", "ovphysx": "isaaclab_ov.", "newton": "isaaclab_newton."}
        assert manager.__module__.startswith(engine_packages[args.physics]), manager
        assert sim.tiled_cameras["world"].cfg.renderer_cfg.renderer_type == args.renderer
        assert_native_runtime(physics=args.physics, uses_kit=uses_kit)
        _check_task(task)
        task.close()
        if uses_kit:
            # Kit may terminate the process while the application is closing.
            args.result_file.write_text("OK\n")

    if not uses_kit:
        from isaaclab.sim import SimulationContext

        assert SimulationContext.instance() is None
        args.result_file.write_text("OK\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
