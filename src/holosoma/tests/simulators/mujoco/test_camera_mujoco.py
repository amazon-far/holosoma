"""Live MuJoCo camera tests (classic CPU and Warp GPU).

Each test runs a camera assert harness under one MuJoCo backend. All selected cells of a backend run
in one shared subprocess (one sim per cell, built and torn down in turn). The geometry harness mounts
a <camera> on the robot base looking at a known red panel and checks the [N,H,W,3] uint8 frame's
panel silhouette is centered, square, and FOV-consistent.

  - classic: ClassicBackend (CPU, single env). Needs a GL context for mujoco.Renderer (DISPLAY
    for GLX). mujoco_classic marker.
  - mjwarp: WarpBackend (GPU), batched renderer, multi-env. mujoco_warp marker and CUDA gate.
"""

from __future__ import annotations

import sys

import pytest

pytest.importorskip("mujoco")
from holosoma.utils.safe_torch_import import torch
from tests.simulators._run_harness import run_batched

_BATCH_TIMEOUT = 900

_CLASSIC_MARKS = [pytest.mark.mujoco_classic]
_WARP_MARKS = [
    pytest.mark.mujoco_warp,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="MuJoCo-Warp requires a CUDA device"),
]


def _classic(case_id, harness, *args):
    return pytest.param("mujoco", harness, list(args), id=f"{case_id}-classic", marks=_CLASSIC_MARKS)


def _warp(case_id, harness, *args):
    return pytest.param("mjwarp", harness, list(args), id=f"{case_id}-warp", marks=_WARP_MARKS)


_CASES = [
    _classic("geometry", "camera_geometry_assert"),
    # Co-located envs: every world renders the same geometry in the batched [N,H,W,3] output.
    _warp("geometry-1env", "camera_geometry_assert", "--num-envs", "1"),
    _warp("geometry-3env", "camera_geometry_assert", "--num-envs", "3"),
    _classic("intrinsics", "camera_geometry_assert", "--intrinsics"),
    _warp("intrinsics", "camera_geometry_assert", "--intrinsics", "--num-envs", "2"),
    # Depth in meters, image-plane, +inf no-hit. Panel at a known distance reads ~that.
    _classic("depth", "depth_assert"),
    # Batched get_depth(depth_scale=far) -> meters with +inf no-hit.
    _warp("depth", "depth_assert"),
    # Camera tracks its mount body: move the robot toward the panel, the panel depth drops by the moved distance.
    _classic("follow", "camera_follow_assert"),
    # Two cameras with different views each return their own frame (no buffer mixup).
    _classic("multi", "camera_multi_assert"),
    _warp("multi", "camera_multi_assert"),
    # target_kind="actor": a camera on a scene object resolves, renders, and follows it.
    _classic("actor-mount", "camera_actor_mount_assert"),
    _warp("actor-mount", "camera_actor_mount_assert"),
    # target_kind="world": a free-floating camera fixed in the env frame does NOT follow the robot.
    _classic("world-mount-origin0", "world_camera_assert", "--origin-offset", "0"),
    _classic("world-mount-origin7", "world_camera_assert", "--origin-offset", "7"),
    _warp("world-mount-1env", "world_camera_assert", "--num-envs", "1"),
    _warp("world-mount-3env", "world_camera_assert", "--num-envs", "3"),
    # Off-axis panel on a non-square camera lands in the expected image quadrant (catches mirror/flip/transpose).
    _classic("orientation", "camera_orientation_assert"),
    _warp("orientation", "camera_orientation_assert"),
    # Drives render_sensors -> camera obs term -> transform -> obs dict each step; asserts CHW
    # float01 format and that a decimation=3 camera holds while a decimation=1 camera updates.
    _classic("obs-pipeline", "camera_obs_assert"),
    _warp("obs-pipeline", "camera_obs_assert"),
    # num_envs=4 at distinct origins: yaw only env 0 and assert the other envs' frames are unchanged.
    _warp("follow-4env", "camera_follow_assert", "--num-envs", "4"),
    # Depth camera and LiDAR re-render the reset env, and only with num_rerenders_on_reset > 0.
    _classic("sensor-rerender-on-reset", "sensor_rerender_assert"),
    _warp("sensor-rerender-on-reset", "sensor_rerender_assert"),
]


def _cell(item):
    if getattr(item, "module", None) is not sys.modules[__name__] or item.originalname != "test_camera":
        return None
    params = item.callspec.params
    simulator = params["simulator"]
    return f"camera/{simulator}", item.name, params["harness"], ["--simulator", simulator, *params["args"]]


@pytest.mark.parametrize(("simulator", "harness", "args"), _CASES)
def test_camera(request, simulator, harness, args):
    run_batched(request, _cell, label=f"{simulator}/{request.node.callspec.id}", timeout=_BATCH_TIMEOUT)
