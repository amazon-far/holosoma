"""Live Isaac Sim mutable-pattern MultiMeshRayCaster LiDAR test."""

from __future__ import annotations

from pathlib import Path

import pytest

pytestmark = pytest.mark.isaacsim

pytest.importorskip("isaaclab")
torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("IsaacSim requires a CUDA device", allow_module_level=True)

_HARNESS = Path(__file__).resolve().parents[1] / "lidar_assert.py"


def test_lidar(tmp_path, run_isaacsim_harness, isaaclab_backend):
    result_file = tmp_path / "lidar_isaacsim.txt"
    run_isaacsim_harness(
        _HARNESS,
        *(["--physics-backend", "ovphysx"] if isaaclab_backend == "isaaclab3" else []),
        "--num-envs",
        "3",
        "--result-file",
        str(result_file),
        label="isaacsim/lidar",
        timeout=700,
        result_file=result_file,
    )


def test_lidar_newton(tmp_path, run_isaacsim_harness, isaaclab_backend):
    if isaaclab_backend != "isaaclab3":
        pytest.skip("Newton LiDAR requires the explicit Isaac Lab 3 profile")
    result_file = tmp_path / "lidar_newton.txt"
    result = run_isaacsim_harness(
        _HARNESS,
        "--physics-backend",
        "newton",
        "--num-envs",
        "3",
        "--result-file",
        str(result_file),
        label="isaaclab3/newton-lidar",
        timeout=900,
        result_file=result_file,
    )
    assert "narrowphase overflow" not in (result.stdout + result.stderr).lower(), result.stdout[-3000:]


@pytest.mark.parametrize("physics", ["ovphysx", "newton"])
def test_lidar_ovrtx_runtime(physics, tmp_path, run_isaacsim_harness, isaaclab_backend):
    if isaaclab_backend != "isaaclab3":
        pytest.skip("OVRTX LiDAR requires the explicit Isaac Lab 3 profile")
    result_file = tmp_path / "lidar-ovrtx.txt"
    run_isaacsim_harness(
        _HARNESS,
        "--physics-backend",
        physics,
        "--renderer",
        "ovrtx",
        "--num-envs",
        "3",
        "--result-file",
        str(result_file),
        label=f"isaaclab3/{physics}/ovrtx-lidar",
        timeout=900,
        result_file=result_file,
    )


def test_lidar_kit_runtime(tmp_path, run_isaacsim_harness, isaaclab_backend):
    if isaaclab_backend != "isaaclab3":
        pytest.skip("Explicit Kit LiDAR coverage requires the Isaac Lab 3 profile")
    result_file = tmp_path / "lidar-kit.txt"
    run_isaacsim_harness(
        _HARNESS,
        "--with-camera",
        "--num-envs",
        "3",
        "--result-file",
        str(result_file),
        label="isaaclab3/physx/kit-lidar",
        timeout=900,
        result_file=result_file,
    )


@pytest.mark.parametrize(("physics", "with_camera"), [("ovphysx", False), ("physx", True), ("newton", False)])
def test_lidar_disabled_child_sdk_limit(physics, with_camera, tmp_path, run_isaacsim_harness, isaaclab_backend):
    """Keep the unsupported nested-body asset separate from working LiDAR coverage."""
    if isaaclab_backend != "isaaclab3":
        pytest.skip("Nested disabled-body coverage requires the Isaac Lab 3 profile")
    result_file = tmp_path / "lidar-disabled-child.txt"
    try:
        run_isaacsim_harness(
            _HARNESS,
            "--disabled-child-target",
            "--physics-backend",
            physics,
            *(["--with-camera"] if with_camera else []),
            "--num-envs",
            "3",
            "--result-file",
            str(result_file),
            label=f"isaaclab3/{physics}/disabled-child-lidar",
            timeout=900,
            result_file=result_file,
        )
    except AssertionError as error:
        output = str(error)
        if physics == "newton":
            expected = (
                "SolverMuJoCo cannot convert bodies that are outside articulations "
                "and have no standalone joint to world. "
                "Bodies: ['/World/envs/env_0/scan_target/disabled_ray_target']. Related joints: []."
            )
            if expected in output and "solver_mujoco.py" in output:
                pytest.xfail("Pinned Newton importer creates a disconnected body for the disabled rigid child")
        else:
            expected = "Expected 1 prims at '/World/envs/env_[^/]+/scan_target', found 2."
            if expected in output and "resolve_matching_prims_from_source" in output:
                pytest.xfail("Pinned PhysX rigid-object view counts the disabled child as another rigid body")
        raise
