"""Native Lab 3 supports independently declared physics and camera rendering."""

from pathlib import Path

import pytest

pytestmark = pytest.mark.isaacsim

_RENDERED_PAIRS = [
    ("physx", "isaac_rtx"),
    ("ovphysx", "ovrtx"),
    ("ovphysx", "newton_warp"),
    ("newton", "isaac_rtx"),
    ("newton", "ovrtx"),
    ("newton", "newton_warp"),
]


@pytest.fixture(autouse=True)
def _require_isaaclab3(isaaclab_backend):
    if isaaclab_backend != "isaaclab3":
        pytest.skip("This suite requires the Isaac Lab 3 profile.")


@pytest.mark.parametrize(
    ("physics", "renderer", "decimations"),
    [
        ("newton", renderer, rates)
        for renderer in ("ovrtx", "newton_warp")
        for rates in ("1,5", "2,3", "1,5,2", "3,3", "3")
    ]
    + [
        ("physx", "isaac_rtx", "1,5,2"),
        ("newton", "isaac_rtx", "1,5,2"),
        ("ovphysx", "ovrtx", "1,5,2"),
        ("ovphysx", "newton_warp", "1,5,2"),
    ],
)
def test_native_camera_observation_cadence(physics, renderer, decimations, run_isaacsim_harness, tmp_path):
    result_file = tmp_path / "camera-cadence.txt"
    result = run_isaacsim_harness(
        Path(__file__).resolve().parents[1] / "camera_cadence_assert.py",
        "--physics",
        physics,
        "--renderer",
        renderer,
        "--decimations",
        decimations,
        "--result-file",
        str(result_file),
        label=f"isaaclab3/{physics}/{renderer}/camera-cadence-{decimations}",
        timeout=900,
        result_file=result_file,
    )
    assert result.returncode == 0, result.stderr[-3000:]


@pytest.mark.parametrize(("physics", "renderer"), _RENDERED_PAIRS)
def test_camera_cadence_with_movie(physics, renderer, run_isaacsim_harness, tmp_path):
    result_file = tmp_path / "camera-cadence-movie.txt"
    result = run_isaacsim_harness(
        Path(__file__).resolve().parents[1] / "camera_cadence_assert.py",
        "--physics",
        physics,
        "--renderer",
        renderer,
        "--decimations",
        "1,5,2",
        "--record",
        str(tmp_path / "movies"),
        "--result-file",
        str(result_file),
        label=f"isaaclab3/{physics}/{renderer}/camera-cadence-movie",
        timeout=900,
        result_file=result_file,
    )
    assert result.returncode == 0, result.stderr[-3000:]


def test_newton_without_cuda_graph_uses_shared_solver_settings(run_isaacsim_harness, tmp_path):
    result_file = tmp_path / "newton-without-cuda-graph.txt"
    run_isaacsim_harness(
        Path(__file__).resolve().parents[1] / "isaaclab3_schema_assert.py",
        "--physics",
        "newton",
        "--renderer",
        "newton_warp",
        "--disable-cuda-graph",
        "--result-file",
        str(result_file),
        label="isaaclab3/newton/newton_warp/no-cuda-graph",
        timeout=900,
        result_file=result_file,
    )


@pytest.mark.parametrize(
    ("physics", "renderer", "collision_source"),
    [("newton", "newton_warp", "mujoco"), ("newton", "ovrtx", "newton"), ("ovphysx", "ovrtx", "mujoco")],
)
def test_native_schema_solver_and_renderer_overrides(
    physics, renderer, collision_source, run_isaacsim_harness, tmp_path
):
    result_file = tmp_path / "native-schema.txt"
    run_isaacsim_harness(
        Path(__file__).resolve().parents[1] / "isaaclab3_schema_assert.py",
        "--physics",
        physics,
        "--renderer",
        renderer,
        "--collision-source",
        collision_source,
        "--result-file",
        str(result_file),
        label=f"isaaclab3/{physics}/{renderer}/{collision_source}/schema",
        timeout=900,
        result_file=result_file,
    )


@pytest.mark.parametrize(("physics", "renderer"), _RENDERED_PAIRS)
def test_physics_and_camera_renderer_matrix(physics, renderer, run_isaacsim_harness, tmp_path):
    result_file = tmp_path / "native-options.txt"
    result = run_isaacsim_harness(
        Path(__file__).resolve().parents[1] / "isaaclab3_options_assert.py",
        "--physics",
        physics,
        "--renderer",
        renderer,
        "--result-file",
        str(result_file),
        label=f"isaaclab3/{physics}/{renderer}",
        timeout=900,
        result_file=result_file,
    )
    if renderer != "isaac_rtx":
        # These harnesses intentionally exercise ordinary native teardown.
        assert result.returncode == 0, result.stderr[-3000:]
    if physics == "newton":
        assert "narrowphase overflow" not in (result.stdout + result.stderr).lower(), result.stdout[-3000:]


@pytest.mark.parametrize(("physics", "renderer"), _RENDERED_PAIRS)
def test_native_logger_movie(physics, renderer, run_isaacsim_harness, tmp_path):
    result_file = tmp_path / "native-movie.txt"
    result = run_isaacsim_harness(
        Path(__file__).resolve().parents[1] / "scene_spawn_assert.py",
        "--physics-backend",
        physics,
        "--renderer",
        renderer,
        "--num-envs",
        "2",
        "--record",
        str(tmp_path / "movies"),
        "--probe-video-freshness",
        "--result-file",
        str(result_file),
        label=f"isaaclab3/{physics}/{renderer}-movie",
        timeout=900,
        result_file=result_file,
    )
    assert result.returncode == 0, result.stderr[-3000:]


@pytest.mark.parametrize("physics", ["ovphysx", "newton"])
@pytest.mark.parametrize("renderer", ["isaac_rtx", "newton_warp", "ovrtx"])
def test_physics_only_startup(physics, renderer, run_isaacsim_harness, tmp_path):
    result_file = tmp_path / "physics-only.txt"
    result = run_isaacsim_harness(
        Path(__file__).resolve().parents[1] / "isaaclab3_startup_assert.py",
        "--physics",
        physics,
        "--renderer",
        renderer,
        "--result-file",
        str(result_file),
        label=f"isaaclab3/{physics}/{renderer}/physics-only",
        timeout=900,
        result_file=result_file,
    )
    assert result.returncode == 0, result.stderr[-3000:]


@pytest.mark.parametrize("physics", ["ovphysx", "newton"])
def test_ovrtx_fisheye_projection(physics, run_isaacsim_harness, tmp_path):
    result_file = tmp_path / "ovrtx-fisheye.txt"
    run_isaacsim_harness(
        Path(__file__).resolve().parents[1] / "camera_projection_assert.py",
        "--physics-backend",
        physics,
        "--renderer",
        "ovrtx",
        "--num-envs",
        "2",
        "--result-file",
        str(result_file),
        label=f"isaaclab3/{physics}/ovrtx-fisheye",
        timeout=900,
        result_file=result_file,
    )
