"""Verify that each environment's generated ground drives both ray query paths."""

from pathlib import Path

import pytest

from tests.simulators._run_harness import run_harness


@pytest.mark.parametrize(
    "simulator",
    [
        pytest.param("mujoco", marks=pytest.mark.mujoco_classic),
        pytest.param("mjwarp", marks=pytest.mark.mujoco_warp),
        pytest.param("isaacsim", marks=pytest.mark.isaacsim),
    ],
)
def test_scene_heightfields(simulator: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    if simulator == "isaacsim":
        pytest.importorskip("isaaclab")
    else:
        pytest.importorskip("mujoco")
    if simulator == "mjwarp":
        pytest.importorskip("mujoco_warp")
    if simulator != "mujoco" and not torch.cuda.is_available():
        pytest.skip("This simulator needs a CUDA device")
    monkeypatch.setenv("HEADLESS", "1")
    result = tmp_path / "result"
    run_harness(
        Path(__file__).with_name("scene_spawn_assert.py"),
        "--check-heightfields",
        "--simulator",
        simulator,
        "--result-file",
        str(result),
        result_file=result,
        label=f"{simulator}/independent scene heightfields",
        timeout=240,
    )
