"""Live MuJoCo Classic and Warp runs of the fixed-base robot harness.

Routes both MuJoCo backends through fixed_base_robot_assert.py: the ``test-arm-fixed`` robot
(``asset.fix_base_link=True``) spawns with a constant ``[num_envs, 13]`` root state, its base stays
put under zero torque while the joints fall, and root-state / actor-state writes teleport the base
by pose and ignore velocity -- the static-scene-object contract applied to a robot. At
``num_envs=4`` on Warp every env's welded base sits at its own origin. One sim per subprocess; the
verdict is the ``--result-file`` sentinel.
"""

from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("mujoco")

from tests.simulators._run_harness import run_harness  # noqa: E402

_HARNESS = Path(__file__).resolve().parents[1] / "fixed_base_robot_assert.py"


@pytest.mark.mujoco_classic
def test_fixed_base_robot_classic(tmp_path: Path) -> None:
    result_file = tmp_path / "fixed_base_mujoco.txt"
    run_harness(
        _HARNESS,
        "--simulator",
        "mujoco",
        "--num-envs",
        "1",
        "--result-file",
        str(result_file),
        label="mujoco/fixed-base",
        timeout=300,
        result_file=result_file,
    )


@pytest.mark.mujoco_warp
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Warp fixed-base run requires a CUDA device")
@pytest.mark.parametrize("num_envs", [1, 4])
def test_fixed_base_robot_warp(tmp_path: Path, num_envs: int) -> None:
    result_file = tmp_path / f"fixed_base_mjwarp_{num_envs}.txt"
    run_harness(
        _HARNESS,
        "--simulator",
        "mjwarp",
        "--num-envs",
        str(num_envs),
        "--result-file",
        str(result_file),
        label=f"mjwarp/fixed-base (num_envs={num_envs})",
        timeout=600,
        result_file=result_file,
    )
