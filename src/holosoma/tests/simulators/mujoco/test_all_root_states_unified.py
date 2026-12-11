"""Live MuJoCo unified all_root_states (robot+object) via the shared harness.

Routes both MuJoCo backends through all_root_states_unified_assert.py: index/read/write/clone/sentinel
checks for names including BOTH "robot" and the free object, in every env. ClassicBackend (CPU) runs
one env; the Warp backend runs four and is CUDA-gated. Each case builds its own sim in the shared
harness worker.
"""

from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("mujoco")

from tests.simulators._run_harness import run_harness  # noqa: E402

_HARNESS = Path(__file__).resolve().parents[1] / "all_root_states_unified_assert.py"


@pytest.mark.mujoco_classic
def test_all_root_states_unified_classic():
    run_harness(
        _HARNESS,
        "--simulator",
        "mujoco",
        "--num-envs",
        "1",
        label="mujoco/all-root-states-unified (classic, num_envs=1)",
        timeout=600,
        reuse_process=True,
    )


@pytest.mark.mujoco_warp
@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Warp multi-env unified all_root_states requires a CUDA device"
)
def test_all_root_states_unified_warp():
    run_harness(
        _HARNESS,
        "--simulator",
        "mjwarp",
        "--num-envs",
        "4",
        label="mjwarp/all-root-states-unified (num_envs=4)",
        timeout=600,
        reuse_process=True,
    )
