"""Live MuJoCo Classic and Warp runs of dof_order_assert.py: DOF state and torques follow
``robot_config.dof_names`` when it differs from the MJCF joint order. Each case builds its own sim
in the shared harness worker.
"""

from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("mujoco")

from tests.simulators._run_harness import run_harness  # noqa: E402

_HARNESS = Path(__file__).resolve().parents[1] / "dof_order_assert.py"


@pytest.mark.mujoco_classic
def test_dof_order_classic():
    run_harness(_HARNESS, "--simulator", "mujoco", label="mujoco/dof-order", timeout=600, reuse_process=True)


@pytest.mark.mujoco_warp
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Warp multi-env DOF-order check requires a CUDA device")
def test_dof_order_warp():
    run_harness(_HARNESS, "--simulator", "mjwarp", label="mjwarp/dof-order", timeout=600, reuse_process=True)
