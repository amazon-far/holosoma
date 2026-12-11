from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("mujoco")

from holosoma.utils.safe_torch_import import torch
from tests.simulators._run_harness import run_harness

_HARNESS = Path(__file__).resolve().parents[1] / "robot_name_mapping_assert.py"


@pytest.mark.mujoco_classic
def test_canonical_names_and_order_reach_physics_classic():
    run_harness(_HARNESS, "--simulator", "mujoco", label="mujoco/canonical robot names", timeout=900)


@pytest.mark.mujoco_warp
@pytest.mark.skipif(not torch.cuda.is_available(), reason="MuJoCo-Warp requires a CUDA device")
def test_canonical_names_and_order_reach_physics_warp():
    pytest.importorskip("mujoco_warp")
    run_harness(_HARNESS, "--simulator", "mjwarp", label="mjwarp/canonical robot names", timeout=900)
