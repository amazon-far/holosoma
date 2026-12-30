"""Live MuJoCo Warp (GPU, multi-env) run of articulated_object_assert.py: articulated objects' passive joints
are simulated, served as state and reset. Each case builds its own sim in the shared harness worker.
"""

from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("mujoco")

# MuJoCo WarpBackend (CUDA) only.
pytestmark = pytest.mark.mujoco_warp

if not torch.cuda.is_available():
    pytest.skip("Warp multi-env articulated-object check requires a CUDA device", allow_module_level=True)

from tests.simulators._run_harness import run_harness  # noqa: E402

_HARNESS = Path(__file__).resolve().parents[1] / "articulated_object_assert.py"


def test_articulated_object():
    run_harness(_HARNESS, "--simulator", "mjwarp", label="mjwarp/articulated-object", timeout=600, reuse_process=True)
