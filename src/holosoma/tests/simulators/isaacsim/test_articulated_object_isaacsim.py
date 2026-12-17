"""Live IsaacSim (GPU) run of articulated_object_assert.py: articulated objects' passive joints are simulated,
served as state and reset. One sim per subprocess.

Marked ``isaacsim`` so the IsaacSim CI job collects it; ``importorskip("isaaclab")``/CUDA-gated.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytestmark = pytest.mark.isaacsim

pytest.importorskip("isaaclab")
torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("IsaacSim requires a CUDA device", allow_module_level=True)

from tests.simulators._run_harness import run_harness  # noqa: E402

_HARNESS = Path(__file__).resolve().parents[1] / "articulated_object_assert.py"


def test_articulated_object():
    run_harness(_HARNESS, "--simulator", "isaacsim", label="isaacsim/articulated-object", timeout=900)
