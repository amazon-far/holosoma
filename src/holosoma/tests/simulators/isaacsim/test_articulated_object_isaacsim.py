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

_HARNESS = Path(__file__).resolve().parents[1] / "articulated_object_assert.py"


@pytest.mark.parametrize("physics", ["physx", "newton"])
def test_articulated_object(physics, tmp_path, isaaclab_backend, run_isaacsim_harness):
    if physics == "newton" and isaaclab_backend == "isaaclab2":
        pytest.skip("Newton requires Isaac Lab 3.")
    result_file = tmp_path / "articulated_object.txt"
    run_isaacsim_harness(
        _HARNESS,
        "--physics",
        physics,
        "--result-file",
        str(result_file),
        label=f"{isaaclab_backend}/{physics}/articulated-object",
        timeout=900,
        result_file=result_file,
    )
