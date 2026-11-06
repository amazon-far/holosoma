"""Live IsaacSim unified all_root_states (robot+object) (GPU), one sim per subprocess.

Runs all_root_states_unified_assert.py: index/read/write/clone/sentinel checks for names including
BOTH "robot" and the free object, in every env.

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

_HARNESS = Path(__file__).resolve().parents[1] / "all_root_states_unified_assert.py"


def test_all_root_states_unified(tmp_path, run_isaacsim_harness, isaaclab_backend, request):
    if isaaclab_backend == "isaaclab2":
        request.node.add_marker(
            pytest.mark.xfail(
                strict=False,
                reason="World-frame angular velocity can exceed the round-trip tolerance on Lab 2 CI.",
            )
        )
    result_file = tmp_path / "all_root_states_unified.txt"
    run_isaacsim_harness(
        _HARNESS,
        "--num-envs",
        "4",
        "--result-file",
        str(result_file),
        label="isaacsim/all-root-states-unified (num_envs=4)",
        timeout=900,
        result_file=result_file,
    )
