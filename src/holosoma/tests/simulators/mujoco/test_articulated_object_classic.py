"""Live MuJoCo ClassicBackend (CPU) run of articulated_object_assert.py: articulated objects' passive joints
are simulated, served as state and reset. Each case builds its own sim in the shared harness worker.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("mujoco")

# MuJoCo ClassicBackend (CPU) only.
pytestmark = pytest.mark.mujoco_classic

from tests.simulators._run_harness import run_harness  # noqa: E402

_HARNESS = Path(__file__).resolve().parents[1] / "articulated_object_assert.py"


def test_articulated_object():
    run_harness(_HARNESS, "--simulator", "mujoco", label="mujoco/articulated-object", timeout=600, reuse_process=True)
