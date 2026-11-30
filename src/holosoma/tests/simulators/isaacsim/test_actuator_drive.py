"""Actuator groups of the explicit-torque drive and the native PD drive in a minimal Isaac Sim process."""

from __future__ import annotations

from pathlib import Path

import pytest

pytestmark = pytest.mark.isaacsim

pytest.importorskip("isaaclab")

from tests.simulators._run_harness import run_harness  # noqa: E402

_HARNESS = Path(__file__).resolve().parents[1] / "isaacsim_actuator_drive_assert.py"


def test_actuator_drive_groups(tmp_path):
    result_file = tmp_path / "actuator_drive_result.txt"
    run_harness(
        _HARNESS,
        "--result-file",
        str(result_file),
        label="IsaacSim actuator drive groups",
        timeout=600,
        result_file=result_file,
    )
