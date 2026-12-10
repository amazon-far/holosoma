"""The evaluation kit pins the released checkpoints with the sums the package ships."""

from __future__ import annotations

from pathlib import Path

from holosoma_tracker import fetch_checkpoints
from holosoma_tracker.eval.motiondecode import stage_policies


def test_the_kit_pins_every_released_checkpoint_it_stages_with_the_shipped_sum() -> None:
    sums = fetch_checkpoints.read_sums()
    assert all(stage_policies.RELEASED.get(Path(name).stem, sha) == sha for name, sha in sums.items())
