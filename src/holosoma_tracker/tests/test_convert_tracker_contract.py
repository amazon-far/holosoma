"""Converting a checkpoint stamped with the earlier term kinds gives the contract the restamp tool writes, with the
graph untouched; a converted checkpoint is left unchanged."""

from __future__ import annotations

import sys
from pathlib import Path

import onnx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _contract import legacy_contract, onnx_metadata, release_contract, write_tracker_onnx

from holosoma_tracker.contract import LAYOUT_KEY, parse_tracker_contract
from holosoma_tracker.tools.convert_tracker_contract import main as convert

CHANGED_KEYS = {LAYOUT_KEY, "observation_names"}


@pytest.mark.parametrize("kind", ["global", "global-pose-validity"])
def test_a_legacy_global_stamp_converts_to_the_release_contract(tmp_path: Path, kind: str) -> None:
    legacy = legacy_contract(kind)
    source, converted, again = tmp_path / "legacy.onnx", tmp_path / "converted.onnx", tmp_path / "again.onnx"
    write_tracker_onnx(source, legacy["metadata"], legacy["observation_dim"])

    convert(str(source), str(converted))

    before, after = onnx.load(str(source)), onnx.load(str(converted))
    assert after.graph.SerializeToString() == before.graph.SerializeToString()
    metadata = onnx_metadata(converted)
    assert {key for key in metadata if metadata[key] != legacy["metadata"][key]} == CHANGED_KEYS
    contract = parse_tracker_contract(metadata, observation_dim=legacy["observation_dim"], action_dim=29)
    assert contract == release_contract(kind)

    convert(str(converted), str(again))
    assert onnx_metadata(again) == metadata


def test_a_local_release_stamp_is_left_unchanged(tmp_path: Path) -> None:
    contract = release_contract("local")
    source, converted = tmp_path / "local.onnx", tmp_path / "converted.onnx"
    write_tracker_onnx(source, contract.to_metadata(), contract.observation_dim)
    convert(str(source), str(converted))
    assert onnx_metadata(converted) == contract.to_metadata()
