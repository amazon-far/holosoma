"""Shared builders of the contract tests: export records, release contracts and stub tracker ONNX files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from holosoma_tracker.contract import TrackerContract
from holosoma_tracker.export import SPECS, build_contract
from holosoma_tracker.networks.local import NUM_DOFS

FIXTURES = Path(__file__).resolve().parent / "fixtures"
KINDS = ("local", "global", "global-pose-validity")


def _fixture_json(directory: str, name: str) -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads((FIXTURES / directory / f"{name}.json").read_text())
    return loaded


def export_record(kind: str) -> dict[str, Any]:
    """A training export's metadata (reduced): per-joint values, term names and the training config structure.

    Like the released checkpoints, the local export records its repeat-first history and the global exports record no
    history initialization (their training zero-filled). ``global-pose-validity`` is the global export with the
    trailing pose-validity input.
    """
    return _fixture_json("exports", f"holosoma_{kind.replace('-', '_')}_export")


def release_contract(kind: str) -> TrackerContract:
    return build_contract(export_record(kind)["metadata"], SPECS[f"holosoma-{kind}"])


def write_tracker_onnx(path: Path, metadata: dict[str, str], obs_dim: int) -> None:
    """An ``obs``/``time_step`` -> ``actions`` stub actor carrying ``metadata``."""
    i = np.arange(obs_dim, dtype=np.float64)[:, None]
    j = np.arange(NUM_DOFS, dtype=np.float64)[None, :]
    weight = (0.02 * np.sin(0.7 * i + 1.3 * j)).astype(np.float32)
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["obs", "W"], ["h"]), helper.make_node("Tanh", ["h"], ["actions"])],
        "tracker_stub",
        [
            helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, obs_dim]),
            helper.make_tensor_value_info("time_step", TensorProto.FLOAT, [1, 1]),
        ],
        [helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, NUM_DOFS])],
        initializer=[numpy_helper.from_array(weight, "W")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    for key, value in metadata.items():
        model.metadata_props.append(onnx.StringStringEntryProto(key=key, value=value))
    onnx.save(model, str(path))
