"""Rewrite a tracker checkpoint's contract to the generic term kinds; the graph and weights are untouched.

Checkpoints stamped before the contract settled on its generic kinds name three inputs of the full-body Global
tracker by what they mean (``keypoint_poses``, ``keypoint_masks``, ``encoder_select``) and its reference joint term
as one ``ref_joint_pos_vel`` term. This rewrites them to the ``zeros`` / ``constant`` and ``ref_joint_pos`` +
``ref_joint_vel`` terms the restamp tool writes, which give the same observation. Only
``holosoma_tracker_observation_layout`` and ``observation_names`` change; a converted checkpoint is left unchanged.

    python -m holosoma_tracker.tools.convert_tracker_contract IN.onnx OUT.onnx
"""

from __future__ import annotations

import json
import sys
from typing import Any

import onnx

from holosoma_tracker.contract import parse_tracker_contract


def generic_terms(terms: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for term in terms:
        kind = term["kind"]
        if kind in ("keypoint_poses", "keypoint_masks"):
            out.append({k: v for k, v in term.items() if k != "frames"} | {"kind": "zeros"})
        elif kind == "encoder_select":
            out.append({"value": [1.0, 0.0], **term, "kind": "constant"})
        elif kind == "ref_joint_pos_vel":
            half = term["dim"] // 2
            out += [
                {**term, "name": f"{term['name']}_pos", "kind": "ref_joint_pos", "dim": half},
                {**term, "name": f"{term['name']}_vel", "kind": "ref_joint_vel", "dim": half},
            ]
        else:
            out.append(term)
    return out


def main(src: str, dst: str) -> None:
    model = onnx.load(src)
    meta = {prop.key: prop for prop in model.metadata_props}
    layout = json.loads(meta["holosoma_tracker_observation_layout"].value)
    for group in layout:
        group["terms"] = generic_terms(group["terms"])
    meta["holosoma_tracker_observation_layout"].value = json.dumps(layout, separators=(",", ":"))
    meta["observation_names"].value = json.dumps([term["name"] for group in layout for term in group["terms"]])
    parse_tracker_contract({key: prop.value for key, prop in meta.items()})
    onnx.save(model, dst)


if __name__ == "__main__":
    main(*sys.argv[1:3])
