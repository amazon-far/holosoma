"""Rewrite a tracker ONNX's metadata to the release tracker contract without touching its graph.

The tool copies the checkpoint, replaces all of its metadata with the tracker contract built from a
spec (``tracker_specs``) plus the checkpoint's own joint order, gains, action scales, default joint
positions and observation term names, and drops everything else: training configs, run paths and
any other provenance. It cross-checks the spec against whatever the checkpoint still records
(observation width, history initialization, a serialized training config) and refuses to write a
contract the graph does not match. The computation graph is verified byte-identical before the
destination is replaced. The written contract always records the history initialization; set it with
``--history-initialization`` for a checkpoint trained with the other convention than its spec's.
A checkpoint stamped with the earlier term kinds is rewritten in place with ``convert_tracker_contract``.

    python -m holosoma_tracker.tools.restamp_tracker_onnx SRC.onnx DST.onnx --spec holosoma-local
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import onnx

from holosoma_tracker.contract import (
    HISTORY_INITIALIZATIONS,
    ObservationGroup,
    ObservationTerm,
    TrackerContract,
    parse_tracker_contract,
    term_width,
)
from holosoma_tracker.tools.tracker_specs import SPECS


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _width(value_info: onnx.ValueInfoProto, label: str) -> int:
    dims = value_info.type.tensor_type.shape.dim
    if len(dims) != 2 or dims[1].dim_value < 1:
        raise ValueError(f"ONNX {label} must have shape [batch, width] with a static width")
    return int(dims[1].dim_value)


def _json_list(metadata: Mapping[str, str], key: str) -> list[Any]:
    if key not in metadata:
        raise ValueError(f"Source checkpoint metadata is missing {key!r}")
    try:
        value = json.loads(metadata[key])
    except json.JSONDecodeError as exc:
        raise ValueError(f"Source checkpoint metadata {key!r} is not a JSON list") from exc
    if not isinstance(value, list):
        raise ValueError(f"Source checkpoint metadata {key!r} is not a JSON list")
    return value


def _same(a: float, b: float) -> bool:
    return math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=1e-9)


# Per observation group, the checkpoint's own terms the spec terms stand for: (name, scale).
_SourceTerms = dict[str, list[tuple[str, float]]]


def _build_groups(
    spec: Mapping[str, Any], names: Sequence[str], num_dofs: int
) -> tuple[tuple[ObservationGroup, ...], _SourceTerms]:
    spec_terms = [term for group in spec["groups"] for term in group["terms"]]
    if len(spec_terms) != len(names):
        raise ValueError(f"The spec has {len(spec_terms)} observation terms but the checkpoint names {len(names)}")
    groups = []
    sources: _SourceTerms = {}
    index = 0
    for group in spec["groups"]:
        terms = []
        sources[group["name"]] = []
        for term in group["terms"]:
            name, scale = names[index], float(term.get("scale", 1.0))
            sources[group["name"]].append((name, scale))
            for part in term.get("parts", [term]):
                value = tuple(float(v) for v in part.get("value", ()))
                frames = tuple(int(f) for f in part.get("frames", ()))
                dim = term_width(part["kind"], num_dofs=num_dofs, frames=frames, dim=len(value) or part.get("dim"))
                terms.append(
                    ObservationTerm(
                        name=name + part.get("suffix", ""),
                        kind=part["kind"],
                        dim=dim,
                        scale=scale,
                        frames=frames,
                        value=value,
                    )
                )
            index += 1
        groups.append(
            ObservationGroup(name=group["name"], history_length=int(group["history_length"]), terms=tuple(terms))
        )
    return tuple(groups), sources


def _check_training_config(raw: str, contract: TrackerContract, sources: _SourceTerms) -> None:
    """Compare the spec against the structure a serialized training config records."""
    try:
        config = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("Source checkpoint has an experiment_config that is not valid JSON") from exc
    observation = config.get("observation", {})
    groups = observation.get("groups", {})
    for group in contract.groups:
        recorded = groups.get(group.name)
        if not isinstance(recorded, dict):
            raise ValueError(f"The training config has no observation group {group.name!r}")
        if int(recorded.get("history_length", 1)) != group.history_length:
            raise ValueError(
                f"Group {group.name!r}: the spec history is {group.history_length}, "
                f"training used {recorded.get('history_length')}"
            )
        recorded_terms = recorded.get("terms", {})
        names = [name for name, _ in sources[group.name]]
        if sorted(recorded_terms) != names:
            raise ValueError(f"Group {group.name!r}: the training terms {sorted(recorded_terms)} differ from {names}")
        for name, scale in sources[group.name]:
            if not _same(recorded_terms[name].get("scale", 1.0), scale):
                raise ValueError(f"Term {name!r}: the spec scale {scale} differs from training")
            if recorded_terms[name].get("clip") is not None:
                raise ValueError(f"Term {name!r} was clipped per term in training, which the tracker does not do")
    if "clip_observations" in observation and not _same(observation["clip_observations"], contract.observation_clip):
        raise ValueError("The spec observation clip differs from training")
    robot = config.get("robot", {})
    defaults = robot.get("init_state", {}).get("default_joint_angles")
    if isinstance(defaults, dict):
        for name, value in zip(contract.dof_names, contract.default_joint_pos, strict=False):
            # Exports store the simulator's float32 defaults; training configs store the authored values.
            if name not in defaults or not math.isclose(float(defaults[name]), value, rel_tol=0.0, abs_tol=1e-6):
                raise ValueError(f"default_joint_pos for {name!r} differs from the training config's default pose")
    action_clip = robot.get("control", {}).get("action_clip_value")
    if action_clip is not None and not _same(action_clip, contract.action_clip):
        raise ValueError(f"The spec action clip {contract.action_clip} differs from training ({action_clip})")
    if "dof_names" in robot and tuple(robot["dof_names"]) != contract.dof_names:
        raise ValueError("The training config joint order differs from the checkpoint dof_names")


def _default_joint_pos(metadata: Mapping[str, str], dof_names: tuple[str, ...]) -> tuple[float, ...]:
    """The default joint positions in ``dof_names`` order.

    Exports write ``default_joint_pos`` in the simulator's ``joint_names`` order, while ``kp``, ``kd`` and
    ``action_scale`` follow ``dof_names``, the policy's action order; reorder by name.
    """
    values = [float(v) for v in _json_list(metadata, "default_joint_pos")]
    joint_names = [str(name) for name in _json_list(metadata, "joint_names")] if "joint_names" in metadata else None
    if joint_names is None:
        return tuple(values)
    if len(joint_names) != len(values) or sorted(joint_names) != sorted(dof_names):
        raise ValueError(
            "The checkpoint's joint_names are not a permutation of its dof_names, so default_joint_pos cannot be "
            "ordered by joint"
        )
    by_name = dict(zip(joint_names, values, strict=False))
    return tuple(by_name[name] for name in dof_names)


def build_contract(metadata: Mapping[str, str], spec: Mapping[str, Any]) -> TrackerContract:
    """The release contract for a checkpoint: the spec plus the checkpoint's per-joint values and names."""
    dof_names = tuple(str(name) for name in _json_list(metadata, "dof_names"))
    names = [str(name) for name in _json_list(metadata, "observation_names")]
    groups, sources = _build_groups(spec, names, len(dof_names))
    contract = TrackerContract(
        kind=spec["kind"],
        dof_names=dof_names,
        kp=tuple(float(v) for v in _json_list(metadata, "kp")),
        kd=tuple(float(v) for v in _json_list(metadata, "kd")),
        action_scale=tuple(float(v) for v in _json_list(metadata, "action_scale")),
        default_joint_pos=_default_joint_pos(metadata, dof_names),
        groups=groups,
        observation_clip=float(spec["observation_clip"]),
        action_clip=float(spec["action_clip"]),
        history_initialization=spec["history_initialization"],
        anchor_body=spec["anchor_body"],
        reference_joint_velocity=spec["reference_joint_velocity"],
        control_rate_hz=float(spec["control_rate_hz"]),
        tracking_modes=tuple(spec.get("tracking_modes", ())),
        robot=str(spec.get("robot", "")),
    )
    recorded_history = metadata.get("wbt_history_initialization")
    if recorded_history is not None and recorded_history.strip() != contract.history_initialization:
        raise ValueError(f"The checkpoint records history initialization {recorded_history!r}, the spec does not")
    recorded_anchor = metadata.get("anchor_body_name")
    if recorded_anchor is not None and recorded_anchor.strip() != contract.anchor_body:
        raise ValueError(f"The checkpoint records anchor body {recorded_anchor!r}, the spec does not")
    if "experiment_config" in metadata:
        _check_training_config(metadata["experiment_config"], contract, sources)
    return contract


def restamp_tracker_onnx(
    source: str | Path,
    destination: str | Path,
    spec: Mapping[str, Any],
    *,
    replace: bool = False,
    robot: str | None = None,
    history_initialization: str | None = None,
) -> dict[str, Any]:
    """Write ``destination``: ``source`` with its metadata replaced by the release tracker contract.

    ``robot`` records the robot plant the checkpoint was trained on (a robot preset name), overriding the spec's.
    ``history_initialization`` records how its training filled the observation history at reset, overriding the
    spec's.
    """
    if robot is not None:
        spec = {**spec, "robot": robot}
    if history_initialization is not None:
        spec = {**spec, "history_initialization": history_initialization}
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if source == destination:
        raise ValueError("Source and destination must differ")
    if destination.exists() and not replace:
        raise FileExistsError(destination)

    model = onnx.load(str(source))
    graph_bytes = model.graph.SerializeToString()
    metadata = {entry.key: entry.value for entry in model.metadata_props}
    if len(metadata) != len(model.metadata_props):
        raise ValueError("Source checkpoint has duplicate metadata keys")
    inputs = {value.name: value for value in model.graph.input}
    outputs = {value.name: value for value in model.graph.output}
    if "obs" not in inputs or not set(inputs) <= {"obs", "time_step"} or "actions" not in outputs:
        raise ValueError(f"Not a tracker graph: inputs {sorted(inputs)}, outputs {sorted(outputs)}")

    contract = build_contract(metadata, spec)
    release_metadata = contract.to_metadata()
    parse_tracker_contract(
        release_metadata,
        observation_dim=_width(inputs["obs"], "input 'obs'"),
        action_dim=_width(outputs["actions"], "output 'actions'"),
    )

    del model.metadata_props[:]
    for key in sorted(release_metadata):
        model.metadata_props.append(onnx.StringStringEntryProto(key=key, value=release_metadata[key]))
    model.doc_string = ""

    destination.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent)
    os.close(handle)
    temporary = Path(temporary_name)
    try:
        onnx.save(model, str(temporary))
        written = onnx.load(str(temporary))
        if written.graph.SerializeToString() != graph_bytes:
            raise RuntimeError("Restamping changed the ONNX graph")
        parse_tracker_contract({entry.key: entry.value for entry in written.metadata_props})
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)

    return {
        "source": str(source),
        "destination": str(destination),
        "graph_sha256": _sha256(graph_bytes),
        "kind": contract.kind,
        "robot": contract.robot,
        "history_initialization": contract.history_initialization,
        "observation_dim": contract.observation_dim,
        "removed_metadata_keys": sorted(set(metadata) - set(release_metadata)),
    }


def _load_spec(value: str) -> Mapping[str, Any]:
    if value in SPECS:
        return SPECS[value]
    spec: Mapping[str, Any] = json.loads(Path(value).read_text())
    return spec


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--spec", required=True, help=f"One of {sorted(SPECS)} or a path to a JSON spec")
    parser.add_argument("--replace", action="store_true", help="Overwrite an existing destination")
    parser.add_argument("--robot", default=None, help="Robot preset the checkpoint was trained on (its plant)")
    parser.add_argument(
        "--history-initialization",
        choices=HISTORY_INITIALIZATIONS,
        default=None,
        help="How training filled the observation history at reset, if not the spec's",
    )
    args = parser.parse_args(argv)
    report = restamp_tracker_onnx(
        args.source,
        args.destination,
        _load_spec(args.spec),
        replace=args.replace,
        robot=args.robot,
        history_initialization=args.history_initialization,
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
