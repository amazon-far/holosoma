"""Versioned deployment contract embedded in Holosoma tracker ONNX metadata.

A tracker checkpoint describes itself: the metadata names the tracker kind, the joint order of the
actions, the gains and action scaling it was trained with, and the exact actor observation layout.
The policy builds its observation from this contract alone and refuses a checkpoint whose contract
is missing, partial, or inconsistent with the graph.

Metadata keys (every value is a string; lists and numbers are JSON):

- ``holosoma_tracker_*``: the tracker contract (see ``TrackerContract``).
- ``dof_names``, ``kp``, ``kd``, ``action_scale``, ``default_joint_pos``: per-joint values in the
  policy joint order, which is the order of the ``actions`` output.
- ``observation_names``: the actor observation term names in concatenation order.
"""

from __future__ import annotations

import itertools
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # onnxruntime is an optional (dev) dependency; only load_tracker_contract needs it
    import onnxruntime

CONTRACT_VERSION = 1

TRACKER_KINDS = ("local", "global")
HISTORY_INITIALIZATIONS = ("repeat_first", "zero")
REFERENCE_JOINT_VELOCITIES = ("forward_difference", "stored")
TRACKING_MODES = ("full_body", "five_point", "three_point", "two_point")
ANCHOR_BODIES = ("pelvis",)

# Bodies of the keypoint target, in slot order.
KEYPOINT_BODIES = (
    "pelvis",
    "torso_link",
    "right_ankle_roll_link",
    "left_ankle_roll_link",
    "left_wrist_yaw_link",
    "right_wrist_yaw_link",
)

VERSION_KEY = "holosoma_tracker_contract_version"
KIND_KEY = "holosoma_tracker_kind"
LAYOUT_KEY = "holosoma_tracker_observation_layout"
OBSERVATION_CLIP_KEY = "holosoma_tracker_observation_clip"
ACTION_CLIP_KEY = "holosoma_tracker_action_clip"
HISTORY_INITIALIZATION_KEY = "holosoma_tracker_history_initialization"
ANCHOR_BODY_KEY = "holosoma_tracker_anchor_body"
REFERENCE_JOINT_VELOCITY_KEY = "holosoma_tracker_reference_joint_velocity"
CONTROL_RATE_KEY = "holosoma_tracker_control_rate_hz"
TRACKING_MODES_KEY = "holosoma_tracker_tracking_modes"
# Optional: the robot plant the checkpoint was trained on, a robot preset name (e.g. ``g1_29dof``). Sim2sim
# runners use it to pick the matching simulated plant.
ROBOT_KEY = "holosoma_tracker_robot"

_CONTRACT_PREFIX = "holosoma_tracker_"
_REQUIRED_CONTRACT_KEYS = (
    VERSION_KEY,
    KIND_KEY,
    LAYOUT_KEY,
    OBSERVATION_CLIP_KEY,
    ACTION_CLIP_KEY,
    HISTORY_INITIALIZATION_KEY,
    ANCHOR_BODY_KEY,
    REFERENCE_JOINT_VELOCITY_KEY,
    CONTROL_RATE_KEY,
)
_GLOBAL_CONTRACT_KEYS = (TRACKING_MODES_KEY,)
_OPTIONAL_CONTRACT_KEYS = (ROBOT_KEY,)
ROBOT_KEYS = ("dof_names", "kp", "kd", "action_scale", "default_joint_pos", "observation_names")

# Observation term kinds. A proprioceptive kind reads the live robot state; a reference kind reads
# the reference clip at the listed frame offsets from the current reference frame; ``zeros`` and
# ``constant`` are inputs the deployed tracker always feeds the same value.
PROPRIOCEPTIVE_KINDS = ("projected_gravity", "base_ang_vel", "base_lin_vel", "joint_pos", "joint_vel", "last_action")
REFERENCE_KINDS = (
    "ref_joint_pos",
    "ref_joint_vel",
    "ref_joint_pos_vel",
    "ref_anchor_ori_6d",
    "ref_anchor_pos_delta",
    "keypoint_poses",
    "keypoint_masks",
)
FIXED_KINDS = ("encoder_select", "zeros", "constant")
# ``pose_validity`` is 1 while the tracker consumes a world root pose (``mocap``, ``sim``) and 0 without
# one (``local``, where the anchor translation residual and the root linear velocity also read zero).
ROOT_SOURCE_KINDS = ("pose_validity",)
TERM_KINDS = PROPRIOCEPTIVE_KINDS + REFERENCE_KINDS + FIXED_KINDS + ROOT_SOURCE_KINDS

# Kinds only a global tracker may use: they consume a world-frame root pose or velocity, select one of
# its tracking modes, or report whether a root pose is available.
GLOBAL_KINDS = (
    "base_lin_vel",
    "ref_anchor_pos_delta",
    "keypoint_poses",
    "keypoint_masks",
    "encoder_select",
    "pose_validity",
)


@dataclass(frozen=True)
class ObservationTerm:
    """One actor observation term: ``dim`` values per history frame."""

    name: str
    kind: str
    dim: int
    scale: float = 1.0
    frames: tuple[int, ...] = ()
    value: tuple[float, ...] = ()


@dataclass(frozen=True)
class ObservationGroup:
    """Terms concatenated term-major, each with ``history_length`` frames, oldest first."""

    name: str
    history_length: int
    terms: tuple[ObservationTerm, ...]

    @property
    def dim(self) -> int:
        return self.history_length * sum(term.dim for term in self.terms)


@dataclass(frozen=True)
class TrackerContract:
    kind: str
    dof_names: tuple[str, ...]
    kp: tuple[float, ...]
    kd: tuple[float, ...]
    action_scale: tuple[float, ...]
    default_joint_pos: tuple[float, ...]
    groups: tuple[ObservationGroup, ...]
    observation_clip: float
    action_clip: float
    history_initialization: str
    anchor_body: str
    reference_joint_velocity: str
    control_rate_hz: float
    tracking_modes: tuple[str, ...] = ()
    robot: str = ""

    @property
    def num_dofs(self) -> int:
        return len(self.dof_names)

    @property
    def observation_dim(self) -> int:
        return sum(group.dim for group in self.groups)

    @property
    def terms(self) -> tuple[ObservationTerm, ...]:
        return tuple(term for group in self.groups for term in group.terms)

    @property
    def observation_names(self) -> tuple[str, ...]:
        return tuple(term.name for term in self.terms)

    def uses(self, *kinds: str) -> bool:
        return any(term.kind in kinds for term in self.terms)

    def to_metadata(self) -> dict[str, str]:
        """Serialize to ONNX metadata; ``parse_tracker_contract`` inverts this exactly."""
        metadata = {
            VERSION_KEY: str(CONTRACT_VERSION),
            KIND_KEY: self.kind,
            LAYOUT_KEY: json.dumps([_group_to_json(group) for group in self.groups], separators=(",", ":")),
            OBSERVATION_CLIP_KEY: json.dumps(self.observation_clip),
            ACTION_CLIP_KEY: json.dumps(self.action_clip),
            HISTORY_INITIALIZATION_KEY: self.history_initialization,
            ANCHOR_BODY_KEY: self.anchor_body,
            REFERENCE_JOINT_VELOCITY_KEY: self.reference_joint_velocity,
            CONTROL_RATE_KEY: json.dumps(self.control_rate_hz),
            "dof_names": json.dumps(list(self.dof_names)),
            "kp": json.dumps(list(self.kp)),
            "kd": json.dumps(list(self.kd)),
            "action_scale": json.dumps(list(self.action_scale)),
            "default_joint_pos": json.dumps(list(self.default_joint_pos)),
            "observation_names": json.dumps(list(self.observation_names)),
        }
        if self.kind == "global":
            metadata[TRACKING_MODES_KEY] = json.dumps(list(self.tracking_modes))
        if self.robot:
            metadata[ROBOT_KEY] = self.robot
        return metadata


def _group_to_json(group: ObservationGroup) -> dict[str, Any]:
    terms = []
    for term in group.terms:
        entry: dict[str, Any] = {"name": term.name, "kind": term.kind, "dim": term.dim, "scale": term.scale}
        if term.frames:
            entry["frames"] = list(term.frames)
        if term.value:
            entry["value"] = list(term.value)
        terms.append(entry)
    return {"name": group.name, "history_length": group.history_length, "terms": terms}


def term_width(kind: str, *, num_dofs: int, frames: Sequence[int] = (), dim: int | None = None) -> int:
    """Number of values one history frame of a term contributes."""
    per_frame = {
        "ref_joint_pos": num_dofs,
        "ref_joint_vel": num_dofs,
        "ref_joint_pos_vel": 2 * num_dofs,
        "ref_anchor_ori_6d": 6,
        "ref_anchor_pos_delta": 3,
        "keypoint_poses": 9 * len(KEYPOINT_BODIES),
        "keypoint_masks": len(KEYPOINT_BODIES),
    }
    if kind in per_frame:
        return per_frame[kind] * len(frames)
    fixed = {
        "projected_gravity": 3,
        "base_ang_vel": 3,
        "base_lin_vel": 3,
        "joint_pos": num_dofs,
        "joint_vel": num_dofs,
        "last_action": num_dofs,
        "encoder_select": 2,
        "pose_validity": 1,
    }
    if kind in fixed:
        return fixed[kind]
    if kind in ("zeros", "constant") and dim is not None:
        return dim
    raise ValueError(f"Unknown observation term kind {kind!r}")


def _load_json(metadata: Mapping[str, str], key: str) -> Any:
    raw = metadata.get(key)
    if raw is None:
        raise ValueError(f"Tracker metadata is missing {key!r}")
    try:
        return json.loads(raw)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Tracker metadata {key!r} is not valid JSON") from exc


def _text(metadata: Mapping[str, str], key: str, choices: Sequence[str]) -> str:
    raw = metadata.get(key)
    if not isinstance(raw, str) or raw.strip() not in choices:
        raise ValueError(f"Tracker metadata {key!r} must be one of {tuple(choices)}, got {raw!r}")
    return raw.strip()


def _positive_number(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a number, got {value!r}")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{field} must be positive and finite, got {value!r}")
    return result


def _numbers(metadata: Mapping[str, str], key: str, count: int, *, minimum: float | None = None) -> tuple[float, ...]:
    values = _load_json(metadata, key)
    if not isinstance(values, list) or len(values) != count:
        raise ValueError(f"Tracker metadata {key!r} must be a list of {count} numbers")
    result = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"Tracker metadata {key!r} contains a non-finite or non-numeric value {value!r}")
        if minimum is not None and float(value) < minimum:
            raise ValueError(f"Tracker metadata {key!r} contains {value!r} below {minimum}")
        result.append(float(value))
    return tuple(result)


def _names(metadata: Mapping[str, str], key: str) -> tuple[str, ...]:
    values = _load_json(metadata, key)
    if not isinstance(values, list) or not values or not all(isinstance(value, str) and value for value in values):
        raise ValueError(f"Tracker metadata {key!r} must be a non-empty list of names")
    if len(set(values)) != len(values):
        raise ValueError(f"Tracker metadata {key!r} contains duplicate names")
    return tuple(values)


def _frames(raw: Any, term_name: str) -> tuple[int, ...]:
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"Observation term {term_name!r} needs a non-empty frames list")
    if not all(isinstance(frame, int) and not isinstance(frame, bool) and frame >= 0 for frame in raw):
        raise ValueError(f"Observation term {term_name!r} frames must be non-negative integers, got {raw!r}")
    if any(later <= earlier for earlier, later in itertools.pairwise(raw)):
        raise ValueError(f"Observation term {term_name!r} frames must be strictly increasing, got {raw!r}")
    return tuple(raw)


def _parse_term(raw: Any, *, num_dofs: int) -> ObservationTerm:
    if not isinstance(raw, dict):
        raise ValueError(f"Observation term must be an object, got {raw!r}")
    unknown = set(raw) - {"name", "kind", "dim", "scale", "frames", "value"}
    if unknown:
        raise ValueError(f"Observation term {raw.get('name')!r} has unknown fields {sorted(unknown)}")
    name, kind = raw.get("name"), raw.get("kind")
    if not isinstance(name, str) or not name:
        raise ValueError(f"Observation term has an invalid name {name!r}")
    if kind not in TERM_KINDS:
        raise ValueError(f"Observation term {name!r} has unsupported kind {kind!r}")
    dim = raw.get("dim")
    if isinstance(dim, bool) or not isinstance(dim, int) or dim < 1:
        raise ValueError(f"Observation term {name!r} must declare a positive integer dim, got {dim!r}")
    scale = raw.get("scale", 1.0)
    if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(float(scale)):
        raise ValueError(f"Observation term {name!r} has an invalid scale {scale!r}")

    frames: tuple[int, ...] = ()
    if kind in REFERENCE_KINDS:
        frames = _frames(raw.get("frames"), name)
    elif "frames" in raw:
        raise ValueError(f"Observation term {name!r} of kind {kind!r} does not take frames")

    value: tuple[float, ...] = ()
    if kind == "constant":
        raw_value = raw.get("value")
        if not isinstance(raw_value, list) or not raw_value:
            raise ValueError(f"Constant observation term {name!r} needs a non-empty value list")
        if not all(not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v) for v in raw_value):
            raise ValueError(f"Constant observation term {name!r} has a non-finite value")
        value = tuple(float(v) for v in raw_value)
    elif "value" in raw:
        raise ValueError(f"Observation term {name!r} of kind {kind!r} does not take a value")

    expected = term_width(kind, num_dofs=num_dofs, frames=frames, dim=len(value) if value else dim)
    if dim != expected:
        raise ValueError(f"Observation term {name!r} ({kind}) declares dim {dim}, expected {expected}")
    return ObservationTerm(name=name, kind=kind, dim=dim, scale=float(scale), frames=frames, value=value)


def _parse_layout(raw: Any, *, num_dofs: int) -> tuple[ObservationGroup, ...]:
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{LAYOUT_KEY!r} must be a non-empty list of observation groups")
    groups = []
    for raw_group in raw:
        if not isinstance(raw_group, dict) or set(raw_group) != {"name", "history_length", "terms"}:
            raise ValueError(f"Observation group must have exactly name, history_length and terms: {raw_group!r}")
        name, history = raw_group["name"], raw_group["history_length"]
        if not isinstance(name, str) or not name:
            raise ValueError(f"Observation group has an invalid name {name!r}")
        if isinstance(history, bool) or not isinstance(history, int) or history < 1:
            raise ValueError(f"Observation group {name!r} history_length must be a positive integer")
        terms = raw_group["terms"]
        if not isinstance(terms, list) or not terms:
            raise ValueError(f"Observation group {name!r} must contain terms")
        groups.append(
            ObservationGroup(
                name=name, history_length=history, terms=tuple(_parse_term(term, num_dofs=num_dofs) for term in terms)
            )
        )
    group_names = [group.name for group in groups]
    if len(set(group_names)) != len(group_names):
        raise ValueError(f"Observation group names are duplicated: {group_names}")
    term_names = [term.name for group in groups for term in group.terms]
    if len(set(term_names)) != len(term_names):
        raise ValueError("Observation term names are duplicated")
    return tuple(groups)


def _robot_name(metadata: Mapping[str, str]) -> str:
    if ROBOT_KEY not in metadata:
        return ""
    name = metadata[ROBOT_KEY].strip()
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_\-]*", name) is None:
        raise ValueError(f"{ROBOT_KEY!r} must be a robot preset name, got {metadata[ROBOT_KEY]!r}")
    return name


def parse_tracker_contract(
    metadata: Mapping[str, str], *, observation_dim: int | None = None, action_dim: int | None = None
) -> TrackerContract:
    """Parse and validate a complete tracker contract, rejecting partial or inconsistent metadata."""
    if VERSION_KEY not in metadata:
        raise ValueError(
            "Checkpoint carries no Holosoma tracker contract; export it with the tracker exporter or restamp it with "
            "holosoma_inference.tools.restamp_tracker_onnx."
        )
    known = set(_REQUIRED_CONTRACT_KEYS) | set(_GLOBAL_CONTRACT_KEYS) | set(_OPTIONAL_CONTRACT_KEYS)
    unknown = sorted(key for key in metadata if key.startswith(_CONTRACT_PREFIX) and key not in known)
    if unknown:
        raise ValueError(f"Tracker metadata has unknown contract keys {unknown}")
    missing = [key for key in (*_REQUIRED_CONTRACT_KEYS, *ROBOT_KEYS) if key not in metadata]
    if missing:
        raise ValueError(f"Tracker metadata is incomplete; missing {missing}")
    if metadata[VERSION_KEY].strip() != str(CONTRACT_VERSION):
        raise ValueError(f"Unsupported tracker contract version {metadata[VERSION_KEY]!r}; expected {CONTRACT_VERSION}")

    kind = _text(metadata, KIND_KEY, TRACKER_KINDS)
    dof_names = _names(metadata, "dof_names")
    num_dofs = len(dof_names)
    groups = _parse_layout(_load_json(metadata, LAYOUT_KEY), num_dofs=num_dofs)
    observation_names = _names(metadata, "observation_names")
    layout_names = tuple(term.name for group in groups for term in group.terms)
    if observation_names != layout_names:
        raise ValueError(
            f"observation_names {list(observation_names)} do not match the observation layout {list(layout_names)}"
        )

    tracking_modes: tuple[str, ...] = ()
    if kind == "global":
        if TRACKING_MODES_KEY not in metadata:
            raise ValueError(f"Global tracker metadata is missing {TRACKING_MODES_KEY!r}")
        modes = _load_json(metadata, TRACKING_MODES_KEY)
        if not isinstance(modes, list) or not modes or any(mode not in TRACKING_MODES for mode in modes):
            raise ValueError(f"{TRACKING_MODES_KEY!r} must list modes from {TRACKING_MODES}, got {modes!r}")
        if len(set(modes)) != len(modes) or "full_body" not in modes:
            raise ValueError(f"{TRACKING_MODES_KEY!r} must list unique modes including 'full_body', got {modes!r}")
        tracking_modes = tuple(modes)
    else:
        if TRACKING_MODES_KEY in metadata:
            raise ValueError("A local tracker does not declare tracking modes")
        global_terms = [term.name for group in groups for term in group.terms if term.kind in GLOBAL_KINDS]
        if global_terms:
            raise ValueError(f"Terms {global_terms} are only valid for a global tracker")

    contract = TrackerContract(
        kind=kind,
        dof_names=dof_names,
        kp=_numbers(metadata, "kp", num_dofs, minimum=0.0),
        kd=_numbers(metadata, "kd", num_dofs, minimum=0.0),
        action_scale=_numbers(metadata, "action_scale", num_dofs, minimum=0.0),
        default_joint_pos=_numbers(metadata, "default_joint_pos", num_dofs),
        groups=groups,
        observation_clip=_positive_number(_load_json(metadata, OBSERVATION_CLIP_KEY), OBSERVATION_CLIP_KEY),
        action_clip=_positive_number(_load_json(metadata, ACTION_CLIP_KEY), ACTION_CLIP_KEY),
        history_initialization=_text(metadata, HISTORY_INITIALIZATION_KEY, HISTORY_INITIALIZATIONS),
        anchor_body=_text(metadata, ANCHOR_BODY_KEY, ANCHOR_BODIES),
        reference_joint_velocity=_text(metadata, REFERENCE_JOINT_VELOCITY_KEY, REFERENCE_JOINT_VELOCITIES),
        control_rate_hz=_positive_number(_load_json(metadata, CONTROL_RATE_KEY), CONTROL_RATE_KEY),
        tracking_modes=tracking_modes,
        robot=_robot_name(metadata),
    )
    if observation_dim is not None and contract.observation_dim != observation_dim:
        raise ValueError(
            f"Tracker observation layout is {contract.observation_dim}-D but the ONNX obs input is {observation_dim}-D"
        )
    if action_dim is not None and num_dofs != action_dim:
        raise ValueError(f"Tracker metadata names {num_dofs} joints but the ONNX actions output is {action_dim}-D")
    return contract


def _static_width(node: onnxruntime.NodeArg, label: str) -> int:
    shape = list(node.shape)
    if len(shape) != 2 or not isinstance(shape[1], int) or shape[1] < 1:
        raise ValueError(f"ONNX {label} must have shape [batch, width] with a static width, got {shape}")
    if isinstance(shape[0], int) and shape[0] != 1:
        raise ValueError(f"ONNX {label} batch dimension must be 1 or symbolic, got {shape[0]}")
    return shape[1]


def load_tracker_contract(session: onnxruntime.InferenceSession) -> TrackerContract:
    """Read the contract from a session and check it against the graph's inputs and outputs."""
    inputs = {node.name: node for node in session.get_inputs()}
    outputs = {node.name: node for node in session.get_outputs()}
    if "obs" not in inputs or not set(inputs) <= {"obs", "time_step"}:
        raise ValueError(f"Tracker ONNX inputs must be 'obs' and optionally 'time_step', got {sorted(inputs)}")
    if "actions" not in outputs:
        raise ValueError(f"Tracker ONNX must output 'actions', got {sorted(outputs)}")
    metadata = dict(session.get_modelmeta().custom_metadata_map)
    return parse_tracker_contract(
        metadata,
        observation_dim=_static_width(inputs["obs"], "input 'obs'"),
        action_dim=_static_width(outputs["actions"], "output 'actions'"),
    )
