"""The policy contract of a Holosoma tracker ONNX, as the HumanTracker backends read it.

The ``holosoma_local`` and ``holosoma_global`` backends read the Holosoma tracker contract of the released checkpoints
(``holosoma_tracker_*`` keys plus ``dof_names``, ``kp``, ``kd``, ``action_scale``, ``default_joint_pos`` and
``observation_names``); ``holosoma_local.onnx`` has one ``obs`` input, the Holosoma-Global files have ``obs`` and an
unused ``time_step``. The reference frames, the Global kind, variant and tracking modes come from the tracker contract
alone; the default pose, history initialization and anchor body come from training metadata (``experiment_config``
and the exporter's own keys) when a file carries it, otherwise from the tracker contract, which gives the same values.
The effort limits come from the training config when a file carries one, otherwise from the built-in G1 Model 15 table
``G1_EFFORT_LIMITS``. ``setup_humantracker.sh`` copies this file into the harness as
``src/humantracker/eval/backends/holosoma_contract.py``; it needs only numpy.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

OBS_INPUT = "obs"
TIME_STEP_INPUT = "time_step"

# Effort limits (N m) of the plant the released trackers were trained on (the Unitree G1 Model 15 limits of
# holosoma_tracker/robots/g1_model15.yaml); training metadata carries the same table in its experiment config.
G1_EFFORT_LIMITS = {
    "left_hip_pitch_joint": 139.0,
    "left_hip_roll_joint": 139.0,
    "left_hip_yaw_joint": 88.0,
    "left_knee_joint": 139.0,
    "left_ankle_pitch_joint": 35.0,
    "left_ankle_roll_joint": 35.0,
    "right_hip_pitch_joint": 139.0,
    "right_hip_roll_joint": 139.0,
    "right_hip_yaw_joint": 88.0,
    "right_knee_joint": 139.0,
    "right_ankle_pitch_joint": 35.0,
    "right_ankle_roll_joint": 35.0,
    "waist_yaw_joint": 88.0,
    "waist_roll_joint": 35.0,
    "waist_pitch_joint": 35.0,
    "left_shoulder_pitch_joint": 25.0,
    "left_shoulder_roll_joint": 25.0,
    "left_shoulder_yaw_joint": 25.0,
    "left_elbow_joint": 25.0,
    "left_wrist_roll_joint": 25.0,
    "left_wrist_pitch_joint": 10.0,
    "left_wrist_yaw_joint": 10.0,
    "right_shoulder_pitch_joint": 25.0,
    "right_shoulder_roll_joint": 25.0,
    "right_shoulder_yaw_joint": 25.0,
    "right_elbow_joint": 25.0,
    "right_wrist_roll_joint": 25.0,
    "right_wrist_pitch_joint": 10.0,
    "right_wrist_yaw_joint": 10.0,
}

# Release-contract tracking mode -> the backend's mode name (the backend runs the full-body mode only).
TRACKING_MODE_NAMES = {"full_body": "dense_29dof"}
GLOBAL_VARIANT = "dense_29dof_5pt_3pt_2pt"
# Frames of the 0.2 s reference horizon at 50 Hz, the schedule of every released tracker.
REFERENCE_FRAMES = (0, 2, 4, 6, 8)


def _robot_config(meta: Mapping[str, str]) -> dict[str, Any] | None:
    text = meta.get("experiment_config")
    if not text:
        return None
    return json.loads(text)["robot"]


def _strip(value: str) -> str:
    return value.strip().strip('"')


def policy_inputs(inputs: Mapping[str, Sequence[Any]]) -> tuple[int, bool]:
    """``(obs dim, has time_step)`` of a graph whose inputs are ``obs`` and optionally ``time_step``."""
    names = set(inputs)
    if OBS_INPUT not in names or not names <= {OBS_INPUT, TIME_STEP_INPUT}:
        raise ValueError(f"policy inputs {sorted(names)} are neither ['obs'] nor ['obs', 'time_step']")
    return int(inputs[OBS_INPUT][-1]), TIME_STEP_INPUT in names


def feed(obs: np.ndarray, has_time_step: bool) -> dict[str, np.ndarray]:
    """The session feed: ``obs``, plus a zero ``time_step`` when the graph declares one (the actor ignores it)."""
    if has_time_step:
        return {OBS_INPUT: obs, TIME_STEP_INPUT: np.zeros((1, 1), dtype=np.float32)}
    return {OBS_INPUT: obs}


def effort_limits(meta: Mapping[str, str]) -> dict[str, float]:
    """Per-joint effort limits: the training config's table, else the plant table of the released trackers."""
    robot = _robot_config(meta)
    if robot is not None:
        return dict(zip(robot["dof_names"], [float(v) for v in robot["dof_effort_limit_list"]], strict=True))
    names = json.loads(meta["dof_names"])
    missing = sorted(set(names) - set(G1_EFFORT_LIMITS))
    if missing:
        raise ValueError(f"no effort limit for {missing}")
    return {name: G1_EFFORT_LIMITS[name] for name in names}


def default_joint_angles(meta: Mapping[str, str]) -> dict[str, float]:
    """The default pose by joint name, as the training config writes it.

    The release contract stores the default pose as float32 values (-0.31200000643730164); the training config
    stores the decimals (-0.312). The shortest decimal that rounds to the same float32 recovers the decimals exactly,
    so both kinds of metadata give the same observation.
    """
    robot = _robot_config(meta)
    if robot is not None:
        return {name: float(value) for name, value in robot["init_state"]["default_joint_angles"].items()}
    names = json.loads(meta["dof_names"])
    values = json.loads(meta["default_joint_pos"])
    if len(values) != len(names):
        raise ValueError(f"default_joint_pos has {len(values)} values for {len(names)} joints")
    return {name: float(str(np.float32(value))) for name, value in zip(names, values, strict=True)}


def history_initialization(meta: Mapping[str, str], default: str) -> str:
    value = meta.get("wbt_history_initialization") or meta.get("holosoma_tracker_history_initialization")
    return _strip(value) if value else default


def anchor_body(meta: Mapping[str, str]) -> str:
    value = meta.get("anchor_body_name") or meta.get("holosoma_tracker_anchor_body")
    return _strip(value) if value else "pelvis"


def is_global_export(meta: Mapping[str, str]) -> bool:
    """A Holosoma-Global export: a tracker contract of kind ``global``."""
    return _strip(meta.get("holosoma_tracker_kind", "")) == "global"


def global_variant(meta: Mapping[str, str]) -> str:
    """The observation variant of a Global export: the 0.2 s variant when its reference frames are the 0.2 s ones."""
    return GLOBAL_VARIANT if future_frames(meta) == REFERENCE_FRAMES else ""


def tracking_modes(meta: Mapping[str, str]) -> list[str]:
    """The tracking modes of a Global export that the backend runs, in its names (``dense_29dof``)."""
    modes = json.loads(meta.get("holosoma_tracker_tracking_modes", "[]"))
    return [TRACKING_MODE_NAMES[mode] for mode in modes if mode in TRACKING_MODE_NAMES]


def future_frames(meta: Mapping[str, str]) -> tuple[int, ...] | None:
    """The reference frames the actor was trained on, from the tracker contract's observation layout, or None when the
    metadata has no layout or its layout names no frames."""
    layout = meta.get("holosoma_tracker_observation_layout")
    if not layout:
        return None
    found = {
        tuple(int(frame) for frame in term["frames"])
        for group in json.loads(layout)
        for term in group["terms"]
        if "frames" in term
    }
    if len(found) > 1:
        raise ValueError(f"reference terms disagree on their frames: {sorted(found)}")
    return found.pop() if found else None
