"""Unitree G1 Model 15 plant: joint limits, armatures and PD gains from ``g1_model15.yaml``.

Every Holosoma tracker preset reads its plant numbers from that file instead of copying them. Loading re-derives each
joint's kp, kd and action scale from its motor armature and the gain convention, so the file cannot drift from it.
"""

from __future__ import annotations

import functools
import math
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

G1_MODEL15_PATH = Path(__file__).resolve().parent / "g1_model15.yaml"

JOINT_KEYS = ("effort_limit", "velocity_limit", "armature", "kp", "kd", "action_scale", "default")


@functools.lru_cache(maxsize=1)
def load_g1_model15() -> dict[str, Any]:
    """The parsed and validated plant file."""
    with G1_MODEL15_PATH.open(encoding="utf-8") as handle:
        plant: dict[str, Any] = yaml.safe_load(handle)
    _validate(plant)
    return plant


def _validate(plant: dict[str, Any]) -> None:
    gains = plant["gain_convention"]
    omega = 2.0 * math.pi * float(gains["natural_freq_hz"])
    zeta = float(gains["damping_ratio"])
    factor = float(gains["action_scale_factor"])
    motors = plant["motors"]
    joints = plant["joints"]
    if len(joints) != 29 or len({joint["name"] for joint in joints}) != 29:
        raise ValueError(f"{G1_MODEL15_PATH.name} must list 29 unique joints")
    for joint in joints:
        armature = float(motors[joint["motor"]]["armature"])
        expected = {
            "armature": armature,
            "kp": armature * omega**2,
            "kd": 2.0 * zeta * armature * omega,
            "action_scale": factor * float(joint["effort_limit"]) / (armature * omega**2),
        }
        for key, value in expected.items():
            if not math.isclose(float(joint[key]), value, rel_tol=1e-5):
                raise ValueError(f"{joint['name']} {key}={joint[key]} but the gain convention gives {value:.9g}")


def joint_values(key: str, dof_names: Sequence[str]) -> list[float]:
    """Per-joint ``key`` (one of ``JOINT_KEYS``) in ``dof_names`` order."""
    if key not in JOINT_KEYS:
        raise KeyError(key)
    by_name = {joint["name"]: float(joint[key]) for joint in load_g1_model15()["joints"]}
    return [by_name[name] for name in dof_names]


def joint_ranges(dof_names: Sequence[str]) -> tuple[list[float], list[float]]:
    """Lower and upper joint position limits in ``dof_names`` order."""
    by_name = {joint["name"]: joint["range"] for joint in load_g1_model15()["joints"]}
    return [float(by_name[name][0]) for name in dof_names], [float(by_name[name][1]) for name in dof_names]


def group_gains(key: str) -> dict[str, float]:
    """kp or kd keyed by the side-free joint group of ``RobotControlConfig`` (e.g. ``wrist_pitch``)."""
    if key not in ("kp", "kd"):
        raise KeyError(key)
    groups: dict[str, float] = {}
    for joint in load_g1_model15()["joints"]:
        group = re.sub(r"^(left_|right_)|_joint$", "", joint["name"])
        value = float(joint[key])
        if group in groups and not math.isclose(groups[group], value, rel_tol=1e-9):
            raise ValueError(f"left/right {key} differ for {group}")
        groups[group] = value
    return groups


__all__ = ["G1_MODEL15_PATH", "JOINT_KEYS", "group_gains", "joint_ranges", "joint_values", "load_g1_model15"]
