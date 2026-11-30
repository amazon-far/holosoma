"""Ground and self-collision audit on the G1 collision geometry, kinematic metrics and the admission gates."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from holosoma_retargeting.cascaded_retargeting.bvh import Array
from holosoma_retargeting.cascaded_retargeting.config import (
    COLLISION_GROUP,
    GROUND_GEOM,
    GateConfig,
    robot_collision_geoms,
)
from holosoma_retargeting.cascaded_retargeting.motion import BODY_NAMES, FPS, backward_difference
from holosoma_retargeting.cascaded_retargeting.support import (
    CONTACT_BODIES,
    GATED_FLOATING_BODIES,
    hand_leg_pair,
)

FOOT_BODIES = {"left": "left_ankle_roll_link", "right": "right_ankle_roll_link"}
DEPTH_BUCKETS_M = {
    "gt_001mm": 0.001,
    "gt_005mm": 0.005,
    "gt_010mm": 0.010,
    "gt_020mm": 0.020,
    "gt_050mm": 0.050,
    "gt_100mm": 0.100,
}


def quantiles(values: Array) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    return {
        "min": float(np.min(values)),
        "p05": float(np.quantile(values, 0.05)),
        "p50": float(np.quantile(values, 0.50)),
        "p95": float(np.quantile(values, 0.95)),
        "p99": float(np.quantile(values, 0.99)),
        "max": float(np.max(values)),
    }


class CollisionAuditor:
    """Per-frame geometry heights above the ground plane and self-penetration depths of the robot's collision geoms.

    Collision geoms are the robot's geoms in MuJoCo group 3; the ground is the plane geom ``floor`` at z = 0.
    """

    def __init__(self, scene_xml: Path) -> None:
        self.model = mujoco.MjModel.from_xml_path(str(scene_xml))
        self.data = mujoco.MjData(self.model)
        self.ground_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, GROUND_GEOM)
        if self.ground_id < 0:
            raise ValueError(f"{scene_xml}: no {GROUND_GEOM!r} geom")
        self.geoms = robot_collision_geoms(self.model)
        if not self.geoms:
            raise ValueError(f"{scene_xml}: no group-{COLLISION_GROUP} collision geoms")
        self.body_names = [
            mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, body) or "" for body in range(self.model.nbody)
        ]
        self.geom_labels = [
            f"{self.body_names[int(self.model.geom_bodyid[geom])]}:"
            f"{mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, geom) or geom}"
            for geom in range(self.model.ngeom)
        ]
        foot_ids = {side: self._body_id(name) for side, name in FOOT_BODIES.items()}
        self.foot_geoms = {
            side: [geom for geom in self.geoms if int(self.model.geom_bodyid[geom]) == body]
            for side, body in foot_ids.items()
        }
        feet = {geom for geoms in self.foot_geoms.values() for geom in geoms}
        self.nonfoot_geoms = [geom for geom in self.geoms if geom not in feet]
        self.contact_geoms = {
            name: [geom for geom in self.geoms if int(self.model.geom_bodyid[geom]) == self._body_id(body)]
            for name, body in CONTACT_BODIES.items()
        }
        for name, geoms in [*self.foot_geoms.items(), *self.contact_geoms.items()]:
            if not geoms:
                raise ValueError(f"{scene_xml}: {name} has no collision geometry")
        lower = np.full(self.model.nq, -np.inf)
        upper = np.full(self.model.nq, np.inf)
        lower[self.model.jnt_qposadr[1:]] = self.model.jnt_range[1:, 0]
        upper[self.model.jnt_qposadr[1:]] = self.model.jnt_range[1:, 1]
        self.joint_lower = lower[7:]
        self.joint_upper = upper[7:]

    def _body_id(self, name: str) -> int:
        body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
        if body < 0:
            raise ValueError(f"the G1 scene has no body {name}")
        return int(body)

    def _lowest_z(self, geom: int) -> float:
        """Lowest point of a geom in the world frame (bounding sphere for shapes without a closed form)."""
        model, data = self.model, self.data
        z = float(data.geom_xpos[geom][2])
        size = model.geom_size[geom]
        axis_z = data.geom_xmat[geom].reshape(3, 3)[2]
        kind = int(model.geom_type[geom])
        if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
            return z - float(size[0])
        if kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
            return z - float(size[0]) - abs(float(axis_z[2])) * float(size[1])
        if kind == mujoco.mjtGeom.mjGEOM_BOX:
            return z - float(np.abs(axis_z) @ size)
        if kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
            radial = float(np.sqrt(max(0.0, 1.0 - float(axis_z[2]) ** 2)))
            return z - abs(float(axis_z[2])) * float(size[1]) - radial * float(size[0])
        return z - float(model.geom_rbound[geom])

    def _pose(self, qpos: Array) -> None:
        self.data.qpos[:] = qpos
        mujoco.mj_kinematics(self.model, self.data)

    def ground_heights(self, qpos: Array) -> dict[str, Array]:
        """Per frame: lowest non-foot, left-foot and right-foot geometry, and lowest geometry per contact body."""
        frames = len(qpos)
        groups = {
            "nonfoot": self.nonfoot_geoms,
            "left_foot": self.foot_geoms["left"],
            "right_foot": self.foot_geoms["right"],
            **{f"body:{name}": geoms for name, geoms in self.contact_geoms.items()},
        }
        heights = {name: np.zeros(frames) for name in groups}
        for frame, values in enumerate(np.asarray(qpos, dtype=np.float64)):
            self._pose(values)
            lowest = {geom: self._lowest_z(geom) for geom in self.geoms}
            for name, geoms in groups.items():
                heights[name][frame] = min(lowest[geom] for geom in geoms)
        return heights

    def audit(self, qpos: Array, hand_leg_contact: dict[str, Array] | None = None) -> dict[str, Any]:
        """Per frame: non-foot ground penetration, foot heights, self-collision depths (hand-on-leg contact exempt)."""
        model, data = self.model, self.data
        frames = len(qpos)
        ground_depth = np.zeros(frames)
        ground_shape = [""] * frames
        self_depth = np.zeros(frames)
        self_shape = [""] * frames
        kept_depth = np.zeros(frames)
        exempt_depth = np.zeros(frames)
        exempt_frames = 0
        foot_z = {side: np.zeros(frames) for side in self.foot_geoms}
        robot = set(self.geoms)
        contact = hand_leg_contact or {}
        for frame, values in enumerate(np.asarray(qpos, dtype=np.float64)):
            self._pose(values)
            for side, geoms in self.foot_geoms.items():
                foot_z[side][frame] = min(self._lowest_z(geom) for geom in geoms)
            for geom in self.nonfoot_geoms:
                depth = -self._lowest_z(geom)
                if depth > ground_depth[frame]:
                    ground_depth[frame] = depth
                    ground_shape[frame] = self.geom_labels[geom]
            mujoco.mj_collision(model, data)
            exempt = False
            for index in range(data.ncon):
                pair = data.contact[index]
                geom1, geom2 = int(pair.geom1), int(pair.geom2)
                if pair.dist >= 0.0 or geom1 not in robot or geom2 not in robot:
                    continue
                depth = -float(pair.dist)
                if depth > self_depth[frame]:
                    self_depth[frame] = depth
                    self_shape[frame] = "|".join(sorted((self.geom_labels[geom1], self.geom_labels[geom2])))
                hand = hand_leg_pair(
                    self.body_names[int(model.geom_bodyid[geom1])], self.body_names[int(model.geom_bodyid[geom2])]
                )
                if hand is not None and bool(contact.get(hand, np.zeros(frames, dtype=bool))[frame]):
                    exempt_depth[frame] = max(exempt_depth[frame], depth)
                    exempt = True
                else:
                    kept_depth[frame] = max(kept_depth[frame], depth)
            exempt_frames += int(exempt)

        def summary(depths: Array, shapes: list[str]) -> dict[str, Any]:
            worst = int(np.argmax(depths))
            return {
                "max_depth_m": float(depths[worst]),
                "max_depth_frame": worst,
                "max_depth_shape": shapes[worst],
                "penetrating_frame_counts": {
                    name: int(np.count_nonzero(depths > limit)) for name, limit in DEPTH_BUCKETS_M.items()
                },
            }

        return {
            "ground": summary(ground_depth, ground_shape),
            "self": summary(self_depth, self_shape),
            "foot_min_z_m": foot_z,
            "self_collision_exemption": {
                "max_depth_m": float(self_depth.max()),
                "max_depth_non_exempt_m": float(kept_depth.max()),
                "non_exempt_frames_by_depth": kept_depth,
                "exempt_frame_count": exempt_frames,
                "max_exempt_depth_m": float(exempt_depth.max()),
            },
        }


def kinematic_metrics(joint_vel: Array, joint_names: tuple[str, ...], deadband_rad_s2: float) -> dict[str, Any]:
    """Speed, acceleration, jerk and acceleration sign flips of the stored velocities (backward differences)."""
    velocity = np.asarray(joint_vel, dtype=np.float64)
    if velocity.ndim != 2 or velocity.shape[1] != 6 + len(joint_names):
        raise ValueError("joint velocity shape does not match the root and joint names")
    acceleration = backward_difference(velocity, FPS)
    acceleration_start = 1 if len(acceleration) > 1 else 0
    jerk = np.zeros_like(acceleration)
    if len(acceleration) > 2:
        jerk[2:] = np.diff(acceleration[1:], axis=0) * FPS
    jerk_start = 2 if len(jerk) > 2 else 0
    joint_acceleration = acceleration[acceleration_start:, 6:]
    if len(joint_acceleration) > 1:
        sign = np.sign(joint_acceleration)
        active = np.abs(joint_acceleration) > deadband_rad_s2
        flips = (sign[1:] != sign[:-1]) & active[1:] & active[:-1]
        flip_fraction = float(np.mean(flips))
    else:
        flip_fraction = 0.0
    joint_jerk = np.max(np.abs(jerk[:, 6:]), axis=1)
    jerk_values = joint_jerk[jerk_start:]
    worst_joint = np.unravel_index(
        int(np.argmax(np.abs(acceleration[acceleration_start:, 6:]))), joint_acceleration.shape
    )
    return {
        "actuated_joint_accel_sign_flip_fraction": flip_fraction,
        "actuated_joint_jerk_p99_rad_s3": float(np.percentile(jerk_values, 99)) if len(jerk_values) else 0.0,
        "max_root_linear_speed_m_s": float(np.max(np.linalg.norm(velocity[:, :3], axis=1))),
        "max_root_angular_speed_rad_s": float(np.max(np.linalg.norm(velocity[:, 3:6], axis=1))),
        "max_actuated_joint_speed_rad_s": float(np.max(np.abs(velocity[:, 6:]))),
        "max_root_linear_acceleration_m_s2": float(np.max(np.linalg.norm(acceleration[:, :3], axis=1))),
        "max_root_angular_acceleration_rad_s2": float(np.max(np.linalg.norm(acceleration[:, 3:6], axis=1))),
        "max_actuated_joint_acceleration_rad_s2": float(np.max(np.abs(acceleration[:, 6:]))),
        "max_actuated_joint_jerk_rad_s3": float(np.max(joint_jerk)),
        "max_actuated_joint_acceleration_at": {
            "frame": int(worst_joint[0]) + acceleration_start,
            "joint_name": joint_names[int(worst_joint[1])],
        },
    }


def joint_limit_metrics(qpos: Array, lower: Array, upper: Array, joint_names: tuple[str, ...]) -> dict[str, Any]:
    joints = np.asarray(qpos, dtype=np.float64)[:, 7:]
    margin = np.minimum(joints - lower, upper - joints)
    frame, joint = np.unravel_index(int(np.argmin(margin)), margin.shape)
    return {
        "minimum_margin_rad": float(margin[frame, joint]),
        "minimum_margin_frame": int(frame),
        "minimum_margin_joint_name": joint_names[int(joint)],
        "max_violation_rad": float(np.max(np.maximum(0.0, -margin))),
        "margin_rad": quantiles(margin),
    }


def pose_fidelity_metrics(source_positions: Array, source_names: tuple[str, ...], body_pos: Array) -> dict[str, Any]:
    """Direction error of each limb segment between the source and the robot (reported, never gated)."""
    points = {
        "Hips": "pelvis",
        "Chest": "torso_link",
        "LeftArm": "left_shoulder_roll_link",
        "LeftForeArm": "left_elbow_link",
        "LeftHand": "left_wrist_yaw_link",
        "RightArm": "right_shoulder_roll_link",
        "RightForeArm": "right_elbow_link",
        "RightHand": "right_wrist_yaw_link",
        "LeftLeg": "left_hip_roll_link",
        "LeftShin": "left_knee_link",
        "LeftFoot": "left_ankle_roll_link",
        "RightLeg": "right_hip_roll_link",
        "RightShin": "right_knee_link",
        "RightFoot": "right_ankle_roll_link",
    }
    segments = {
        "torso": ("Hips", "Chest"),
        "left_upper_arm": ("LeftArm", "LeftForeArm"),
        "left_forearm": ("LeftForeArm", "LeftHand"),
        "right_upper_arm": ("RightArm", "RightForeArm"),
        "right_forearm": ("RightForeArm", "RightHand"),
        "left_thigh": ("LeftLeg", "LeftShin"),
        "left_shin": ("LeftShin", "LeftFoot"),
        "right_thigh": ("RightLeg", "RightShin"),
        "right_shin": ("RightShin", "RightFoot"),
    }
    source_index = {name: index for index, name in enumerate(source_names)}
    robot = np.asarray(body_pos, dtype=np.float64)
    source = np.asarray(source_positions, dtype=np.float64)

    def direction(values: Array) -> Array:
        return np.asarray(values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1.0e-12))

    errors = {}
    for name, (start, end) in segments.items():
        human = source[:, source_index[end]] - source[:, source_index[start]]
        g1 = robot[:, BODY_NAMES.index(points[end])] - robot[:, BODY_NAMES.index(points[start])]
        cosine = np.clip(np.sum(direction(human) * direction(g1), axis=1), -1.0, 1.0)
        errors[name] = np.rad2deg(np.arccos(cosine))
    return {
        "segment_direction_error_deg": {name: quantiles(values) for name, values in errors.items()},
        "all_segment_direction_error_deg": quantiles(np.concatenate(list(errors.values()))),
    }


def gate_reasons(
    gates: GateConfig,
    *,
    frames: int,
    validation: dict[str, Any],
    collision: dict[str, Any],
    floating: dict[str, dict[str, Any]],
    support_floating: dict[str, dict[str, Any]],
    kinematics: dict[str, Any],
    spike_repair: dict[str, Any] | None,
) -> tuple[list[str], list[str]]:
    """``(structural, quality)`` failure reasons; a clip is admitted only when both are empty."""
    structural: list[str] = []
    quality: list[str] = []
    if spike_repair is not None and float(spike_repair["repaired_frame_fraction"]) > gates.max_repaired_frame_fraction:
        quality.append("spike_repair_fraction")
    for body, metrics in support_floating.items():
        if body in ("LeftFoot", "RightFoot") or body not in GATED_FLOATING_BODIES:
            continue
        if float(metrics["floating_contact_fraction"]) > gates.max_floating_contact_fraction:
            quality.append(f"{body}_floating_fraction")
        if int(metrics["max_consecutive_floating_frames"]) > gates.max_floating_consecutive_frames:
            quality.append(f"{body}_floating_run")
    exemption = collision["self_collision_exemption"]
    persistent = int(np.count_nonzero(exemption["non_exempt_frames_by_depth"] > gates.self_collision_report_depth_m))
    if float(validation["max_joint_limit_violation_rad"]) > gates.max_joint_limit_violation_rad:
        structural.append("joint_limit")
    if float(collision["ground"]["max_depth_m"]) > gates.max_nonfoot_ground_depth_m + 1.0e-6:
        structural.append("nonfoot_ground_penetration")
    structural.extend(
        f"{side}_foot_ground_penetration"
        for side in ("left", "right")
        if float(np.min(collision["foot_min_z_m"][side])) < gates.min_foot_ground_z_m - 1.0e-6
    )
    if float(collision["self"]["max_depth_m"]) > gates.max_self_collision_depth_m + 1.0e-6:
        structural.append("severe_self_collision_depth")
    if persistent / frames > gates.max_self_collision_report_fraction:
        structural.append("persistent_self_collision")
    for side in ("left", "right"):
        metrics = floating[side]
        if float(metrics["floating_contact_fraction"]) > gates.max_floating_contact_fraction:
            quality.append(f"{side}_foot_floating_fraction")
        if int(metrics["max_consecutive_floating_frames"]) > gates.max_floating_consecutive_frames:
            quality.append(f"{side}_foot_floating_run")
    for name, limit in gates.kinematic_limits().items():
        if kinematics[f"max_{name}"] > limit:
            quality.append(name)
    if kinematics["actuated_joint_accel_sign_flip_fraction"] > gates.max_accel_sign_flip_fraction:
        quality.append("actuated_joint_accel_oscillation")
    if (
        gates.max_actuated_joint_jerk_p99_rad_s3 > 0.0
        and kinematics["actuated_joint_jerk_p99_rad_s3"] > gates.max_actuated_joint_jerk_p99_rad_s3
    ):
        quality.append("actuated_joint_jerk_p99")
    return structural, quality
