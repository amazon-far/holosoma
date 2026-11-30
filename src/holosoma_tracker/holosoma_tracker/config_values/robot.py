"""Robot presets of the Holosoma trackers: the Unitree G1 Model 15 plant and its joint controllers.

Joint limits, armatures, PD gains, the action scale and clip come from ``holosoma_tracker/robots/g1_model15.yaml``;
the kinematics, inertias and collisions from ``g1/g1_29dof_with_hand.urdf`` (Isaac Sim) and ``g1/g1_29dof.xml``
(MuJoCo, no hand links). Joints and bodies are in the articulation order the trackers act and observe in, which is also
the joint order of their ONNX ``actions`` output.
"""

from __future__ import annotations

from dataclasses import replace

import torch

from holosoma.config_types.action import JointControllerCfg
from holosoma.config_values.robot import g1_29dof
from holosoma_tracker.robots import g1_model15

G1_PELVIS_HIP_ROLL_PAIRS = (("pelvis", "left_hip_roll_link"), ("pelvis", "right_hip_roll_link"))
"""Body pairs whose collision primitives interpenetrate once hip flexion passes about 83 degrees (the pelvis sphere and
each hip_roll capsule); Holosoma-Local filters them out of the robot's self-collisions."""

G1_MODEL15_DOF_NAMES = (
    "left_hip_pitch_joint",
    "right_hip_pitch_joint",
    "waist_yaw_joint",
    "left_hip_roll_joint",
    "right_hip_roll_joint",
    "waist_roll_joint",
    "left_hip_yaw_joint",
    "right_hip_yaw_joint",
    "waist_pitch_joint",
    "left_knee_joint",
    "right_knee_joint",
    "left_shoulder_pitch_joint",
    "right_shoulder_pitch_joint",
    "left_ankle_pitch_joint",
    "right_ankle_pitch_joint",
    "left_shoulder_roll_joint",
    "right_shoulder_roll_joint",
    "left_ankle_roll_joint",
    "right_ankle_roll_joint",
    "left_shoulder_yaw_joint",
    "right_shoulder_yaw_joint",
    "left_elbow_joint",
    "right_elbow_joint",
    "left_wrist_roll_joint",
    "right_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "right_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_wrist_yaw_joint",
)

G1_MODEL15_BODY_NAMES = (
    "pelvis",
    "left_hip_pitch_link",
    "right_hip_pitch_link",
    "waist_yaw_link",
    "left_hip_roll_link",
    "right_hip_roll_link",
    "waist_roll_link",
    "left_hip_yaw_link",
    "right_hip_yaw_link",
    "torso_link",
    "left_knee_link",
    "right_knee_link",
    "left_shoulder_pitch_link",
    "right_shoulder_pitch_link",
    "left_ankle_pitch_link",
    "right_ankle_pitch_link",
    "left_shoulder_roll_link",
    "right_shoulder_roll_link",
    "left_ankle_roll_link",
    "right_ankle_roll_link",
    "left_shoulder_yaw_link",
    "right_shoulder_yaw_link",
    "left_elbow_link",
    "right_elbow_link",
    "left_wrist_roll_link",
    "right_wrist_roll_link",
    "left_wrist_pitch_link",
    "right_wrist_pitch_link",
    "left_wrist_yaw_link",
    "right_wrist_yaw_link",
)

_PLANT = g1_model15.load_g1_model15()
_SIMULATION = _PLANT["simulation"]
_DOF_NAMES = list(G1_MODEL15_DOF_NAMES)
_LOWER_LIMITS, _UPPER_LIMITS = g1_model15.joint_ranges(_DOF_NAMES)


def _per_joint(key: str) -> dict[str, float]:
    return dict(zip(_DOF_NAMES, g1_model15.joint_values(key, _DOF_NAMES), strict=True))


g1_29dof_model15 = replace(
    g1_29dof,
    dof_names=_DOF_NAMES,
    body_names=list(G1_MODEL15_BODY_NAMES),
    dof_pos_limits={
        name: (lower, upper) for name, lower, upper in zip(_DOF_NAMES, _LOWER_LIMITS, _UPPER_LIMITS, strict=True)
    },
    dof_effort_limits=_per_joint("effort_limit"),
    dof_vel_limits=_per_joint("velocity_limit"),
    dof_armature=_per_joint("armature"),
    dof_joint_friction={"#all": float(_SIMULATION["joint_friction"])},
    init_state=replace(g1_29dof.init_state, position=[0.0, 0.0, 0.76]),
    asset=replace(
        g1_29dof.asset,
        urdf_file="g1/g1_29dof_with_hand.urdf",
        robot_type="g1_29dof_model15",
        enable_self_collisions=True,
    ),
    # A sim2sim bridge presents the motors as the robot's SDK does: the G1 29-DoF motor model in its motor order
    # (core g1_29dof's DOF order), not the articulation order above.
    bridge=replace(g1_29dof.bridge, sdk_robot_type="g1_29dof", controlled_dof_names=tuple(g1_29dof.dof_names)),
    # The URDF has no foot contact-point bodies: the foot height is the ankle roll links'.
    body_tags={**g1_29dof.body_tags, "#feet_height": {"left_ankle_roll_link", "right_ankle_roll_link"}},
)


def _action_scales() -> tuple[float, ...]:
    """``action_scale_factor * effort_limit / kp`` per joint, evaluated as the recipe's action scales: the scalar
    product, then the division by the float32 gain."""
    factor = float(_PLANT["gain_convention"]["action_scale_factor"])
    efforts, gains = g1_model15.joint_values("effort_limit", _DOF_NAMES), g1_model15.joint_values("kp", _DOF_NAMES)
    return tuple(
        float(factor * effort / torch.tensor(gain, dtype=torch.float32))
        for effort, gain in zip(efforts, gains, strict=True)
    )


G1_MODEL15_ACTION_SCALES = _action_scales()
"""Per-joint action scales (rad per unit action) in ``G1_MODEL15_DOF_NAMES`` order."""

G1_MODEL15_ACTION_CLIP = float(_SIMULATION["action_clip"])
"""Actions are clipped to ``[-G1_MODEL15_ACTION_CLIP, G1_MODEL15_ACTION_CLIP]`` before scaling."""

G1_MODEL15_SOFT_DOF_POS_LIMIT = float(_SIMULATION["soft_dof_pos_limit_train"])
"""Fraction of each joint's range the reset pose is clipped to in training."""

# The joint controller of the Model 15 plant: the PD gains of g1_model15.yaml and torques clipped to the effort limits.
# Holosoma-Local runs it as the simulator's native PD drive.
g1_29dof_model15_controller = JointControllerCfg(
    control_type="P",
    stiffness=_per_joint("kp"),
    damping=_per_joint("kd"),
    clip_torques=True,
    control_mode="implicit_position_target",
)

# Holosoma-Global runs the same controller on the explicit-torque PD drive.
g1_29dof_model15_explicit_controller = replace(g1_29dof_model15_controller, control_mode="explicit_torque")

G1_LOCAL_MASS_BODIES = [
    "pelvis",
    "left_hip_yaw_link",
    "left_hip_roll_link",
    "left_hip_pitch_link",
    "left_knee_link",
    "right_hip_yaw_link",
    "right_hip_roll_link",
    "right_hip_pitch_link",
    "right_knee_link",
]
"""Bodies whose masses Holosoma-Local's mass randomization scales with its default range."""

G1_GLOBAL_MASS_BODIES = ["torso_link", "left_wrist_yaw_link", "right_wrist_yaw_link"]
"""Bodies whose masses Holosoma-Global's mass randomization scales."""

__all__ = [
    "G1_GLOBAL_MASS_BODIES",
    "G1_LOCAL_MASS_BODIES",
    "G1_MODEL15_ACTION_CLIP",
    "G1_MODEL15_ACTION_SCALES",
    "G1_MODEL15_BODY_NAMES",
    "G1_MODEL15_DOF_NAMES",
    "G1_MODEL15_SOFT_DOF_POS_LIMIT",
    "G1_PELVIS_HIP_ROLL_PAIRS",
    "g1_29dof_model15",
    "g1_29dof_model15_controller",
    "g1_29dof_model15_explicit_controller",
]
