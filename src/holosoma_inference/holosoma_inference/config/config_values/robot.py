"""Default robot configurations for holosoma_inference.

This module provides pre-configured robot hardware and control parameters
for different robot types.
"""

from __future__ import annotations

from holosoma_inference.config.config_types.robot import RobotConfig
from holosoma_inference.utils.config_registry import (
    ConfigRegistry,
    deprecated_defaults_alias,
    deprecated_get_defaults,
)

ROBOT_REGISTRY = ConfigRegistry(RobotConfig, group="holosoma.config.robot")

# =============================================================================
# G1 Robot Config
# =============================================================================

# fmt: off

# G1 29-DOF per-joint action scales for BeyondMimic-style scaling (0.25 * effort / p_gain).
# Used for ONNX exports whose metadata has no action scale vector.
G1_29DOF_PER_JOINT_ACTION_SCALE = (
    0.547546465219,
    0.350661466378,
    0.547546465219,
    0.350661466378,
    0.438577313919,
    0.438577313919,
    0.547546465219,
    0.350661466378,
    0.547546465219,
    0.350661466378,
    0.438577313919,
    0.438577313919,
    0.547546465219,
    0.438577313919,
    0.438577313919,
    0.438577313919,
    0.438577313919,
    0.438577313919,
    0.438577313919,
    0.438577313919,
    0.074500870329,
    0.074500870329,
    0.438577313919,
    0.438577313919,
    0.438577313919,
    0.438577313919,
    0.438577313919,
    0.074500870329,
    0.074500870329,
)

_G1_29DOF_DEFAULT_ANGLES = (
    -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,  # left leg
    -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,  # right leg
    0.0, 0.0, 0.0,  # waist
    0.2, 0.2, 0.0, 0.6, 0.0, 0.0, 0.0,  # left arm
    0.2, -0.2, 0.0, 0.6, 0.0, 0.0, 0.0,  # right arm
)

g1_29dof = RobotConfig(
    # Identity
    robot_type="g1_29dof",
    robot="g1",

    # SDK Configuration
    sdk_type="unitree",
    motor_type="serial",
    message_type="HG",

    # Dimensions
    num_motors=29,
    num_joints=29,

    # Default Positions
    default_dof_angles=_G1_29DOF_DEFAULT_ANGLES,
    default_motor_angles=_G1_29DOF_DEFAULT_ANGLES,

    # Mappings
    motor2joint=tuple(range(29)),  # Identity mapping
    joint2motor=tuple(range(29)),  # Identity mapping
    dof_names=(
        "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
        "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
        "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
        "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
        "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
        "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
        "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
        "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
        "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
    ),

    weak_motor_joint_index={
        "left_hip_yaw_joint": 0, "left_hip_roll_joint": 1, "left_hip_pitch_joint": 2,
        "left_knee_joint": 3, "left_ankle_pitch_joint": 4, "left_ankle_roll_joint": 5,
        "right_hip_yaw_joint": 6, "right_hip_roll_joint": 7, "right_hip_pitch_joint": 8,
        "right_knee_joint": 9, "right_ankle_pitch_joint": 10, "right_ankle_roll_joint": 11,
        "waist_yaw_joint": 12, "waist_roll_joint": 13, "waist_pitch_joint": 14,
        "left_shoulder_pitch_joint": 15, "left_shoulder_roll_joint": 16,
        "left_shoulder_yaw_joint": 17, "left_elbow_joint": 18,
        "left_wrist_roll_joint": 19, "left_wrist_pitch_joint": 20, "left_wrist_yaw_joint": 21,
        "right_shoulder_pitch_joint": 22, "right_shoulder_roll_joint": 23,
        "right_shoulder_yaw_joint": 24, "right_elbow_joint": 25,
        "right_wrist_roll_joint": 26, "right_wrist_pitch_joint": 27, "right_wrist_yaw_joint": 28,
    },
    motion={"body_name_ref": ["torso_link"]},
    default_per_joint_action_scale=G1_29DOF_PER_JOINT_ACTION_SCALE,
)


# =============================================================================
# T1 Robot Config
# =============================================================================

_T1_29DOF_DEFAULT_ANGLES = (
    0.0, 0.0,  # head (yaw, pitch)
    0.2, -1.35, 0.0, -0.5, 0.0, 0.0, 0.0,  # left arm
    0.2, 1.35, 0.0, 0.5, 0.0, 0.0, 0.0,  # right arm
    0.0,  # waist
    -0.2, 0.0, 0.0, 0.4, -0.25, 0.0,  # left leg
    -0.2, 0.0, 0.0, 0.4, -0.25, 0.0,  # right leg
)

t1_29dof = RobotConfig(
    # Identity
    robot_type="t1_29dof",
    robot="t1",

    # SDK Configuration
    sdk_type="booster",  # T1 uses booster SDK
    motor_type="serial",
    message_type="HG",  # Using default

    # Dimensions
    num_motors=29,
    num_joints=29,

    # Default Positions
    default_dof_angles=_T1_29DOF_DEFAULT_ANGLES,
    default_motor_angles=_T1_29DOF_DEFAULT_ANGLES,

    # Mappings
    motor2joint=tuple(range(29)),  # Identity mapping
    joint2motor=tuple(range(29)),  # Identity mapping
    dof_names=(
        "AAHead_yaw", "Head_pitch",
        "Left_Shoulder_Pitch", "Left_Shoulder_Roll", "Left_Elbow_Pitch", "Left_Elbow_Yaw",
        "Left_Wrist_Pitch", "Left_Wrist_Yaw", "Left_Hand_Roll",
        "Right_Shoulder_Pitch", "Right_Shoulder_Roll", "Right_Elbow_Pitch", "Right_Elbow_Yaw",
        "Right_Wrist_Pitch", "Right_Wrist_Yaw", "Right_Hand_Roll",
        "Waist",
        "Left_Hip_Pitch", "Left_Hip_Roll", "Left_Hip_Yaw",
        "Left_Knee_Pitch", "Left_Ankle_Pitch", "Left_Ankle_Roll",
        "Right_Hip_Pitch", "Right_Hip_Roll", "Right_Hip_Yaw",
        "Right_Knee_Pitch", "Right_Ankle_Pitch", "Right_Ankle_Roll",
    ),

    # Set unitree-specific values to `None`
    weak_motor_joint_index=None,
    motion=None,
)


# =============================================================================
# Default Configurations Dictionary
# =============================================================================

# Register core presets. Keys use hyphen-case naming convention for CLI compatibility.
ROBOT_REGISTRY.add("g1-29dof", g1_29dof)
ROBOT_REGISTRY.add("t1-29dof", t1_29dof)

__getattr__ = deprecated_defaults_alias(__name__, ROBOT_REGISTRY)
get_defaults = deprecated_get_defaults(__name__, ROBOT_REGISTRY)
