"""Values of the Holosoma tracking recipe.

``holosoma_tracker.config_values.recipe`` and ``holosoma_tracker.config_values.global_recipe`` build the tracker's
manager presets from them.
"""

from __future__ import annotations

TRACKED_BODIES = [
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
]
"""The bodies the reference and the robot are compared on, in the motion command's order."""

END_EFFECTOR_BODIES = ["torso_link", "left_wrist_yaw_link", "right_wrist_yaw_link"]
"""Bodies of the local end-effector point reward."""

END_EFFECTOR_OFFSETS = [[0.0, 0.0, 0.5], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
"""Body-frame offsets of the end-effector points: the torso point sits 0.5 m above the torso link, roughly at the
head."""

WRIST_BODIES = ["left_wrist_yaw_link", "right_wrist_yaw_link"]

FOOT_BODIES = ["left_ankle_roll_link", "right_ankle_roll_link"]

END_EFFECTOR_FAILURE_BODIES = [*FOOT_BODIES, *WRIST_BODIES]
"""Bodies whose height error ends an episode."""

REWARD_SIGMAS = {
    "motion_global_ref_position_error_exp": 0.3,
    "motion_global_ref_orientation_error_exp": 0.4,
    "motion_relative_body_position_error_exp": 0.3,
    "motion_relative_body_orientation_error_exp": 0.4,
    "motion_global_body_lin_vel": 1.0,
    "motion_global_body_ang_vel": 3.14,
    "motion_5point_local_ee": 0.1,
}
"""Kernel widths of the exponential tracking rewards, by reward term."""

REWARD_WEIGHTS = {
    "motion_global_ref_position_error_exp": 0.5,
    "motion_global_ref_orientation_error_exp": 0.5,
    "motion_relative_body_position_error_exp": 1.0,
    "motion_relative_body_orientation_error_exp": 1.0,
    "motion_global_body_lin_vel": 1.0,
    "motion_global_body_ang_vel": 1.0,
    "action_rate_l2": -0.1,
    "limits_dof_pos": -10.0,
    "undesired_contacts": -0.1,
    "motion_5point_local_ee": 2.0,
    "anti_shake_ang_vel": -5e-3,
    "feet_acc": -2.5e-6,
}
"""Weights of the reward terms, by reward term."""

SOFT_DOF_POS_LIMIT = 0.9
"""The joint-limit penalty starts at this fraction of each joint's range."""

DOF_POS_EXCESS_CAP = 0.5
"""Cap (rad) of each joint's excess past its soft limit in the joint-limit penalty."""

UNDESIRED_CONTACT_THRESHOLD = 1.0
"""Contact force (N) above which a penalized body counts as in contact."""

UNDESIRED_CONTACT_SUBSTEPS = 3
"""Physics substeps of the control frame the undesired-contact penalty reads."""

REFERENCE_CONTACT_MARGIN = 0.02
"""Height (m) above the clip's ground (z = 0) up to which a reference collider counts as in contact: a body's contact
is not penalized while the reference itself puts that body on the ground."""

PUSH_PARAMS = {"push_interval_s": [4.0, 6.0], "max_push_vel": [0.5, 0.5, 0.2, 0.52, 0.52, 0.78]}
"""The base velocity pushes: the range of the time between two pushes (s), and the half-ranges of the push, linear
x, y, z (m/s) then angular x, y, z (rad/s), world frame."""

MASS_SCALE_RANGE = [0.8, 1.5]
"""Range of the mass scale of the torso and the wrists (``END_EFFECTOR_BODIES``)."""

REFERENCE_PITCH_BIAS = {
    "enabled": True,
    "active_prob": 0.7,
    "initial_deg": [-2.0, 1.0],
    "target_deg": [-8.0, 3.0],
    "hold_s": [5.0, 20.0],
    "tau_s": 3.0,
}
"""The pitch bias of the reference orientation the actor observes: active in this share of episodes, starting in
``initial_deg``, moving toward targets drawn in ``target_deg`` with time constant ``tau_s`` and held ``hold_s``."""

TERMINATION_THRESHOLDS = {
    "bad_ref_pos_threshold": 0.15,
    "bad_ref_pos_threshold_low": 0.75,
    "bad_ref_ori_threshold": 0.2,
    "bad_motion_body_pos_threshold": 0.15,
    "bad_motion_body_pos_threshold_low": 0.75,
    "bad_motion_foot_pos_threshold": 0.2,
    "ref_root_height_threshold": 0.5,
}
"""Tracking-failure thresholds: anchor height error (m), squared anchor orientation error, end-effector height error
(m) and foot position error (m); the ``_low`` height thresholds apply while the running reference anchor height is
below ``ref_root_height_threshold`` (m)."""

FAILURE_RATE_MAX_OVER_MEAN = 200.0
"""The failure-adaptive sampler caps each bin's failure rate at this multiple of the mean rate."""

__all__ = [
    "DOF_POS_EXCESS_CAP",
    "END_EFFECTOR_BODIES",
    "END_EFFECTOR_FAILURE_BODIES",
    "END_EFFECTOR_OFFSETS",
    "FAILURE_RATE_MAX_OVER_MEAN",
    "FOOT_BODIES",
    "MASS_SCALE_RANGE",
    "PUSH_PARAMS",
    "REFERENCE_CONTACT_MARGIN",
    "REFERENCE_PITCH_BIAS",
    "REWARD_SIGMAS",
    "REWARD_WEIGHTS",
    "SOFT_DOF_POS_LIMIT",
    "TERMINATION_THRESHOLDS",
    "TRACKED_BODIES",
    "UNDESIRED_CONTACT_SUBSTEPS",
    "UNDESIRED_CONTACT_THRESHOLD",
    "WRIST_BODIES",
]
