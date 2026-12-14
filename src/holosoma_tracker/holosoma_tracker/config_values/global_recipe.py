"""Holosoma-Global: what it changes in the Holosoma tracking recipe (``recipe.py``).

``exp:holosoma-global`` is the recipe's experiment with every manager below replacing the recipe's; it keeps the
recipe's terrain (with the height scanner) and curriculum, and takes its pushes, velocity and action-rate reward terms,
tracked bodies, end-effector points, wrists and initial-pose noise from the recipe.

- Simulator: the core IsaacSim with every environment placed at its terrain tile's origin
  (``holosoma_tracker.simulator.terrain_origins``).
- Plant and action: the Model 15 plant (``robot.py``) with the joint action term computing the PD torques (explicit
  torque) from the Model 15 gains, its per-joint action scales and action clip.
- Observation: the actor reads ``actor_obs`` (nine 50 Hz frames, 96-D each) followed by ``actor_targets``: reference
  joints (290), root position delta (15), root rotation (30), key-point poses (270) and masks (30) and the
  tracking-mode bits (2), a 1501-D input. The network sub-samples the history to 25 Hz.
- Reward: every tracking term in the world frame (root drift is penalized), with body terms re-anchored on the robot
  root, a wrist emphasis, local end-effector points and a root-position term.
- Domain randomization. Startup: the core robot-state randomization of whole-body tracking and a 0.8-1.5 mass scale of
  the torso and wrists (``END_EFFECTOR_BODIES``). Every episode: pushes every 4-6 s. No action delay.
- Termination: a timeout at the end of each clip, and an early end only when a tracked body drifts more than 0.5 m
  from its reference in the world frame.
- Motion command: every clip of ``motion_dir`` with failure-adaptive resets, restarts near failures, 1.0-1.35x
  playback speed, freeze-frame augmentation and velocities recomputed from the poses; no oversampling of the corpus.
"""

from __future__ import annotations

from dataclasses import replace

from holosoma.config_types.action import ActionManagerCfg, ActionTermCfg
from holosoma.config_types.command import CommandManagerCfg, CommandTermCfg
from holosoma.config_types.observation import ObservationManagerCfg, ObsGroupCfg, ObsTermCfg
from holosoma.config_types.randomization import RandomizationManagerCfg, RandomizationTermCfg
from holosoma.config_types.reward import RewardManagerCfg, RewardTermCfg
from holosoma.config_types.termination import TerminationManagerCfg, TerminationTermCfg
from holosoma.config_values.simulator import isaacsim
from holosoma.config_values.wbt.g1.command import init_pose_config
from holosoma.config_values.wbt.g1.randomization import (
    base_reset_terms,
    base_setup_terms,
    base_step_terms,
    robot_state_dr_at_setup,
)
from holosoma.config_values.wbt.g1.reward import g1_29dof_wbt_reward
from holosoma_tracker.command.config import MOTION_COMMAND_TERM, FailureAdaptiveSamplerConfig, GlobalMotionConfig
from holosoma_tracker.config_values.recipe import (
    holosoma_local_base_reward,
    holosoma_local_terrain,
)
from holosoma_tracker.config_values.robot import (
    G1_MODEL15_ACTION_CLIP,
    G1_MODEL15_ACTION_SCALES,
    G1_MODEL15_SOFT_DOF_POS_LIMIT,
    g1_29dof_model15_controller,
)
from holosoma_tracker.config_values.tracking_recipe import (
    DOF_POS_EXCESS_CAP,
    END_EFFECTOR_BODIES,
    END_EFFECTOR_OFFSETS,
    MASS_SCALE_RANGE,
    PUSH_PARAMS,
    SOFT_DOF_POS_LIMIT,
    TRACKED_BODIES,
    WRIST_BODIES,
)

_OBS_CORE = "holosoma.managers.observation.terms.wbt"
_OBS_GLOBAL = "holosoma_tracker.terms.global_observation"
_OBS_TRACKER = "holosoma_tracker.terms.observation"
_REWARD_CORE = "holosoma.managers.reward.terms.wbt"
_REWARD_GLOBAL = "holosoma_tracker.terms.global_reward"
_DR_CORE = "holosoma.managers.randomization.terms.locomotion"
_RECIPE_REWARD = holosoma_local_base_reward.terms

holosoma_global_isaacsim = replace(isaacsim, _target_="holosoma_tracker.simulator.terrain_origins.IsaacSim")

holosoma_global_terrain = replace(
    holosoma_local_terrain, terrain_term=replace(holosoma_local_terrain.terrain_term, height_scanner=True)
)
"""The recipe's terrain, with the height scanner."""

# The Model 15 controller on the explicit-torque PD drive: actions clipped, then scaled per joint.
holosoma_global_action = ActionManagerCfg(
    terms={
        "joint_control": ActionTermCfg(
            func="holosoma.managers.action.terms.joint_control:JointPositionActionTerm",
            scale=G1_MODEL15_ACTION_SCALES,
            clip=(-G1_MODEL15_ACTION_CLIP, G1_MODEL15_ACTION_CLIP),
            controller=g1_29dof_model15_controller,
        )
    },
    record_processed_actions=True,
)

# The deploy contract's term names (``holosoma-global`` spec), in concatenation order; the mask and encoder-select terms
# read the tracking mode the key-point term draws.
_SPARSE_TERM = {"group": "actor_targets", "term": "obs1_sparse_poses"}

holosoma_global_observation = ObservationManagerCfg(
    groups={
        "actor_obs": ObsGroupCfg(
            concatenate=True,
            enable_noise=True,
            history_length=9,
            terms={
                "obs0_projected_gravity": ObsTermCfg(func=f"{_OBS_CORE}:projected_gravity", noise=0.01),
                "obs1_base_ang_vel": ObsTermCfg(func=f"{_OBS_CORE}:base_ang_vel", noise=0.2),
                "obs2_dof_pos": ObsTermCfg(func=f"{_OBS_CORE}:dof_pos", noise=0.01),
                "obs3_dof_vel": ObsTermCfg(func=f"{_OBS_CORE}:dof_vel", noise=0.5),
                "obs4_actions": ObsTermCfg(func=f"{_OBS_CORE}:actions"),
                "obs5_base_lin_vel": ObsTermCfg(func=f"{_OBS_CORE}:base_lin_vel", noise=1.0),
            },
        ),
        "actor_targets": ObsGroupCfg(
            concatenate=True,
            enable_noise=True,
            terms={
                "obs0a_dense_joints": ObsTermCfg(func=f"{_OBS_TRACKER}:motion_command_future"),
                "obs0b_dense_root_pos": ObsTermCfg(func=f"{_OBS_GLOBAL}:future_root_position_delta"),
                "obs0c_dense_root_ori": ObsTermCfg(func=f"{_OBS_GLOBAL}:future_root_orientation"),
                "obs1_sparse_poses": ObsTermCfg(func=f"{_OBS_GLOBAL}:SparseKeypointTargets"),
                "obs2_sparse_masks": ObsTermCfg(func=f"{_OBS_GLOBAL}:sparse_keypoint_masks", params=_SPARSE_TERM),
                "obs3_encoder_select": ObsTermCfg(func=f"{_OBS_GLOBAL}:tracking_mode_select", params=_SPARSE_TERM),
            },
        ),
        "critic_obs": ObsGroupCfg(
            concatenate=True,
            history_length=10,
            terms={
                "motion_command": ObsTermCfg(func=f"{_OBS_CORE}:motion_command"),
                "motion_ref_pos_b": ObsTermCfg(func=f"{_OBS_CORE}:motion_ref_pos_b", noise=0.25),
                "motion_ref_ori_b": ObsTermCfg(func=f"{_OBS_CORE}:motion_ref_ori_b", noise=0.05),
                "robot_body_pos_b": ObsTermCfg(func=f"{_OBS_CORE}:robot_body_pos_b"),
                "robot_body_ori_b": ObsTermCfg(func=f"{_OBS_CORE}:robot_body_ori_b"),
                "base_lin_vel": ObsTermCfg(func=f"{_OBS_CORE}:base_lin_vel"),
                "base_ang_vel": ObsTermCfg(func=f"{_OBS_CORE}:base_ang_vel", noise=0.2),
                "dof_pos": ObsTermCfg(func=f"{_OBS_CORE}:dof_pos", noise=0.01),
                "dof_vel": ObsTermCfg(func=f"{_OBS_CORE}:dof_vel", noise=0.5),
                "actions": ObsTermCfg(func=f"{_OBS_CORE}:actions"),
            },
        ),
    }
)

holosoma_global_reward = RewardManagerCfg(
    terms={
        # Root (anchor) pose in the world frame
        "motion_global_anchor_pos": RewardTermCfg(
            func=f"{_REWARD_CORE}:motion_global_ref_position_error_exp", params={"sigma": 0.3}, weight=1.0
        ),
        "motion_global_anchor_ori": RewardTermCfg(
            func=f"{_REWARD_CORE}:motion_global_ref_orientation_error_exp", params={"sigma": 0.4}, weight=0.5
        ),
        "motion_global_root_pos_l1": RewardTermCfg(
            func=f"{_REWARD_GLOBAL}:motion_global_ref_position_error_l1_exp", params={"sigma": 0.5}, weight=1.0
        ),
        # Tracked bodies in the world frame
        "motion_global_body_pos": RewardTermCfg(
            func=f"{_REWARD_CORE}:motion_global_body_position_error_exp", params={"sigma": 0.3}, weight=1.0
        ),
        "motion_global_body_ori": RewardTermCfg(
            func=f"{_REWARD_CORE}:motion_global_body_orientation_error_exp", params={"sigma": 0.4}, weight=1.0
        ),
        "motion_global_body_lin_vel": _RECIPE_REWARD["motion_global_body_lin_vel"],
        "motion_global_body_ang_vel": _RECIPE_REWARD["motion_global_body_ang_vel"],
        # Wrists in the world frame, and their orientation relative to the torso
        "motion_global_wrist_pos": RewardTermCfg(
            func=f"{_REWARD_CORE}:motion_global_body_position_error_exp",
            params={"sigma": 0.3, "body_names": WRIST_BODIES},
            weight=1.2,
        ),
        "motion_global_wrist_ori": RewardTermCfg(
            func=f"{_REWARD_CORE}:motion_global_body_orientation_error_exp",
            params={"sigma": 0.4, "body_names": WRIST_BODIES},
            weight=1.2,
        ),
        "motion_global_wrist_lin_vel": RewardTermCfg(
            func=f"{_REWARD_CORE}:motion_global_body_lin_vel",
            params={"sigma": 1.0, "body_names": WRIST_BODIES},
            weight=1.2,
        ),
        "motion_global_wrist_ang_vel": RewardTermCfg(
            func=f"{_REWARD_CORE}:motion_global_body_ang_vel",
            params={"sigma": 3.14, "body_names": WRIST_BODIES},
            weight=1.2,
        ),
        "motion_relative_wrist_ori": RewardTermCfg(
            func=f"{_REWARD_CORE}:motion_relative_body_orientation_error_exp",
            params={"sigma": 0.25, "body_names": WRIST_BODIES},
            weight=1.0,
        ),
        # Body shape after re-anchoring the reference on the robot root
        "motion_anchored_body_pos": RewardTermCfg(
            func=f"{_REWARD_GLOBAL}:motion_anchored_body_position_error_exp", params={"sigma": 0.05}, weight=1.0
        ),
        "motion_anchored_body_ori": RewardTermCfg(
            func=f"{_REWARD_GLOBAL}:motion_anchored_body_orientation_error_exp", params={"sigma": 0.4}, weight=1.0
        ),
        "motion_local_end_effectors": RewardTermCfg(
            func="holosoma_tracker.terms.reward:motion_local_body_position_error_exp",
            params={"sigma": 0.1, "body_names": END_EFFECTOR_BODIES, "body_offsets": END_EFFECTOR_OFFSETS},
            weight=1.0,
        ),
        # Regularization
        "alive": RewardTermCfg(func="holosoma.managers.reward.terms.locomotion:alive", weight=1.0),
        "action_rate_l2": _RECIPE_REWARD["action_rate_l2"],
        "limits_dof_pos": RewardTermCfg(
            func="holosoma.managers.reward.terms.common:limits_dof_pos",
            params={"soft_dof_pos_limit": SOFT_DOF_POS_LIMIT, "max_excess": DOF_POS_EXCESS_CAP},
            weight=-10.0,
        ),
        "undesired_contacts": g1_29dof_wbt_reward.terms["undesired_contacts"],
    },
)

holosoma_global_randomization = RandomizationManagerCfg(
    setup_terms={
        **robot_state_dr_at_setup,
        # The core push state: Holosoma-Global draws its pushes from the term sampler, unlike Holosoma-Local.
        "push_randomizer_state": RandomizationTermCfg(
            func=f"{_DR_CORE}:PushRandomizerState", params={**PUSH_PARAMS, "enabled": True}
        ),
        "setup_action_delay_buffers": base_setup_terms["setup_action_delay_buffers"],
        "randomize_mass_startup": RandomizationTermCfg(
            func=f"{_DR_CORE}:randomize_mass_startup",
            params={
                "enable_link_mass": True,
                "link_bodies": list(END_EFFECTOR_BODIES),
                "link_mass_range": MASS_SCALE_RANGE,
                "enable_base_mass": False,
                "enabled": True,
            },
        ),
    },
    reset_terms={
        "push_randomizer_state": base_reset_terms["push_randomizer_state"],
        "randomize_push_schedule": base_reset_terms["randomize_push_schedule"],
    },
    step_terms={**base_step_terms},
)

holosoma_global_termination = TerminationManagerCfg(
    terms={
        "motion_end": TerminationTermCfg(func="holosoma_tracker.terms.termination:motion_clip_ends", is_timeout=True),
        "bad_tracking": TerminationTermCfg(
            func="holosoma_tracker.terms.termination:bad_global_body_position", params={"threshold": 0.5}
        ),
    }
)

_GLOBAL_COMMAND = "holosoma_tracker.command.global_motion_command:GlobalMotionCommand"

holosoma_global_motion_config = GlobalMotionConfig(
    motion_file="",
    motion_dir="",
    body_names_to_track=TRACKED_BODIES,
    body_name_ref=["pelvis"],
    noise_to_initial_pose=replace(init_pose_config, soft_dof_pos_limit=G1_MODEL15_SOFT_DOF_POS_LIMIT),
    failure_adaptive_sampler=FailureAdaptiveSamplerConfig(),
    restart_near_failure_prob=0.5,
    restart_near_failure_backoff_frames=25,
    time_warp_range=(1.0, 1.35),
    freeze_frame_prob=0.1,
    recompute_velocities=True,
)

holosoma_global_command = CommandManagerCfg(
    setup_terms={
        MOTION_COMMAND_TERM: CommandTermCfg(
            func=_GLOBAL_COMMAND, params={"motion_config": holosoma_global_motion_config}
        )
    },
    reset_terms={MOTION_COMMAND_TERM: CommandTermCfg(func=_GLOBAL_COMMAND)},
    step_terms={MOTION_COMMAND_TERM: CommandTermCfg(func=_GLOBAL_COMMAND)},
)


__all__ = [
    "holosoma_global_action",
    "holosoma_global_command",
    "holosoma_global_isaacsim",
    "holosoma_global_motion_config",
    "holosoma_global_observation",
    "holosoma_global_randomization",
    "holosoma_global_reward",
    "holosoma_global_termination",
    "holosoma_global_terrain",
]
