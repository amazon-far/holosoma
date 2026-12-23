"""The Holosoma tracking recipe: the parts every Holosoma tracker preset shares, and the experiment they make.

- Plant: the G1 Model 15 (``robot.py``, ``robots/g1_model15.yaml``) on the position-target PD drive.
- Terrain: 1-5 mm rough terrain on 20 x 20 tiles.
- Simulator: IsaacSim at 200 Hz physics and 50 Hz control, environments at the terrain origins, center-of-mass body
  velocities, the pelvis / hip_roll self-collision pairs filtered (``holosoma_tracker.simulator.filtered_pairs``).
- Observation: ``actor_obs`` (nine 50 Hz proprioception frames) then ``actor_targets``, terms in sorted name order:
  the deployed 2267-D layout. ``obs08`` to ``obs15`` are reserved inputs the actor does not read (zeros and a
  constant full-body selector), kept for the deploy contract.
- Reward: anchor, body and velocity tracking, local end effectors and regularizers; an undesired contact does not count
  where the reference itself puts that body on the ground (``ReferenceAwareUndesiredContacts``).
- Domain randomization: contact materials, base COM offset, joint position bias, torso / wrist mass; pushes every
  4-6 s; the observed reference pitch bias.
- Termination: tracking failure (relaxed while the reference is low) and the end of the clip.
- Motion command: a per-rank pool from the failure-adaptive corpus sampler, rolled over during training, with
  upper-body replacement and freeze-frame augmentation; low-posture and reach clips drawn 10 times as often
  (``oversample_spec``, a spec of the released corpus catalog; for another corpus set it to ``''`` or to a spec of
  that corpus). The corpus is ``...motion_config.motion_dir`` (50 Hz Holosoma motion NPZs).

``tracking_experiment`` combines these with a learner; the ``*_base`` presets drop the three low-posture parts.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from holosoma.config_types.action import ActionManagerCfg, ActionTermCfg
from holosoma.config_types.algo import AlgoConfig
from holosoma.config_types.command import CommandManagerCfg, CommandTermCfg
from holosoma.config_types.experiment import ExperimentConfig, NightlyConfig, TrainingConfig
from holosoma.config_types.observation import ObservationManagerCfg, ObsGroupCfg, ObsTermCfg
from holosoma.config_types.randomization import RandomizationManagerCfg, RandomizationTermCfg
from holosoma.config_types.reward import RewardManagerCfg, RewardTermCfg
from holosoma.config_types.termination import TerminationManagerCfg, TerminationTermCfg
from holosoma.config_types.terrain import MeshType
from holosoma.config_values.simulator import isaacsim
from holosoma.config_values.terrain import terrain_locomotion_plane
from holosoma.config_values.wbt.g1.command import init_pose_config
from holosoma.config_values.wbt.g1.curriculum import g1_29dof_wbt_curriculum
from holosoma_tracker.command.config import MOTION_COMMAND_TERM, TrackerMotionConfig, TrackerMotionConfigBase
from holosoma_tracker.config_values.robot import (
    G1_LOCAL_MASS_BODIES,
    G1_MODEL15_ACTION_CLIP,
    G1_MODEL15_ACTION_SCALES,
    G1_MODEL15_SOFT_DOF_POS_LIMIT,
    g1_29dof_model15,
    g1_29dof_model15_controller,
)
from holosoma_tracker.config_values.tracking_recipe import (
    DOF_POS_EXCESS_CAP,
    END_EFFECTOR_BODIES,
    END_EFFECTOR_FAILURE_BODIES,
    END_EFFECTOR_OFFSETS,
    FOOT_BODIES,
    MASS_SCALE_RANGE,
    PUSH_PARAMS,
    REFERENCE_CONTACT_MARGIN,
    REFERENCE_PITCH_BIAS,
    REWARD_SIGMAS,
    REWARD_WEIGHTS,
    SOFT_DOF_POS_LIMIT,
    TERMINATION_THRESHOLDS,
    TRACKED_BODIES,
    UNDESIRED_CONTACT_SUBSTEPS,
    UNDESIRED_CONTACT_THRESHOLD,
    WRIST_BODIES,
)
from holosoma_tracker.robots.urdf import G1_WITH_HAND_PATH

_OBS_CORE = "holosoma.managers.observation.terms.wbt"
_ACTION_CORE = "holosoma.managers.action.terms.joint_control"
_OBS_TRACKER = "holosoma_tracker.terms.observation"
_REWARD_CORE = "holosoma.managers.reward.terms.wbt"
_REWARD_TRACKER = "holosoma_tracker.terms.reward"
_DR_CORE = "holosoma.managers.randomization.terms.locomotion"
_DR_TRACKER = "holosoma_tracker.terms.randomization"

# Joint position targets for the native PD drive of the Model 15 plant: actions clipped, then scaled per joint.
holosoma_local_action = ActionManagerCfg(
    terms={
        "joint_control": ActionTermCfg(
            func=f"{_ACTION_CORE}:JointPositionTargetActionTerm",
            scale=G1_MODEL15_ACTION_SCALES,
            clip=(-G1_MODEL15_ACTION_CLIP, G1_MODEL15_ACTION_CLIP),
            controller=g1_29dof_model15_controller,
        )
    },
    record_processed_actions=True,
)

holosoma_local_termination = TerminationManagerCfg(
    terms={
        "motion_end": TerminationTermCfg(
            func="holosoma_tracker.terms.termination:motion_ends_per_clip", is_timeout=True
        ),
        "bad_tracking": TerminationTermCfg(
            func="holosoma_tracker.terms.termination:BadTrackingLowPose",
            params={
                **TERMINATION_THRESHOLDS,
                "body_names_to_track": TRACKED_BODIES,
                "bad_motion_body_pos_body_names": END_EFFECTOR_FAILURE_BODIES,
                "bad_motion_foot_pos_body_names": FOOT_BODIES,
                "bad_object_pos_threshold": 0.25,
                "bad_object_ori_threshold": 0.8,
            },
        ),
    }
)

holosoma_local_terrain = replace(
    terrain_locomotion_plane,
    terrain_term=replace(
        terrain_locomotion_plane.terrain_term,
        height_scanner=False,  # no term reads it
        func="holosoma_tracker.terms.terrain:RoughTerrainLocomotion",
        mesh_type=MeshType.TRIMESH,
        horizontal_scale=0.1,
        vertical_scale=0.005,
        border_size=20,
        terrain_length=8.0,
        terrain_width=8.0,
        num_rows=20,
        num_cols=20,
        terrain_config={"boxes": 0.3, "random_rough": 0.05},
        platform_size=2.0,
        amplitude_range=[0.001, 0.005],
        slope_treshold=0.75,
    ),
)

holosoma_local_robot = replace(g1_29dof_model15, asset=replace(g1_29dof_model15.asset, urdf_file=G1_WITH_HAND_PATH))
"""The Model 15 G1 with its fixed links that have mass kept as bodies (the URDF's ``dont_collapse`` joints): the 51
bodies the checkpoints trained on."""

holosoma_local_base_isaacsim = replace(
    isaacsim,
    _target_="holosoma_tracker.simulator.isaacsim.IsaacSim",
    config=replace(isaacsim.config, sim=replace(isaacsim.config.sim, max_episode_length_s=10.0)),
)

holosoma_local_isaacsim = replace(
    holosoma_local_base_isaacsim, _target_="holosoma_tracker.simulator.filtered_pairs.IsaacSim"
)

RESERVED_TARGET_DIMS = {
    "obs08_teleop_lower_body_future": 240,
    "obs09_teleop_tracker_positions": 9,
    "obs10_teleop_tracker_quaternions": 12,
    "obs11_teleop_anchor_rotation": 6,
    "obs12_smpl_joints_local_future": 720,
    "obs13_smpl_root_rotation_future": 60,
    "obs14_smpl_wrist_joint_positions_future": 60,
}
RESERVED_TARGET_NOISE = {
    "obs11_teleop_anchor_rotation": 0.05,
    "obs12_smpl_joints_local_future": 0.05,
    "obs13_smpl_root_rotation_future": 0.05,
}
"""Observation noise of these reserved inputs: the actor does not read them, but their noise draws advance the random
stream the rest of the frame draws from."""
FULL_BODY_SELECTOR = [1.0, 0.0, 0.0]

_actor_obs_terms = {
    "obs0_projected_gravity": ObsTermCfg(func=f"{_OBS_CORE}:projected_gravity", noise=0.05),
    "obs1_base_ang_vel": ObsTermCfg(func=f"{_OBS_CORE}:base_ang_vel", noise=0.2),
    "obs2_dof_pos": ObsTermCfg(func=f"{_OBS_CORE}:dof_pos", noise=0.01),
    "obs3_dof_vel": ObsTermCfg(func=f"{_OBS_CORE}:dof_vel", noise=0.5),
    "obs4_actions": ObsTermCfg(func=f"{_OBS_CORE}:actions", noise=0.0),
}
_actor_target_terms = {
    "obs05_motion_joint_pos_future": ObsTermCfg(func=f"{_OBS_TRACKER}:motion_joint_pos_future"),
    "obs06_motion_joint_vel_future": ObsTermCfg(func=f"{_OBS_TRACKER}:motion_joint_vel_future"),
    "obs07_motion_future_ref_ori_b": ObsTermCfg(func=f"{_OBS_TRACKER}:motion_future_ref_ori_b", noise=0.05),
    **{
        name: ObsTermCfg(
            func=f"{_OBS_TRACKER}:reserved_zeros", params={"dim": dim}, noise=RESERVED_TARGET_NOISE.get(name, 0.0)
        )
        for name, dim in RESERVED_TARGET_DIMS.items()
    },
    "obs15_encoder_index": ObsTermCfg(func=f"{_OBS_TRACKER}:constant", params={"value": FULL_BODY_SELECTOR}),
}
_critic_obs_terms = {
    "obs0_motion_command_future": ObsTermCfg(func=f"{_OBS_TRACKER}:motion_command_future"),
    "obs1_motion_ref_pos_b": ObsTermCfg(func=f"{_OBS_CORE}:motion_ref_pos_b"),
    "obs2_motion_ref_ori_b": ObsTermCfg(func=f"{_OBS_CORE}:motion_ref_ori_b"),
    "obs3_robot_body_pos_b": ObsTermCfg(func=f"{_OBS_CORE}:robot_body_pos_b"),
    "obs4_robot_body_ori_b": ObsTermCfg(func=f"{_OBS_CORE}:robot_body_ori_b"),
}
_critic_history_terms = {
    "obs0_base_lin_vel": ObsTermCfg(func=f"{_OBS_CORE}:base_lin_vel"),
    "obs1_base_ang_vel": ObsTermCfg(func=f"{_OBS_CORE}:base_ang_vel"),
    "obs2_dof_pos": ObsTermCfg(func=f"{_OBS_CORE}:dof_pos"),
    "obs3_dof_vel": ObsTermCfg(func=f"{_OBS_CORE}:dof_vel"),
    "obs4_actions": ObsTermCfg(func=f"{_OBS_CORE}:actions"),
}

holosoma_local_observation = ObservationManagerCfg(
    groups={
        "actor_obs": ObsGroupCfg(
            terms=_actor_obs_terms, enable_noise=True, history_length=9, history_initialization="repeat_first_valid_obs"
        ),
        "actor_targets": ObsGroupCfg(terms=_actor_target_terms, enable_noise=True, history_length=1),
        "critic_obs": ObsGroupCfg(terms=_critic_obs_terms, enable_noise=False, history_length=1),
        "critic_history": ObsGroupCfg(
            terms=_critic_history_terms,
            enable_noise=False,
            history_length=10,
            history_initialization="repeat_first_valid_obs",
        ),
    },
    clip_observations=100.0,
)

# Every body but the feet, wrists and elbows; contacts on these are penalized.
UNDESIRED_CONTACT_BODIES_REGEX = (
    "^(?!left_foot_contact_point$)(?!right_foot_contact_point$)"
    "(?!left_ankle_roll_link$)(?!right_ankle_roll_link$)"
    "(?!left_wrist_yaw_link$)(?!right_wrist_yaw_link$)"
    "(?!left_elbow_link$)(?!right_elbow_link$).+$"
)


def _reward(name: str, func: str, **params: Any) -> RewardTermCfg:
    """Reward term ``name`` with the recipe's weight, and its kernel width for the exponential tracking terms."""
    sigma = {"sigma": REWARD_SIGMAS[name]} if name in REWARD_SIGMAS else {}
    return RewardTermCfg(func=func, params={**sigma, **params}, weight=REWARD_WEIGHTS[name])


holosoma_local_base_reward = RewardManagerCfg(
    terms={
        name: _reward(name, f"{_REWARD_CORE}:{name}")
        for name in (
            "motion_global_ref_position_error_exp",
            "motion_global_ref_orientation_error_exp",
            "motion_relative_body_position_error_exp",
            "motion_relative_body_orientation_error_exp",
            "motion_global_body_lin_vel",
            "motion_global_body_ang_vel",
        )
    }
    | {
        "action_rate_l2": _reward("action_rate_l2", f"{_REWARD_CORE}:penalty_action_rate"),
        "limits_dof_pos": _reward(
            "limits_dof_pos",
            "holosoma.managers.reward.terms.common:limits_dof_pos",
            soft_dof_pos_limit=SOFT_DOF_POS_LIMIT,
            max_excess=DOF_POS_EXCESS_CAP,
        ),
        "undesired_contacts": _reward(
            "undesired_contacts",
            f"{_REWARD_TRACKER}:UndesiredContactsRecentSubsteps",
            threshold=UNDESIRED_CONTACT_THRESHOLD,
            undesired_contacts_body_names=UNDESIRED_CONTACT_BODIES_REGEX,
            substeps=UNDESIRED_CONTACT_SUBSTEPS,
        ),
        "motion_5point_local_ee": _reward(
            "motion_5point_local_ee",
            f"{_REWARD_TRACKER}:motion_local_body_position_error_exp",
            body_names=END_EFFECTOR_BODIES,
            body_offsets=END_EFFECTOR_OFFSETS,
        ),
        # Bounded so one exploded simulator state cannot dominate the returns; normal motion stays far below.
        "anti_shake_ang_vel": _reward(
            "anti_shake_ang_vel",
            f"{_REWARD_TRACKER}:anti_shake_ang_vel_l2",
            body_names=WRIST_BODIES,
            threshold=1.5,
            max_excess=20.0,
            reduction="mean",
        ),
        "feet_acc": _reward("feet_acc", f"{_REWARD_TRACKER}:penalty_joint_acc_ankles", max_abs_acceleration=10000.0),
    },
)

_undesired_contacts = holosoma_local_base_reward.terms["undesired_contacts"]
holosoma_local_reward = replace(
    holosoma_local_base_reward,
    terms={
        **holosoma_local_base_reward.terms,
        "undesired_contacts": replace(
            _undesired_contacts,
            func=f"{_REWARD_TRACKER}:ReferenceAwareUndesiredContacts",
            params={**_undesired_contacts.params, "reference_contact_margin": REFERENCE_CONTACT_MARGIN},
        ),
    },
)

_push_state = RandomizationTermCfg(func=f"{_DR_TRACKER}:GlobalStreamPushRandomizerState")
_reference_pitch_bias = RandomizationTermCfg(func=f"{_DR_TRACKER}:ReferencePitchBias", params=REFERENCE_PITCH_BIAS)

holosoma_local_randomization = RandomizationManagerCfg(
    setup_terms={
        "randomize_robot_rigid_body_material_startup": RandomizationTermCfg(
            func=f"{_DR_TRACKER}:randomize_material_buckets_startup",
            params={
                "static_friction_range": [0.3, 1.6],
                "dynamic_friction_range": [0.3, 1.2],
                "restitution_range": [0.0, 0.5],
                "num_buckets": 64,
            },
        ),
        "randomize_base_com_startup": RandomizationTermCfg(
            func=f"{_DR_CORE}:randomize_base_com_startup",
            params={"base_com_range": {"x": [-0.025, 0.025], "y": [-0.05, 0.05], "z": [-0.05, 0.05]}, "enabled": True},
        ),
        "setup_dof_pos_bias": RandomizationTermCfg(
            func=f"{_DR_CORE}:setup_dof_pos_bias", params={"dof_pos_bias_range": [-0.01, 0.01], "enabled": True}
        ),
        "push_randomizer_state": RandomizationTermCfg(
            func=f"{_DR_TRACKER}:GlobalStreamPushRandomizerState",
            params={**PUSH_PARAMS, "enabled": True},
        ),
        # The action term reads the delay buffers even with delay off.
        "setup_action_delay_buffers": RandomizationTermCfg(
            func=f"{_DR_CORE}:setup_action_delay_buffers", params={"ctrl_delay_step_range": [0, 1], "enabled": False}
        ),
        "randomize_mass_startup": RandomizationTermCfg(
            func=f"{_DR_TRACKER}:randomize_mass_split_startup",
            params={
                "enable_link_mass": True,
                "link_bodies": list(G1_LOCAL_MASS_BODIES),
                "link_mass_range": [1.0, 1.0],
                "link_mass_ranges_by_body": dict.fromkeys(END_EFFECTOR_BODIES, MASS_SCALE_RANGE),
                "enable_base_mass": False,
                "added_mass_range": [0.0, 0.0],
                "enabled": True,
            },
        ),
        "ref_pitch_bias": _reference_pitch_bias,
    },
    episode_start_terms={
        "push_randomizer_state": _push_state,
        "randomize_push_schedule": RandomizationTermCfg(func=f"{_DR_CORE}:randomize_push_schedule"),
        "ref_pitch_bias": _reference_pitch_bias,
    },
    step_terms={
        "push_randomizer_state": _push_state,
        "apply_pushes": RandomizationTermCfg(func=f"{_DR_CORE}:apply_pushes"),
        "ref_pitch_bias": _reference_pitch_bias,
    },
)

_COMMAND = "holosoma_tracker.command.motion_command:TrackerMotionCommand"

holosoma_local_base_motion_config = TrackerMotionConfig(
    motion_file="",
    motion_dir="",
    body_names_to_track=TRACKED_BODIES,
    body_name_ref=["pelvis"],
    hold_clip_ends=True,
    noise_to_initial_pose=replace(init_pose_config, soft_dof_pos_limit=G1_MODEL15_SOFT_DOF_POS_LIMIT),
    freeze_frame_aug_prob=0.1,
    freeze_frame_loader_workers=32,
    upper_body_replacement_prob=0.25,
)

holosoma_local_motion_config = replace(holosoma_local_base_motion_config, oversample_spec="low_posture_oversample.json")


def motion_command_manager(motion_config: TrackerMotionConfigBase, command: str = _COMMAND) -> CommandManagerCfg:
    """The command manager running the motion command ``command`` with ``motion_config`` in every stage."""
    return CommandManagerCfg(
        setup_terms={MOTION_COMMAND_TERM: CommandTermCfg(func=command, params={"motion_config": motion_config})},
        episode_start_terms={MOTION_COMMAND_TERM: CommandTermCfg(func=command)},
        step_terms={MOTION_COMMAND_TERM: CommandTermCfg(func=command)},
    )


holosoma_local_base_command = motion_command_manager(holosoma_local_base_motion_config)
holosoma_local_command = motion_command_manager(holosoma_local_motion_config)


def tracking_experiment(name: str, algo: AlgoConfig, *, num_envs: int = 4096) -> ExperimentConfig:
    """The Holosoma tracking recipe trained by ``algo``: run name ``name``, ``num_envs`` environments per GPU."""
    return ExperimentConfig(
        env_class="holosoma_tracker.envs.tracker_manager.TrackerManager",
        training=TrainingConfig(
            project="holosoma-tracker",
            name=name,
            num_envs=num_envs,
            seed=0,
            dr_seed_per_rank=True,
        ),
        algo=algo,
        simulator=holosoma_local_isaacsim,
        robot=holosoma_local_robot,
        terrain=holosoma_local_terrain,
        observation=holosoma_local_observation,
        action=holosoma_local_action,
        termination=holosoma_local_termination,
        randomization=holosoma_local_randomization,
        command=holosoma_local_command,
        curriculum=g1_29dof_wbt_curriculum,
        reward=holosoma_local_reward,
        nightly=NightlyConfig(
            iterations=8000,
            metrics={
                "Episode/rew_motion_global_ref_position_error_exp": [0.3, "inf"],
                "Episode/rew_motion_global_ref_orientation_error_exp": [0.4, "inf"],
                "Episode/rew_motion_relative_body_position_error_exp": [0.85, "inf"],
                "Episode/rew_motion_relative_body_orientation_error_exp": [0.7, "inf"],
                "Episode/rew_motion_global_body_lin_vel": [0.60, "inf"],
                "Episode/rew_motion_global_body_ang_vel": [0.45, "inf"],
            },
        ),
    )


def as_base_recipe(experiment: ExperimentConfig, name: str) -> ExperimentConfig:
    """``experiment`` without the recipe's three low-posture parts (the ``*_base`` presets), as run ``name``."""
    return replace(
        experiment,
        training=replace(experiment.training, name=name),
        simulator=holosoma_local_base_isaacsim,
        command=holosoma_local_base_command,
        reward=holosoma_local_base_reward,
    )


__all__ = [
    "FULL_BODY_SELECTOR",
    "RESERVED_TARGET_DIMS",
    "RESERVED_TARGET_NOISE",
    "UNDESIRED_CONTACT_BODIES_REGEX",
    "holosoma_local_action",
    "holosoma_local_base_command",
    "holosoma_local_base_isaacsim",
    "holosoma_local_base_motion_config",
    "holosoma_local_base_reward",
    "holosoma_local_command",
    "holosoma_local_isaacsim",
    "holosoma_local_motion_config",
    "holosoma_local_observation",
    "holosoma_local_randomization",
    "holosoma_local_reward",
    "holosoma_local_robot",
    "holosoma_local_termination",
    "holosoma_local_terrain",
    "motion_command_manager",
    "tracking_experiment",
]
