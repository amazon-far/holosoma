"""Holosoma-Global with Super Odometry: what the second training stage changes in ``exp:holosoma-global``.

``exp:holosoma-global-superodom`` warm-starts from a checkpoint of ``exp:holosoma-global`` that
``holosoma-tracker-expand-pose-validity`` gave the pose-validity input, and trains the same recipe against an onboard
odometry. Everything not listed here, the Model 15 plant included, is ``exp:holosoma-global``'s.

- Observation: the pose-validity flag (a 1502-D actor input); the root position delta, root rotation, key-point poses
  and base linear velocity are read through the odometry (``holosoma_tracker.terms.global_odometry``).
- Domain randomization: ``OdometryCorruption`` (``holosoma_tracker.terms.odometry``) with the measured lidar-inertial
  error process, cross-faded in over 500 iterations from the per-episode bias model, and pose-dropout windows (the
  world pose zeroed or replaced by a drifting belief, validity 0; about half of the samples).
- Reward: the local end-effector points at weight 2.0.
- PPO: actor learning rate 6e-6 (adaptive, bounds 3e-6 and 6e-5), critic learning rate 3e-5
  (fixed), KL target 9e-4.
"""

from __future__ import annotations

from dataclasses import replace

from holosoma.config_types.observation import ObservationManagerCfg, ObsTermCfg
from holosoma.config_types.randomization import RandomizationManagerCfg, RandomizationTermCfg
from holosoma.config_types.reward import RewardManagerCfg
from holosoma_tracker.config_values.algo import holosoma_global_ppo
from holosoma_tracker.config_values.global_recipe import (
    holosoma_global_observation,
    holosoma_global_randomization,
    holosoma_global_reward,
)
from holosoma_tracker.terms.odometry_config import MEASURED_ODOMETRY_ERROR, OdometryCrossfade, PoseDropoutModel

_ODOMETRY = "holosoma_tracker.terms.global_odometry"
_ODOMETRY_CORRUPTION = "holosoma_tracker.terms.odometry:OdometryCorruption"
_groups = holosoma_global_observation.groups

holosoma_global_superodom_observation = ObservationManagerCfg(
    groups={
        "actor_obs": replace(
            _groups["actor_obs"],
            terms={
                **_groups["actor_obs"].terms,
                "obs5_base_lin_vel": ObsTermCfg(func=f"{_ODOMETRY}:OdometryBaseLinVel"),
            },
        ),
        "actor_targets": replace(
            _groups["actor_targets"],
            terms={
                **_groups["actor_targets"].terms,
                "obs0b_dense_root_pos": ObsTermCfg(func=f"{_ODOMETRY}:OdometryRootPositionDelta"),
                "obs0c_dense_root_ori": ObsTermCfg(func=f"{_ODOMETRY}:OdometryRootOrientation"),
                "obs1_sparse_poses": ObsTermCfg(func=f"{_ODOMETRY}:OdometrySparseKeypointTargets"),
                "obs4_pose_validity": ObsTermCfg(func=f"{_ODOMETRY}:pose_validity"),
            },
        ),
        "critic_obs": _groups["critic_obs"],
    }
)

holosoma_global_superodom_randomization = RandomizationManagerCfg(
    setup_terms={
        **holosoma_global_randomization.setup_terms,
        "odometry_corruption": RandomizationTermCfg(
            func=_ODOMETRY_CORRUPTION,
            params={
                "error_model": MEASURED_ODOMETRY_ERROR,
                "dropout": PoseDropoutModel(
                    belief_drift_rms_m=0.5, belief_vel_sigma=0.08, belief_vel_bias_sigma=0.01, belief_reanchor_steps=25
                ),
                "crossfade": OdometryCrossfade(iterations=500),
            },
        ),
    },
    reset_terms={
        **holosoma_global_randomization.reset_terms,
        "odometry_corruption": RandomizationTermCfg(func=_ODOMETRY_CORRUPTION),
    },
    step_terms={
        **holosoma_global_randomization.step_terms,
        "odometry_corruption": RandomizationTermCfg(func=_ODOMETRY_CORRUPTION),
    },
)

holosoma_global_superodom_reward = RewardManagerCfg(
    terms={
        **holosoma_global_reward.terms,
        "motion_local_end_effectors": replace(holosoma_global_reward.terms["motion_local_end_effectors"], weight=2.0),
    },
    check_finite=True,
)

holosoma_global_superodom_ppo = replace(
    holosoma_global_ppo,
    config=replace(
        holosoma_global_ppo.config,
        transformer=replace(holosoma_global_ppo.config.transformer, pose_validity_input=True),
        num_learning_iterations=3500,
        actor_learning_rate=6e-6,
        min_actor_learning_rate=3e-6,
        max_actor_learning_rate=6e-5,
        critic_learning_rate=3e-5,
        min_critic_learning_rate=3e-5,
        max_critic_learning_rate=3e-5,
        desired_kl=9e-4,
    ),
)

__all__ = [
    "holosoma_global_superodom_observation",
    "holosoma_global_superodom_ppo",
    "holosoma_global_superodom_randomization",
    "holosoma_global_superodom_reward",
]
