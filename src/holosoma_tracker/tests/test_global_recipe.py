"""``holosoma-global`` on the Model 15 plant, and the parts of the recipe that live in code rather than in its config.

``test_recipe_resolved_configs.py`` pins the resolved experiment; the tests here cover the robot preset and the joint
action term it is built from, the sparse-target defaults of the observation terms and the actor's input and output
dimensions.
"""

from __future__ import annotations

import torch

from holosoma.managers.action.terms.joint_control import native_joint_drive
from holosoma_tracker.agents.config import GlobalPPOConfig
from holosoma_tracker.config_values.experiment import holosoma_global
from holosoma_tracker.config_values.robot import (
    G1_GLOBAL_MASS_BODIES,
    G1_MODEL15_ACTION_CLIP,
    G1_MODEL15_ACTION_SCALES,
    g1_29dof_model15,
    g1_29dof_model15_controller,
)
from holosoma_tracker.networks.global_tracker import (
    HolosomaGlobalActor,
    HolosomaGlobalCritic,
    HolosomaGlobalObservationLayout,
)
from holosoma_tracker.terms.global_observation import (
    DEFAULT_FRAME_OFFSETS,
    DEFAULT_KEYPOINT_BODIES,
    DEFAULT_TRACKING_MODES,
)

EXP = holosoma_global
assert isinstance(EXP.algo.config, GlobalPPOConfig)
PPO: GlobalPPOConfig = EXP.algo.config


def test_robot_is_model15_with_the_global_drive_and_mass_bodies() -> None:
    assert EXP.robot == g1_29dof_model15
    assert EXP.action is not None
    (term,) = EXP.action.terms.values()
    # Explicit torque: the action term computes the PD torques itself.
    assert term.func == "holosoma.managers.action.terms.joint_control:JointPositionActionTerm"
    assert term.controller == g1_29dof_model15_controller
    assert native_joint_drive(EXP.action, EXP.robot) is None
    assert isinstance(term.scale, tuple) and len(term.scale) == len(EXP.robot.dof_names)
    assert term.scale == G1_MODEL15_ACTION_SCALES
    assert term.clip == (-G1_MODEL15_ACTION_CLIP, G1_MODEL15_ACTION_CLIP)
    assert EXP.randomization is not None
    mass = EXP.randomization.setup_terms["randomize_mass_startup"].params
    assert mass["enable_link_mass"] and not mass["enable_base_mass"]
    assert mass["link_bodies"] == G1_GLOBAL_MASS_BODIES


def test_sparse_targets_defaults() -> None:
    assert list(DEFAULT_FRAME_OFFSETS) == [0, 2, 4, 6, 8]
    assert list(DEFAULT_KEYPOINT_BODIES) == [
        "pelvis",
        "torso",
        "right_ankle_roll_link",
        "left_ankle_roll_link",
        "left_hand",
        "right_hand",
    ]
    assert sorted(DEFAULT_TRACKING_MODES) == ["dense", "five_point", "three_point", "two_point"]


def test_network_and_policy_io_dims() -> None:
    layout = HolosomaGlobalObservationLayout()
    # GlobalPPO leaves the actor's two tracking-mode bits unnormalized.
    assert layout.mode_select_dim == 2
    # Actor input = proprioception (96 x 9) + targets (290 + 15 + 30 + 270 + 30 + 2); output = 29 joints.
    obs_dim = 96 * 9 + 290 + 15 + 30 + 270 + 30 + 2
    assert layout.obs_dim == obs_dim == 1501
    assert len(EXP.robot.dof_names) == 29
    actor_cfg, critic_cfg = PPO.module_dict.actor, PPO.module_dict.critic
    network = HolosomaGlobalActor(obs_dim, 29, PPO.transformer, list(actor_cfg.layer_config.hidden_dims))
    critic = HolosomaGlobalCritic(128, list(critic_cfg.layer_config.hidden_dims))
    assert network(torch.zeros(2, obs_dim)).shape == (2, 29)
    assert critic(torch.zeros(2, 128)).shape == (2, 1)
