"""``holosoma-global`` on the Model 15 plant: the robot preset and the joint action term it drives, and the actor's
input and output dimensions."""

from __future__ import annotations

import torch

from holosoma.managers.action.terms.joint_control import native_joint_drive
from holosoma_tracker.agents.config import GlobalPPOConfig
from holosoma_tracker.config_values.experiment import holosoma_global
from holosoma_tracker.config_values.robot import g1_29dof_model15
from holosoma_tracker.networks.global_tracker import (
    HolosomaGlobalActor,
    HolosomaGlobalCritic,
    HolosomaGlobalObservationLayout,
)

EXP = holosoma_global
assert isinstance(EXP.algo.config, GlobalPPOConfig)
PPO: GlobalPPOConfig = EXP.algo.config


def test_robot_is_model15_with_the_explicit_torque_drive() -> None:
    assert EXP.robot == g1_29dof_model15
    assert EXP.action is not None
    # Explicit torque: the action term computes the PD torques itself.
    assert native_joint_drive(EXP.action, EXP.robot) is None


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
