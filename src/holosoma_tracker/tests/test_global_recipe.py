"""``holosoma-global`` on the Model 15 plant: the robot preset and the joint action term it drives, its randomization
state terms, and a forward pass of the configured actor and critic."""

from __future__ import annotations

from typing import Any

import pytest
import torch

from holosoma.managers.action.terms.joint_control import native_joint_drive
from holosoma.managers.randomization.terms.locomotion import PushRandomizerState
from holosoma.managers.utils import resolve_callable
from holosoma_tracker.agents.config import GlobalPPOConfig
from holosoma_tracker.config_values.experiment import holosoma_global, holosoma_global_superodom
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


@pytest.mark.parametrize("experiment", [holosoma_global, holosoma_global_superodom], ids=["mocap", "super_odometry"])
def test_each_randomization_state_term_is_one_class_and_the_pushes_are_core(experiment: Any) -> None:
    # The randomization manager shares one instance per term name across its stages and rejects a second class.
    classes: dict[str, set[type]] = {}
    cfg = experiment.randomization
    for terms in (cfg.setup_terms, cfg.reset_terms, cfg.step_terms):
        for name, term in terms.items():
            func = resolve_callable(term.func, context="randomization term")
            if isinstance(func, type):
                classes.setdefault(name, set()).add(func)
    assert {name: found for name, found in classes.items() if len(found) > 1} == {}
    assert classes["push_randomizer_state"] == {PushRandomizerState}


def test_the_configured_actor_and_critic_run() -> None:
    obs_dim = HolosomaGlobalObservationLayout().obs_dim
    actor_cfg, critic_cfg = PPO.module_dict.actor, PPO.module_dict.critic
    network = HolosomaGlobalActor(obs_dim, 29, PPO.transformer, list(actor_cfg.layer_config.hidden_dims))
    critic = HolosomaGlobalCritic(128, list(critic_cfg.layer_config.hidden_dims))
    assert network(torch.zeros(2, obs_dim)).shape == (2, 29)
    assert critic(torch.zeros(2, 128)).shape == (2, 1)
