"""The Holosoma-Global reward terms match the reference values.

``fixtures/global/reward_reference.npz`` holds a random motion-command state (``state/*``,
16 envs x 14 tracked bodies, robot close to the reference) and every tracking reward of the
released Holosoma-Global recipe evaluated on it by the code that trained it (``reward/*``).
"""

from __future__ import annotations

import importlib
from typing import Any

import numpy as np
import pytest
import torch
from _helpers import GLOBAL_FIXTURES, command_env, motion_command

from holosoma_tracker.config_values.global_recipe import holosoma_global_motion_config, holosoma_global_reward

REFERENCE = GLOBAL_FIXTURES / "reward_reference.npz"
REFERENCE_REWARDS = sorted(key.removeprefix("reward/") for key in np.load(REFERENCE).files if key.startswith("reward/"))

STATE_FIELDS = (
    "body_pos_w",
    "body_quat_w",
    "body_lin_vel_w",
    "body_ang_vel_w",
    "robot_body_pos_w",
    "robot_body_quat_w",
    "robot_body_lin_vel_w",
    "robot_body_ang_vel_w",
    "ref_pos_w",
    "ref_quat_w",
    "robot_ref_pos_w",
    "robot_ref_quat_w",
    "body_pos_relative_w",
    "body_quat_relative_w",
)


def _load_reference() -> tuple[Any, dict[str, torch.Tensor]]:
    data = {key: torch.from_numpy(value) for key, value in np.load(REFERENCE).items()}
    state = {key.removeprefix("state/"): value for key, value in data.items() if key.startswith("state/")}
    command = motion_command(
        {field: state[field] for field in STATE_FIELDS}, motion_cfg=holosoma_global_motion_config, device="cpu"
    )
    env = command_env(command, num_envs=16, device="cpu")
    rewards = {key.removeprefix("reward/"): value for key, value in data.items() if key.startswith("reward/")}
    return env, rewards


def test_every_tracking_reward_is_covered() -> None:
    covered = set(REFERENCE_REWARDS)
    regularizers = {"alive", "action_rate_l2", "limits_dof_pos", "undesired_contacts"}
    assert covered | regularizers == set(holosoma_global_reward.terms)


@pytest.mark.parametrize("name", REFERENCE_REWARDS)
def test_reward_matches_reference(name: str) -> None:
    env, rewards = _load_reference()
    term = holosoma_global_reward.terms[name]
    module, func = term.func.split(":")
    value = getattr(importlib.import_module(module), func)(env, **term.params)
    torch.testing.assert_close(value, rewards[name], rtol=1e-5, atol=1e-6)
