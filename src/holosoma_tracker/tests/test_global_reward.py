"""The Holosoma-Global reward terms match the reference values.

``fixtures/global/reward_reference.npz`` holds a random motion-command state (``state/*``,
16 envs x 14 tracked bodies, robot close to the reference) and every tracking reward of the
released Holosoma-Global recipe evaluated on it by the code that trained it (``reward/*``).
"""

from __future__ import annotations

import importlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from holosoma.managers.command.terms.wbt import MotionCommand
from holosoma_tracker.config_values.global_recipe import holosoma_global_motion_config, holosoma_global_reward

REFERENCE = Path(__file__).resolve().parent / "fixtures" / "global" / "reward_reference.npz"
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


class _StateMotionCommand(MotionCommand):
    """A ``MotionCommand`` whose state properties return fixed tensors."""

    def __init__(self, state: dict[str, torch.Tensor]) -> None:
        self._state = state
        self.motion_cfg = holosoma_global_motion_config
        self.device = "cpu"


def _state_property(field: str) -> property:
    return property(lambda self: self._state[field])


for _field in STATE_FIELDS:
    setattr(_StateMotionCommand, _field, _state_property(_field))


def _load_reference() -> tuple[Any, dict[str, torch.Tensor]]:
    data = {key: torch.from_numpy(value) for key, value in np.load(REFERENCE).items()}
    state = {key.removeprefix("state/"): value for key, value in data.items() if key.startswith("state/")}
    command = _StateMotionCommand(state)
    env = SimpleNamespace(num_envs=16, device="cpu", command_manager=SimpleNamespace(get_state=lambda _: command))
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
