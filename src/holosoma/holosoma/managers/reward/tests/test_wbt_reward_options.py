"""WBT body tracking rewards over a ``body_names`` subset, and ``limits_dof_pos`` with a capped excess (no sim)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch

from holosoma.managers.command.terms.wbt import MotionCommand
from holosoma.managers.reward.terms import wbt
from holosoma.managers.reward.terms.common import limits_dof_pos

pytestmark = pytest.mark.no_sim


class _Command(MotionCommand):
    """A ``MotionCommand`` whose reference and robot body velocities are fixed tensors."""

    def __init__(self, reference: torch.Tensor, robot: torch.Tensor) -> None:
        self.motion_cfg = cast("Any", SimpleNamespace(body_names_to_track=["pelvis", "torso", "hand"]))
        self.device = "cpu"
        self._reference, self._robot = reference, robot

    body_lin_vel_w = property(lambda self: self._reference)
    robot_body_lin_vel_w = property(lambda self: self._robot)


def _env(command: _Command) -> Any:
    return SimpleNamespace(command_manager=SimpleNamespace(get_state=lambda _name: command))


def test_body_terms_average_over_the_body_names_subset() -> None:
    reference = torch.zeros(2, 3, 3)
    robot = torch.zeros(2, 3, 3)
    robot[:, 2, 0] = 2.0  # only the hand is off
    env = _env(_Command(reference, robot))
    every = wbt.motion_global_body_lin_vel(env, sigma=1.0)
    torch.testing.assert_close(every, torch.exp(torch.tensor([-4.0 / 3, -4.0 / 3])))
    torch.testing.assert_close(wbt.motion_global_body_lin_vel(env, sigma=1.0, body_names=["pelvis"]), torch.ones(2))
    hand = wbt.motion_global_body_lin_vel(env, sigma=1.0, body_names=["hand", "torso"])
    torch.testing.assert_close(hand, torch.exp(torch.tensor([-2.0, -2.0])))
    with pytest.raises(ValueError, match="not tracked"):
        wbt.motion_global_body_lin_vel(env, sigma=1.0, body_names=["foot"])


def test_limits_excess_is_capped_per_joint() -> None:
    hard = torch.tensor([[-1.0, 1.0], [-1.0, 1.0]])
    env: Any = SimpleNamespace(
        simulator=SimpleNamespace(
            get_dof_limits_properties=lambda: (hard, None, None), dof_pos=torch.tensor([[5.0, -1.5]])
        )
    )
    torch.testing.assert_close(limits_dof_pos(env, soft_dof_pos_limit=1.0), torch.tensor([4.5]))
    torch.testing.assert_close(limits_dof_pos(env, soft_dof_pos_limit=1.0, max_excess=1.0), torch.tensor([1.5]))
