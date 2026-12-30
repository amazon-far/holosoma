"""Common reward terms on hand-picked states (no sim)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from holosoma.managers.reward.terms.common import limits_dof_pos

pytestmark = pytest.mark.no_sim


def _env(dof_pos: list[list[float]]) -> Any:
    hard = torch.tensor([[-1.0, 1.0], [-0.5, 1.5]])
    simulator = SimpleNamespace(get_dof_limits_properties=lambda: (hard, None, None), dof_pos=torch.tensor(dof_pos))
    return SimpleNamespace(simulator=simulator)


@pytest.mark.parametrize(
    ("max_excess", "expected"), [(None, [0.0, 0.8, 2.5]), (1.0, [0.0, 0.8, 1.0])], ids=["uncapped", "capped"]
)
def test_limits_dof_pos_sums_each_joints_excess_past_its_soft_limit(
    max_excess: float | None, expected: list[float]
) -> None:
    # Soft limits at half the hard range, about its midpoint: [-0.5, 0.5] and [0.0, 1.0]. Excesses: none; 0.2 + 0.6;
    # 2.5 (capped at 1.0).
    env = _env([[0.0, 0.2], [0.7, -0.6], [3.0, 0.0]])
    out = limits_dof_pos(env, soft_dof_pos_limit=0.5, max_excess=max_excess)
    torch.testing.assert_close(out, torch.tensor(expected))
