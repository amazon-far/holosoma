"""GlobalPPO stops on non-finite rollout observations and on a non-finite or non-positive action std."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from holosoma_tracker.agents.global_ppo import check_action_std, check_finite_observations


def test_finite_observations_pass() -> None:
    check_finite_observations(torch.zeros(4, 3), "actor")


def test_non_finite_observations_name_the_envs() -> None:
    obs = torch.zeros(4, 3)
    obs[1, 2] = float("nan")
    obs[3, 0] = float("inf")
    with pytest.raises(FloatingPointError, match=r"critic observations in envs \[1, 3\]"):
        check_finite_observations(obs, "critic")


def test_more_than_ten_bad_envs_are_summarized() -> None:
    with pytest.raises(FloatingPointError, match=r"\(and 5 more\)"):
        check_finite_observations(torch.full((15, 2), float("nan")), "actor")


@pytest.mark.parametrize("min_noise_std", [None, 0.0])
def test_a_non_positive_unclamped_std_is_reported(min_noise_std: float | None) -> None:
    actor = SimpleNamespace(std=torch.nn.Parameter(torch.tensor([0.5, -0.1])))
    with pytest.raises(FloatingPointError, match="min-noise-std"):
        check_action_std(actor, min_noise_std)


def test_a_clamped_std_may_go_negative_but_not_non_finite() -> None:
    check_action_std(SimpleNamespace(std=torch.nn.Parameter(torch.tensor([0.5, -0.1]))), 0.05)
    with pytest.raises(FloatingPointError, match="not finite"):
        check_action_std(SimpleNamespace(std=torch.nn.Parameter(torch.tensor([0.5, float("nan")]))), 0.05)


def test_actors_without_a_std_parameter_are_skipped() -> None:
    check_action_std(SimpleNamespace(), None)
