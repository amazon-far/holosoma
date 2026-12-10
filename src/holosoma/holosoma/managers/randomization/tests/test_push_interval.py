from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from holosoma.config_types.randomization import RandomizationTermCfg
from holosoma.managers.randomization.terms.locomotion import PushRandomizerState
from holosoma.utils.sampler import STAGE_SETUP, TermSampler

pytestmark = pytest.mark.no_sim

CONTROL_DT = 0.02


def _sampler() -> TermSampler:
    return TermSampler.bind(base_seed=42, term_name="push_randomizer_state", stage=STAGE_SETUP)


def _push_state(push_interval_s: list[float]) -> PushRandomizerState:
    env = SimpleNamespace(device="cpu", num_envs=64)
    cfg = RandomizationTermCfg(
        func="holosoma.managers.randomization.terms.locomotion.PushRandomizerState",
        params={"max_push_vel": [1.0, 1.0], "push_interval_s": push_interval_s},
    )
    state = PushRandomizerState(cfg, env)
    state.setup(_sampler())
    return state


def test_push_interval_is_drawn_from_a_sub_second_range() -> None:
    state = _push_state([0.5, 1.0])

    assert state.push_interval_s is not None
    assert ((state.push_interval_s >= 0.5) & (state.push_interval_s <= 1.0)).all()
    assert (state.push_interval_s < 1.0).any()


def test_interval_shorter_than_a_control_step_pushes_every_step() -> None:
    state = _push_state([0.0, CONTROL_DT / 2])

    all_envs = torch.arange(64)

    for _ in range(2):
        state.step(_sampler())
        assert torch.equal(state.due_envs(CONTROL_DT), all_envs)
        state.zero_counters(all_envs)
