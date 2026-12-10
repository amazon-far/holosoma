from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from holosoma.config_types.randomization import RandomizationTermCfg
from holosoma.managers.randomization.terms.locomotion import PushRandomizerState
from holosoma.utils.sampler import STAGE_SETUP, TermSampler

pytestmark = pytest.mark.no_sim


@pytest.mark.parametrize("push_interval_s", [[0.5, 1.0], [5, 10]], ids=["fractional", "integer"])
def test_push_interval_is_drawn_from_the_configured_range(push_interval_s: list[float]) -> None:
    env = SimpleNamespace(device="cpu", num_envs=64)
    cfg = RandomizationTermCfg(
        func="holosoma.managers.randomization.terms.locomotion.PushRandomizerState",
        params={"max_push_vel": [1.0, 1.0], "push_interval_s": push_interval_s},
    )
    sampler = TermSampler.bind(base_seed=42, term_name="push_randomizer_state", stage=STAGE_SETUP)
    state = PushRandomizerState(cfg, env)
    state.setup(sampler)

    low, high = float(push_interval_s[0]), float(push_interval_s[1])
    expected = sampler.draw([low, high], env_ids=torch.arange(env.num_envs))
    torch.testing.assert_close(state.push_interval_s, expected)
