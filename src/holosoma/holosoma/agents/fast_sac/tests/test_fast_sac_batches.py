"""Every FastSAC update trains on samples from every environment."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from holosoma.agents.fast_sac.fast_sac_agent import FastSACAgent
from holosoma.agents.fast_sac.fast_sac_utils import SimpleReplayBuffer
from holosoma.config_types.algo import FastSACConfig
from holosoma.utils.safe_torch_import import TensorDict

pytestmark = pytest.mark.no_sim

NUM_ENVS, BATCH_SIZE, NUM_UPDATES, STEPS = 5, 3, 4, 50


class _NegatingSymmetry:
    """Stands in for SymmetryUtils: the mirrored copy of a row is its negative."""

    def augment_observations(self, obs: torch.Tensor, env: object, obs_list: list[str]) -> torch.Tensor:
        return torch.cat([obs, -obs])

    def augment_actions(self, actions: torch.Tensor) -> torch.Tensor:
        return torch.cat([actions, -actions])


def _agent(use_symmetry: bool) -> FastSACAgent:
    """An agent whose buffer stores each transition's own id, ``env * STEPS + step + 1``, in every field."""
    agent = object.__new__(FastSACAgent)
    agent.config = FastSACConfig(use_symmetry=use_symmetry)
    agent.env = SimpleNamespace(num_envs=NUM_ENVS)  # type: ignore[assignment]
    agent.symmetry_utils = _NegatingSymmetry()  # type: ignore[assignment]
    agent.rb = SimpleReplayBuffer(NUM_ENVS, STEPS, n_obs=1, n_act=1, n_critic_obs=1)
    for step in range(STEPS):
        ids = torch.arange(NUM_ENVS) * STEPS + step + 1
        row = ids.float().unsqueeze(1)
        transition = {"observations": row, "actions": row, "critic_observations": row}
        next_step = {"observations": row, "critic_observations": row, "rewards": ids, "dones": ids, "truncations": ids}
        agent.rb.extend(TensorDict({**transition, "next": next_step}, batch_size=NUM_ENVS))
    return agent


@pytest.mark.parametrize("use_symmetry", [False, True])
def test_each_update_samples_every_env(use_symmetry: bool) -> None:
    torch.manual_seed(0)
    batches = _agent(use_symmetry)._sample_and_prepare_batches(BATCH_SIZE, NUM_UPDATES, lambda x: x, lambda x: x)

    assert len(batches) == NUM_UPDATES
    for batch in batches:
        ids = batch["observations"][:, 0]
        for sign in (1, -1) if use_symmetry else (1,):  # originals, then their mirrored copies
            envs = (ids[ids.sign() == sign].abs().long() - 1) // STEPS
            assert envs.bincount(minlength=NUM_ENVS).tolist() == [BATCH_SIZE] * NUM_ENVS

        # The fields of a row still belong to one transition.
        next_data = batch["next"]
        for field in (batch["actions"], batch["critic_observations"]):
            assert torch.equal(field[:, 0], ids)
        for field in (next_data["observations"], next_data["critic_observations"]):
            assert torch.equal(field[:, 0], ids)
        for field in (next_data["rewards"], next_data["dones"], next_data["truncations"]):
            assert torch.equal(field.float(), ids.abs())
