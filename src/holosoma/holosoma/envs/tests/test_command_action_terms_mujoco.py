"""A PolicyTask whose only action term is a command term: its width sets dim_actions, and the agents refuse it."""

from __future__ import annotations

import dataclasses
import sys
import types
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("mujoco")

from holosoma.config_types.action import ActionManagerCfg, ActionTermCfg
from holosoma.config_types.randomization import RandomizationManagerCfg
from holosoma.config_values import algo
from holosoma.managers.action.base import ActionTermBase
from holosoma.utils.helpers import get_class
from holosoma.utils.safe_torch_import import torch
from tests.simulators._fixed_base_env import fixed_base_arm_experiment

pytestmark = pytest.mark.mujoco_classic

_COMMANDS = 2  # fewer than the arm's 3 DOFs


class _ZeroTorqueCommands(ActionTermBase):
    command_term = True

    def __init__(self, cfg: ActionTermCfg, env: Any) -> None:
        super().__init__(cfg, env)
        self._buffer = torch.zeros(env.num_envs, _COMMANDS, device=env.device)
        self._raw_actions = self._processed_actions = self._buffer

    @property
    def action_dim(self) -> int:
        return _COMMANDS

    def process_actions(self, actions: torch.Tensor) -> None:
        self._buffer[:] = actions

    def apply_actions(self) -> None:
        self.env.simulator.apply_torques_at_dof(
            torch.zeros(self.env.num_envs, self.env.num_dof, device=self.env.device)
        )


@pytest.fixture
def command_task(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    module = types.ModuleType("_command_action_terms")
    vars(module).update(ZeroTorqueCommands=_ZeroTorqueCommands)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    config = dataclasses.replace(
        fixed_base_arm_experiment("mujoco", 1, tmp_path / "logs"),
        action=ActionManagerCfg(terms={"commands": ActionTermCfg(func=f"{module.__name__}:ZeroTorqueCommands")}),
        randomization=RandomizationManagerCfg(),
        device="cpu",
    )
    with config.create_task() as env:
        yield config, env


def test_command_term_sets_the_task_action_width(command_task: Any) -> None:
    _, env = command_task
    assert env.dim_actions == _COMMANDS != env.num_dof
    env.reset_envs_idx()
    env.compute_reset_observations()
    obs, rewards, _, _ = env.step({"actions": torch.ones(env.num_envs, _COMMANDS)})
    assert torch.isfinite(obs["actor_obs"]).all() and torch.isfinite(rewards).all()


@pytest.mark.parametrize("preset", [algo.ppo, algo.fast_sac], ids=["ppo", "fast_sac"])
def test_agents_refuse_command_terms(command_task: Any, preset: Any, tmp_path: Path) -> None:
    config, env = command_task
    algo_config = dataclasses.replace(preset.config, use_symmetry=False)
    with pytest.raises(ValueError, match="command terms"):
        get_class(preset._target_)(env=env, config=algo_config, log_dir=str(tmp_path), device="cpu")
