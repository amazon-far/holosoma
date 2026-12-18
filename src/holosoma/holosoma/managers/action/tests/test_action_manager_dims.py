"""Action-space width: per-DOF terms must cover the robot's DOFs; command terms set their own width."""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from holosoma.config_types.action import ActionManagerCfg, ActionTermCfg
from holosoma.managers.action.base import ActionTermBase
from holosoma.managers.action.manager import ActionManager


class _Term(ActionTermBase):
    def __init__(self, cfg: ActionTermCfg, env: Any) -> None:
        super().__init__(cfg, env)
        self._dim: int = cfg.params["dim"]
        self._buffer = torch.zeros(env.num_envs, self._dim)
        self._raw_actions = self._processed_actions = self._buffer

    @property
    def action_dim(self) -> int:
        return self._dim

    def process_actions(self, actions: torch.Tensor) -> None:
        self._buffer[:] = actions

    def apply_actions(self) -> None:
        pass


class _CommandTerm(_Term):
    command_term = True


@pytest.fixture
def terms_module(monkeypatch: pytest.MonkeyPatch) -> str:
    module = types.ModuleType("_action_dim_terms")
    vars(module).update(Term=_Term, CommandTerm=_CommandTerm)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return module.__name__


def _manager(terms_module: str, **terms: tuple[str, int]) -> ActionManager:
    env = SimpleNamespace(num_envs=2, robot_config=SimpleNamespace(dof_names=["a", "b"]))
    cfg = ActionManagerCfg(
        terms={
            name: ActionTermCfg(func=f"{terms_module}:{cls}", params={"dim": dim}) for name, (cls, dim) in terms.items()
        }
    )
    return ActionManager(cfg, env, "cpu")


def test_command_terms_set_their_own_width(terms_module: str) -> None:
    manager = _manager(terms_module, controller=("CommandTerm", 3))
    assert manager.total_action_dim == 3
    assert not manager.joint_aligned
    manager.process_actions(torch.ones(2, 3))


def test_command_and_per_dof_terms_cannot_mix(terms_module: str) -> None:
    with pytest.raises(ValueError, match="every action term must be one"):
        _manager(terms_module, joints=("Term", 2), gripper=("CommandTerm", 1))


def test_per_dof_terms_must_cover_every_dof(terms_module: str) -> None:
    assert _manager(terms_module, joints=("Term", 2)).joint_aligned
    with pytest.raises(ValueError, match="robot.dof_names has 2 entries"):
        _manager(terms_module, joints=("Term", 3))
