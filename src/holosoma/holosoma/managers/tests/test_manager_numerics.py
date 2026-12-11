from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace
from typing import Any, cast

import pytest
import torch

from holosoma.config_types.action import ActionManagerCfg, ActionTermCfg
from holosoma.managers.action.base import ActionTermBase
from holosoma.managers.action.manager import ActionManager
from holosoma.managers.reward.terms.wbt import penalty_action_rate

pytestmark = pytest.mark.no_sim


class _ClippingActionTerm(ActionTermBase):
    def __init__(self, cfg: ActionTermCfg, env: SimpleNamespace):
        super().__init__(cfg, env)
        self._raw_actions = torch.zeros(env.num_envs, 2)
        self._processed_actions = torch.zeros_like(self._raw_actions)

    @property
    def action_dim(self) -> int:
        return 2

    def process_actions(self, actions: torch.Tensor) -> None:
        assert self._raw_actions is not None
        assert self._processed_actions is not None
        self._raw_actions[:] = actions
        self._processed_actions[:] = torch.clamp(actions, -1.0, 1.0)

    def apply_actions(self) -> None:
        return None


def _action_manager(
    monkeypatch: pytest.MonkeyPatch, term_type: type[ActionTermBase], *, record: bool = True
) -> ActionManager:
    module = ModuleType("_numerics_action_terms")
    vars(module).update(ActionTerm=term_type)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    env = SimpleNamespace(
        num_envs=2, device="cpu", dof_names=["j0", "j1"], robot_config=SimpleNamespace(dof_names=["j0", "j1"])
    )
    cfg = ActionManagerCfg(
        terms={"joint": ActionTermCfg(func=f"{module.__name__}:ActionTerm")}, record_processed_actions=record
    )
    return ActionManager(cfg, env, "cpu")


def test_the_action_history_holds_the_raw_actions_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    manager = _action_manager(monkeypatch, _ClippingActionTerm, record=False)
    raw = torch.tensor([[2.0, -0.5], [-3.0, 4.0]])
    manager.process_actions(raw)

    assert torch.equal(manager.action, raw)


def test_action_history_uses_clipped_actions(monkeypatch: pytest.MonkeyPatch) -> None:
    manager = _action_manager(monkeypatch, _ClippingActionTerm)
    first_raw = torch.tensor([[2.0, -0.5], [-3.0, 4.0]])
    manager.process_actions(first_raw)

    assert torch.equal(manager.action, torch.tensor([[1.0, -0.5], [-1.0, 1.0]]))
    assert torch.equal(manager.prev_action, torch.zeros(2, 2))
    assert torch.equal(manager.get_term("joint").raw_actions, first_raw)

    manager.process_actions(torch.tensor([[0.25, -2.0], [0.5, 0.75]]))
    assert torch.equal(manager.prev_action, torch.tensor([[1.0, -0.5], [-1.0, 1.0]]))
    assert torch.equal(manager.action, torch.tensor([[0.25, -1.0], [0.5, 0.75]]))
    torch.testing.assert_close(
        penalty_action_rate(cast("Any", SimpleNamespace(action_manager=manager))),
        torch.tensor([0.8125, 2.3125]),
    )
