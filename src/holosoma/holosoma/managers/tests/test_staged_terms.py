"""StagedTerms: shared instances, stage filtering and config errors."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from loguru import logger

from holosoma.managers.terms import StagedTerms, StagedTermsManager

pytestmark = pytest.mark.no_sim


class _Base:
    def __init__(self, cfg: Any, env: Any) -> None:
        pass


class _Term(_Base):
    pass


class _OtherTerm(_Base):
    pass


class _StatefulTerm(_Base):
    value = 3

    def state_dict(self) -> dict[str, int]:
        return {"value": self.value}

    def load_state_dict(self, state: dict[str, int]) -> None:
        self.value = state["value"]


class _NotATerm:
    def __init__(self, cfg: Any, env: Any) -> None:
        pass


def _func(env: Any, *args: Any, **params: Any) -> None:
    pass


def _term(func: Any, **params: Any) -> SimpleNamespace:
    return SimpleNamespace(func=func, params=params)


def _cfg(
    setup: dict[str, Any] | None = None, start: dict[str, Any] | None = None, step: dict[str, Any] | None = None
) -> SimpleNamespace:
    return SimpleNamespace(setup_terms=setup or {}, episode_start_terms=start or {}, step_terms=step or {})


def _staged(cfg: SimpleNamespace) -> StagedTerms:
    return StagedTerms(cfg, env="env", term_base=_Base, context="test term", owner="owner")


def test_a_class_listed_in_several_stages_is_one_instance_listed_only_in_those_stages() -> None:
    staged = _staged(_cfg(start={"t": _term(_Term), "f": _term(_func, k=1)}, step={"t": _term(_Term)}))
    instance = staged.instances["t"]

    assert list(staged.instances) == ["t"]
    assert instance.manager == "owner"
    assert list(staged.classes("setup")) == []
    assert list(staged.classes("episode_start")) == [("t", instance)]
    assert list(staged.classes("step")) == [("t", instance)]
    assert [(name, func) for name, func, _ in staged.functions("episode_start")] == [("f", _func)]
    assert staged.functions("step") == []


@pytest.mark.parametrize(
    ("cfg", "error"),
    [
        (_cfg(setup={"t": _term(_NotATerm)}), TypeError),
        (_cfg(setup={"t": _term(_Term)}, start={"t": _term(_OtherTerm)}), ValueError),
        (_cfg(setup={"t": _term(_func)}, start={"t": _term(_Term)}), ValueError),
        (_cfg(setup={"t": _term(_Term)}, start={"t": _term(_func)}), ValueError),
    ],
    ids=["class-without-base", "conflicting-classes", "function-then-class", "class-then-function"],
)
def test_misconfigured_terms_are_rejected(cfg: SimpleNamespace, error: type[Exception]) -> None:
    with pytest.raises(error, match="'t'"):
        _staged(cfg)


def test_manager_checkpoints_the_state_of_its_stateful_class_terms(caplog: pytest.LogCaptureFixture) -> None:
    manager: StagedTermsManager[Any] = StagedTermsManager()
    manager.staged_terms = _staged(_cfg(setup={"stateful": _term(_StatefulTerm), "stateless": _term(_Term)}))
    term = manager.staged_terms.instances["stateful"]

    state = manager.state_dict()
    assert state == {"stateful": {"value": 3}}
    term.value = 0
    handler = logger.add(caplog.handler, level="WARNING", format="{message}")
    try:
        manager.load_state_dict({**state, "stateless": {"value": 1}, "removed": {"value": 1}})
    finally:
        logger.remove(handler)
    assert term.value == 3
    assert "'stateless'" in caplog.text
    assert "'removed'" in caplog.text
