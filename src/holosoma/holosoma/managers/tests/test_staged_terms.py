"""StagedTerms: shared instances, stage filtering and config errors."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from holosoma.managers.staged_terms import StagedTerms

pytestmark = pytest.mark.no_sim


class _Base:
    def __init__(self, cfg: Any, env: Any) -> None:
        pass


class _Term(_Base):
    pass


class _OtherTerm(_Base):
    pass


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
