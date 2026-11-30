from __future__ import annotations

from types import SimpleNamespace
from typing import cast

import pytest

from holosoma import train_agent
from holosoma.config_types.experiment import ExperimentConfig

pytestmark = pytest.mark.no_sim


def _config(hook: str | None, kwargs: str = "{}") -> ExperimentConfig:
    return cast(
        "ExperimentConfig",
        SimpleNamespace(training=SimpleNamespace(preprocess_hook=hook, preprocess_hook_kwargs=kwargs)),
    )


def test_without_a_hook_the_config_is_unchanged() -> None:
    config = _config(None)

    assert train_agent.apply_preprocess_hook(config) is config


def test_the_hook_receives_the_config_and_the_decoded_kwargs(monkeypatch: pytest.MonkeyPatch) -> None:
    config = _config("tests.fake:hook", '{"value": 7}')
    processed = _config(None)

    def hook(received: ExperimentConfig, *, value: int) -> ExperimentConfig:
        assert received is config
        assert value == 7
        return processed

    monkeypatch.setattr("holosoma.managers.utils.resolve_callable", lambda *_args, **_kwargs: hook)

    assert train_agent.apply_preprocess_hook(config) is processed


@pytest.mark.parametrize("kwargs", ["[1, 2]", '"value"'])
def test_hook_kwargs_must_be_a_json_object(kwargs: str) -> None:
    with pytest.raises(ValueError, match="JSON object"):
        train_agent.apply_preprocess_hook(_config("tests.fake:hook", kwargs))


def test_invalid_hook_kwargs_are_reported() -> None:
    with pytest.raises(ValueError, match="Invalid JSON"):
        train_agent.apply_preprocess_hook(_config("tests.fake:hook", "{"))


def test_a_hook_returning_none_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("holosoma.managers.utils.resolve_callable", lambda *_args, **_kwargs: lambda *_a, **_k: None)

    with pytest.raises(TypeError, match="returned None"):
        train_agent.apply_preprocess_hook(_config("tests.fake:hook"))
