"""Tracker training warns when the process did not run prepare_training (a launch other than holosoma_tracker.train)."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
import torch
from loguru import logger

from holosoma.agents.fast_sac.fast_sac_agent import FastSACAgent
from holosoma_tracker import hooks
from holosoma_tracker import train as launcher
from holosoma_tracker.agents.fast_sac import TrackerFastSAC
from holosoma_tracker.agents.ppo import TrackerPPO
from holosoma_tracker.config_values.experiment import holosoma_global, holosoma_local


@pytest.fixture
def warnings(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    monkeypatch.setitem(hooks._PREPARED, "tracker_learner", False)
    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    flags = [
        (torch.backends.cuda.matmul, "allow_tf32"),
        (torch.backends.cudnn, "allow_tf32"),
        (torch.backends.cudnn, "deterministic"),
        (torch.backends.cudnn, "benchmark"),
    ]
    saved = [getattr(backend, name) for backend, name in flags]
    messages: list[str] = []
    handler = logger.add(lambda message: messages.append(str(message)), level="WARNING")
    yield messages
    logger.remove(handler)
    for (backend, name), value in zip(flags, saved, strict=True):
        setattr(backend, name, value)


def test_training_without_prepare_training_warns(warnings: list[str]) -> None:
    hooks.prepare_training(holosoma_global)  # not a tracker learner: nothing to prepare
    hooks.warn_unless_prepared()
    assert any("launch tracker training with python -m holosoma_tracker.train" in message for message in warnings)


def test_prepare_training_silences_the_warning(warnings: list[str]) -> None:
    hooks.prepare_training(holosoma_local)
    hooks.warn_unless_prepared()
    assert warnings == []


class _StopError(Exception):
    pass


def _stop(*_args: object, **_kwargs: object) -> None:
    raise _StopError


def test_both_tracker_learners_warn_when_training_starts(warnings: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(TrackerPPO, "_tracker_env", _stop)
    monkeypatch.setattr(FastSACAgent, "learn", _stop)
    for learner in (TrackerPPO, TrackerFastSAC):
        with pytest.raises(_StopError):
            object.__new__(learner).learn()
    assert sum("python -m holosoma_tracker.train" in message for message in warnings) == 2


def test_the_launcher_prepares_the_config_before_training(warnings: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    trained: list[tuple[object, bool]] = []
    monkeypatch.setattr(launcher, "parse_config", lambda _factory: holosoma_local)
    monkeypatch.setattr(launcher, "train", lambda config: trained.append((config, hooks._PREPARED["tracker_learner"])))

    launcher.main()

    assert trained == [(holosoma_local, True)]
