"""Observation history initialization: zero padding versus repeating the first frame after a reset."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Literal

import pytest

from holosoma.config_types.observation import ObservationManagerCfg, ObsGroupCfg, ObsTermCfg
from holosoma.managers.observation.manager import ObservationManager
from holosoma.utils.safe_torch_import import torch

pytestmark = pytest.mark.no_sim

_HERE = "holosoma.managers.observation.tests.test_history_initialization"


def env_value(env: Any) -> torch.Tensor:
    return env.value


def _env() -> SimpleNamespace:
    return SimpleNamespace(
        num_envs=2,
        device="cpu",
        value=torch.zeros(2, 1),
        simulator=SimpleNamespace(rerender_sensors=lambda _env_ids: None),
    )


def _manager(env: SimpleNamespace, initialization: Literal["zero_pad", "repeat_first_valid_obs"]) -> ObservationManager:
    group = ObsGroupCfg(
        terms={"value": ObsTermCfg(func=f"{_HERE}:env_value")},
        history_length=3,
        history_initialization=initialization,
    )
    return ObservationManager(ObservationManagerCfg(groups={"policy": group}), env, device="cpu")


def _step(env: SimpleNamespace, manager: ObservationManager, values: list[float]) -> torch.Tensor:
    env.value = torch.tensor([[value] for value in values])
    manager.new_frame()
    observation = manager.step()["policy"]
    assert isinstance(observation, torch.Tensor)
    return observation


def test_zero_initialization_pads_missing_frames_with_zeros() -> None:
    env = _env()
    manager = _manager(env, "zero_pad")

    assert torch.equal(_step(env, manager, [1.0, 2.0]), torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 2.0]]))


def test_repeat_first_fills_the_history_with_the_first_frame() -> None:
    env = _env()
    manager = _manager(env, "repeat_first_valid_obs")

    assert torch.equal(_step(env, manager, [1.0, 2.0]), torch.tensor([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]]))
    assert torch.equal(_step(env, manager, [3.0, 4.0]), torch.tensor([[1.0, 1.0, 3.0], [2.0, 2.0, 4.0]]))


def test_repeat_first_applies_to_reset_envs_only() -> None:
    env = _env()
    manager = _manager(env, "repeat_first_valid_obs")
    _step(env, manager, [1.0, 2.0])
    _step(env, manager, [3.0, 4.0])

    manager.on_episode_start(torch.tensor([1]))

    assert torch.equal(_step(env, manager, [5.0, 6.0]), torch.tensor([[1.0, 3.0, 5.0], [6.0, 6.0, 6.0]]))
    assert torch.equal(_step(env, manager, [7.0, 8.0]), torch.tensor([[3.0, 5.0, 7.0], [6.0, 6.0, 8.0]]))


def test_repeat_first_after_a_full_reset_refills_every_env() -> None:
    env = _env()
    manager = _manager(env, "repeat_first_valid_obs")
    _step(env, manager, [1.0, 2.0])

    manager.on_episode_start()

    assert torch.equal(_step(env, manager, [3.0, 4.0]), torch.tensor([[3.0, 3.0, 3.0], [4.0, 4.0, 4.0]]))


def test_repeat_first_fills_the_history_with_an_explicit_reset_observation() -> None:
    env = _env()
    manager = _manager(env, "repeat_first_valid_obs")
    _step(env, manager, [1.0, 2.0])
    _step(env, manager, [3.0, 4.0])

    manager.on_episode_start(torch.tensor([1]))
    env.value = torch.tensor([[0.0], [5.0]])
    observation = manager.step_reset(torch.tensor([1]))["policy"]

    assert isinstance(observation, torch.Tensor)
    assert torch.equal(observation, torch.tensor([[5.0, 5.0, 5.0]]))
    assert torch.equal(_step(env, manager, [6.0, 7.0]), torch.tensor([[1.0, 3.0, 6.0], [5.0, 5.0, 7.0]]))


def test_terminal_read_of_a_pending_env_repeats_its_frame_without_touching_the_buffer() -> None:
    env = _env()
    manager = _manager(env, "repeat_first_valid_obs")
    _step(env, manager, [1.0, 2.0])
    manager.on_episode_start(torch.tensor([0]))
    _step(env, manager, [3.0, 4.0])

    env.value = torch.tensor([[5.0], [6.0]])
    manager.new_frame()
    terminal = manager.step_terminal(torch.tensor([1]))["policy"]
    manager.on_episode_start(torch.tensor([1]))
    observation = manager.step()["policy"]

    assert torch.equal(terminal, torch.tensor([[2.0, 4.0, 6.0]]))
    assert torch.equal(observation, torch.tensor([[3.0, 3.0, 5.0], [6.0, 6.0, 6.0]]))
