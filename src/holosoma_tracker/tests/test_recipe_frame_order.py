"""The tracker frame order and the recipe's random draws, without a simulator.

The references below restate the recipe: the actor's initialization order, the reset-manager order, the advantage
standardization, the push draw and the robot-state rewrite one frame after a push.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import torch

from holosoma_tracker.agents.ppo import TrackerPPO
from holosoma_tracker.command.augmentation import freeze_frame_draws
from holosoma_tracker.envs.tracker_manager import TrackerManager
from holosoma_tracker.networks import local
from holosoma_tracker.networks.local import HolosomaLocalActor, build_mlp
from holosoma_tracker.terms.randomization import apply_pushes


def test_actor_initialization_matches_the_reference_build_order() -> None:
    encoder_hidden = (2048, 1024, 512, 512)
    torch.manual_seed(0)
    actor = HolosomaLocalActor(local.OBS_DIM, 29)
    after = torch.get_rng_state()
    torch.manual_seed(0)
    encoder = build_mlp(local.REFERENCE_DIM, encoder_hidden, local.LATENT_DIM, "SiLU")
    decoder = build_mlp(local.LATENT_DIM + local.PROPRIO_DIM, (2048, 2048, 1024, 1024, 512, 512), 29, "SiLU")
    kinematic = build_mlp(local.LATENT_DIM, encoder_hidden, local.REFERENCE_DIM, "SiLU")
    assert torch.equal(after, torch.get_rng_state())
    for built, reference in ((actor.encoders["g1"], encoder), (actor.decoder_mlp, decoder)):
        for a, b in zip(built.state_dict().values(), reference.state_dict().values(), strict=True):
            assert torch.equal(a, b)
    for a, b in zip(actor.kinematic_decoder_mlp.state_dict().values(), kinematic.state_dict().values(), strict=True):
        assert torch.equal(a, b)
    assert set(actor.encoders) == {"g1"}


class _Recorder:
    def __init__(self, name: str, calls: list[str], *, extras: bool = False) -> None:
        self.name, self.calls, self.extras = name, calls, extras

    def reset(self, env_ids: Any = None) -> Any:
        self.calls.append(self.name)
        return {"episode": {}} if self.extras else None

    def reset_scene(self, env_ids: Any = None) -> None:
        self.calls.append(self.name)

    def step(self) -> None:
        self.calls.append(f"{self.name}.step")


def _tracker_env(calls: list[str]) -> TrackerManager:
    env = cast("Any", object.__new__(TrackerManager))
    env.frame_order = "tracker"
    env.num_envs, env.device = 4, "cpu"
    env.episode_length_buf = torch.tensor([3, 5, 7, 9])
    env.episode_count = torch.zeros(4, dtype=torch.long)
    env.time_out_buf = torch.zeros(4, dtype=torch.bool)
    env._episode_open = torch.ones(4, dtype=torch.bool)
    env.extras = {}
    env.reward_manager = _Recorder("reward", calls, extras=True)
    for name in ("randomization", "action", "command", "curriculum", "termination"):
        setattr(env, f"{name}_manager", _Recorder(name, calls))
    env.reset_manager = _Recorder("scene", calls)
    env._end_episodes = env._start_episodes = lambda *_: None
    env._prepare_reset = lambda *_: calls.append("prepare")
    env._reset_envs_idx_impl = lambda *_: calls.append("impl")
    env._refresh_envs_after_reset = lambda *_: calls.append("refresh")
    env._after_reset_synchronization = lambda *_: calls.append("sync")
    return cast("TrackerManager", env)


def test_tracker_reset_resets_the_command_before_the_termination_manager() -> None:
    calls: list[str] = []
    env = _tracker_env(calls)
    env.reset_envs_idx(torch.tensor([1, 3]))
    assert calls == [
        "prepare", "impl", "reward", "randomization", "action", "command", "curriculum", "termination", "scene",
        "refresh", "sync",
    ]  # fmt: skip
    assert env.episode_count.tolist() == [0, 1, 0, 1]


def test_tracker_frame_without_resets_only_collects_episode_statistics() -> None:
    calls: list[str] = []
    env = _tracker_env(calls)
    env.reset_envs_idx(torch.zeros(0, dtype=torch.long))
    assert calls == ["reward"]
    assert env.extras["episode"] == {}


class _PushState:
    enabled = True
    max_push_vel = torch.tensor([0.5, 0.5, 0.2, 0.52, 0.52, 0.78])

    def __init__(self, due: list[int]) -> None:
        self.due = torch.tensor(due, dtype=torch.long)

    def configure(self, **_: Any) -> None:
        return

    def due_envs(self, dt: float) -> torch.Tensor:
        return self.due

    def zero_counters(self, env_ids: torch.Tensor) -> None:
        return

    def resample(self, env_ids: torch.Tensor, sampler: Any) -> None:
        return


def test_push_adds_the_reference_draw_and_notes_the_pushed_environments() -> None:
    noted: list[list[int]] = []
    root_states = torch.randn(4, 13)
    state = _PushState([1, 3])
    env = SimpleNamespace(
        randomization_manager=SimpleNamespace(get_state=lambda _name: state),
        is_evaluating=False,
        dt=0.02,
        device="cpu",
        simulator=SimpleNamespace(robot_root_states=root_states.clone()),
        note_pushed_envs=lambda env_ids: noted.append(env_ids.tolist()),
    )
    torch.manual_seed(5)
    apply_pushes(env, sampler=cast("Any", None))
    after = torch.get_rng_state()
    torch.manual_seed(5)
    expected = root_states.clone()
    expected[state.due, 7:13] += (torch.rand(2, 6) * 2 - 1) * state.max_push_vel.unsqueeze(0)
    assert torch.equal(env.simulator.robot_root_states, expected)
    assert torch.equal(after, torch.get_rng_state())
    assert noted == [[1, 3]]


def test_tracker_frame_rewrites_the_robot_state_pushed_the_frame_before() -> None:
    calls: list[str] = []
    env = _tracker_env(calls)
    cast("Any", env)._pushed_env_ids = []
    cast("Any", env).simulator = SimpleNamespace(
        rewrite_robot_state=lambda ids: calls.append(f"rewrite {ids.tolist()}")
    )
    env.note_pushed_envs(torch.tensor([3, 1]))
    env._step_managers()
    env._step_managers()
    steps = ["command.step", "curriculum.step", "randomization.step"]
    assert calls == ["rewrite [1, 3]", *steps, *steps]
    env.frame_order = "core"
    env.note_pushed_envs(torch.tensor([2]))
    assert cast("Any", env)._pushed_env_ids == []


def test_advantages_use_the_pooled_unbiased_variance() -> None:
    torch.manual_seed(0)
    advantages = torch.randn(24, 8, 1) * 3.0 + 0.5
    ppo = cast("TrackerPPO", SimpleNamespace(is_multi_gpu=False))
    normalized = TrackerPPO._normalize_advantages(ppo, advantages)
    count = advantages.new_tensor(float(advantages.numel()))
    mean = advantages.sum() / count
    variance = (advantages.square().sum() - count * mean.square()) / (count - 1.0)
    assert torch.equal(normalized, (advantages - mean) / (variance.sqrt() + 1e-8))


def _reference_freeze_draws(lengths: list[int], probability: float, workers: int) -> list[int | None]:
    jobs = min(workers, len(lengths))
    if jobs <= 8 or len(lengths) <= 128:
        jobs = 1
    chunk = int(np.ceil(len(lengths) / jobs))
    inherited = np.random.get_state()
    out: list[int | None] = [None] * len(lengths)
    for start in range(0, len(lengths), chunk):
        rng: Any = np.random
        if start:
            rng = np.random.RandomState()
            rng.set_state(inherited)
        for index in range(start, min(start + chunk, len(lengths))):
            if rng.random() < probability:
                out[index] = int(rng.randint(0, lengths[index]))
    return out


def test_freeze_frame_draws_replay_the_forked_loader_workers() -> None:
    lengths = [50 + (7 * i) % 300 for i in range(1024)]
    for workers, count in ((32, 1024), (32, 100), (1, 1024)):
        np.random.seed(5)
        draws = freeze_frame_draws(lengths[:count], 0.1, loader_workers=workers)
        state = np.random.get_state(legacy=False)["state"]["key"].copy()
        np.random.seed(5)
        assert draws == _reference_freeze_draws(lengths[:count], 0.1, workers)
        assert np.array_equal(state, np.random.get_state(legacy=False)["state"]["key"])
    np.random.seed(5)
    sequential = freeze_frame_draws(lengths, 0.5)
    np.random.seed(5)
    assert freeze_frame_draws(lengths, 0.5, loader_workers=32) != sequential


def test_the_tracker_frame_order_observes_resets_of_every_environment_only() -> None:
    env = cast("Any", object.__new__(TrackerManager))
    env.frame_order = "tracker"
    with pytest.raises(NotImplementedError, match="every environment"):
        env.compute_reset_observations(torch.tensor([0]))
