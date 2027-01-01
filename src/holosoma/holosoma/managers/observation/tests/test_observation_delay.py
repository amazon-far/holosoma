"""Per-term observation delay: latency draws, refills, row-subset pushes, and the observation manager's wiring."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import tyro

from holosoma.config_types.observation import ObsDelayCfg, ObservationManagerCfg, ObsGroupCfg, ObsTermCfg
from holosoma.managers.observation.delay import FrameDelay
from holosoma.managers.observation.manager import ObservationManager
from holosoma.utils.safe_torch_import import torch
from holosoma.utils.tyro_utils import TYRO_CONIFG

pytestmark = pytest.mark.no_sim

NUM_ENVS = 2
SEED = 1234
_HERE = "holosoma.managers.observation.tests.test_observation_delay"


def _env(num_envs: int = NUM_ENVS, seed: int | None = SEED) -> SimpleNamespace:
    return SimpleNamespace(
        num_envs=num_envs,
        device="cpu",
        dr_base_seed=seed,
        episode_count=torch.zeros(num_envs, dtype=torch.long),
        value=torch.zeros(num_envs, 1),
    )


class _Pusher:
    """Pushes the step number as every env's observation, so what is served is the step it was captured on."""

    def __init__(self, cfg: ObsDelayCfg, env: SimpleNamespace | None = None, name: str = "policy.value") -> None:
        self.env = env or _env()
        self.delay = FrameDelay(cfg, self.env, name, "cpu")
        self.step = 0

    def push(self, env_ids: list[int] | None = None) -> list[int]:
        """Serve the current step, moving on to the next one after a full push."""
        rows = None if env_ids is None else torch.tensor(env_ids)
        count = self.env.num_envs if rows is None else len(rows)
        served = self.delay.push(torch.full((count, 1), self.step), rows)
        self.step += rows is None
        return [int(captured) for captured in served[:, 0]]

    def ages(self, steps: int) -> list[list[int]]:
        """How many steps old each env's observation is, over ``steps`` full pushes."""
        return [[self.step - 1 - captured for captured in self.push()] for _ in range(steps)]

    def start_episode(self, env_ids: list[int]) -> None:
        self.env.episode_count[env_ids] += 1
        self.delay.on_episode_start(torch.tensor(env_ids))


def _fixed(latency: int, buffer_len: int = 4) -> ObsDelayCfg:
    return ObsDelayCfg(latency_step_range=(latency, latency), buffer_len=buffer_len)


# ------------------------------------------------------------------ refills


def test_a_fixed_delay_ramps_in_from_the_first_observation() -> None:
    pusher = _Pusher(_fixed(2))
    assert [pusher.push()[0] for _ in range(5)] == [0, 0, 0, 1, 2]


def test_a_started_episode_is_refilled_and_other_envs_keep_their_delay() -> None:
    pusher = _Pusher(_fixed(2))
    pusher.ages(4)

    pusher.start_episode([0])

    assert pusher.push() == [4, 2]
    assert pusher.push() == [4, 3]


def test_an_empty_episode_start_keeps_the_pending_refill() -> None:
    # A reset of every env followed by a step that resets none: the refill must survive the second call.
    pusher = _Pusher(_fixed(2))
    pusher.ages(4)

    pusher.delay.on_episode_start(None)
    pusher.delay.on_episode_start(torch.tensor([], dtype=torch.long))

    assert pusher.push() == [4, 4]


def test_a_row_subset_push_advances_only_its_rows() -> None:
    pusher = _Pusher(_fixed(1))
    pusher.ages(3)

    assert pusher.push([1]) == [2]  # env 1 now also holds step 3
    pusher.step += 1

    assert pusher.push() == [2, 3]


# ------------------------------------------------------------ latency draws


def test_a_step_latency_is_redrawn_every_step_within_its_range() -> None:
    ages = _Pusher(ObsDelayCfg(latency_step_range=(1, 3), buffer_len=4)).ages(40)[3:]

    assert {age for step in ages for age in step} == {1, 2, 3}
    assert any(a != b for a, b in ages)
    assert len({step[0] for step in ages}) > 1


def test_an_episode_latency_is_fixed_until_that_env_starts_another() -> None:
    pusher = _Pusher(ObsDelayCfg(latency_step_range=(1, 3), buffer_len=4, latency_resample="episode"))
    other = pusher.ages(4)[-1][1]
    drawn = set()
    for _ in range(12):
        pusher.start_episode([0])
        ages = pusher.ages(6)[3:]
        assert len({step[0] for step in ages}) == 1
        assert {step[1] for step in ages} == {other}
        drawn.add(ages[0][0])

    assert drawn == {1, 2, 3}


def test_a_row_subset_push_keeps_its_latency() -> None:
    pusher = _Pusher(ObsDelayCfg(latency_step_range=(0, 3), buffer_len=4))
    pusher.ages(3)
    for _ in range(20):
        full = pusher.ages(1)[0]
        terminal = pusher.push([0, 1])
        assert [pusher.step - captured for captured in terminal] == full
        pusher.step += 1


def test_latencies_follow_the_randomization_seed_and_not_the_global_rng_or_the_number_of_envs() -> None:
    cfg = ObsDelayCfg(latency_step_range=(0, 3), buffer_len=4)

    def ages(**env: Any) -> list[list[int]]:
        return [step[:2] for step in _Pusher(cfg, _env(**env)).ages(20)]

    torch.manual_seed(0)
    state = torch.get_rng_state()
    first = ages()
    assert torch.equal(torch.get_rng_state(), state)

    torch.manual_seed(1)
    assert ages() == first
    assert ages(num_envs=5) == first
    assert ages(seed=SEED + 1) != first


def test_two_delayed_terms_draw_independently() -> None:
    cfg = ObsDelayCfg(latency_step_range=(0, 3), buffer_len=4)
    assert _Pusher(cfg, name="policy.a").ages(20) != _Pusher(cfg, name="policy.b").ages(20)


def test_a_teleport_within_an_episode_does_not_repeat_the_step_latencies() -> None:
    # A teleport refills the history through on_episode_start without counting a new episode.
    pusher = _Pusher(ObsDelayCfg(latency_step_range=(0, 3), buffer_len=4))

    def after_a_teleport() -> list[list[int]]:
        pusher.delay.on_episode_start(None)
        return pusher.ages(20)

    assert after_a_teleport() != after_a_teleport()


def test_a_fixed_delay_needs_no_randomization_seed() -> None:
    assert _Pusher(_fixed(1), _env(seed=None)).ages(3) == [[0, 0], [1, 1], [1, 1]]


# ------------------------------------------------------------ configuration


@pytest.mark.parametrize("latency", [(-1, 1), (2, 1), (1, 4)])
def test_the_range_must_be_ordered_and_fit_in_the_buffer(latency: tuple[int, int]) -> None:
    with pytest.raises(ValueError, match="buffer_len"):
        ObsDelayCfg(latency_step_range=latency, buffer_len=4)


def test_a_misspelled_option_is_rejected() -> None:
    with pytest.raises(ValueError, match="latency_resampel"):
        ObsDelayCfg(latency_step_range=(1, 2), buffer_len=4, latency_resampel="episode")  # type: ignore[call-arg]


def test_a_delay_can_be_overridden_on_the_command_line() -> None:
    term = ObsTermCfg(func="module:term", delay=ObsDelayCfg(latency_step_range=(1, 2), buffer_len=4))
    default = ObservationManagerCfg(groups={"policy": ObsGroupCfg(terms={"value": term})})

    parsed = tyro.cli(
        ObservationManagerCfg,
        default=default,
        args=["--groups.policy.terms.value.delay.latency-resample", "episode"],
        config=TYRO_CONIFG,
    )

    delay = parsed.groups["policy"].terms["value"].delay
    assert delay == ObsDelayCfg(latency_step_range=(1, 2), buffer_len=4, latency_resample="episode")


# ------------------------------------------------------------------ manager


def env_value(env: Any) -> torch.Tensor:
    return env.value


def _manager(env: SimpleNamespace, **group: Any) -> ObservationManager:
    terms = {
        "delayed": ObsTermCfg(func=f"{_HERE}:env_value", delay=_fixed(1)),
        "live": ObsTermCfg(func=f"{_HERE}:env_value"),
    }
    groups = {"policy": ObsGroupCfg(terms=terms, **group)}
    return ObservationManager(ObservationManagerCfg(groups=groups), env, device="cpu")


def _rows(obs: dict[str, Any]) -> list[list[float]]:
    return [row.tolist() for row in obs["policy"]]


def _step(env: SimpleNamespace, manager: ObservationManager, value: float) -> list[list[float]]:
    env.value = torch.full((NUM_ENVS, 1), value)
    manager.new_frame()
    return _rows(manager.step())


def test_the_manager_delays_only_the_configured_term_through_a_reset() -> None:
    env = _env()
    manager = _manager(env)
    assert manager.get_obs_dims() == {"policy": 2}
    assert _step(env, manager, 1.0) == [[1.0, 1.0]] * 2
    assert _step(env, manager, 2.0) == [[1.0, 2.0]] * 2

    env.value = torch.full((NUM_ENVS, 1), 3.0)
    manager.new_frame()
    assert _rows(manager.step_terminal(torch.tensor([0]))) == [[2.0, 3.0]]  # still delayed
    manager.on_episode_start(torch.tensor([0]))
    env.value[0] = 9.0  # its new episode's state

    assert _rows(manager.step()) == [[9.0, 9.0], [2.0, 3.0]]


def test_an_explicit_reset_observation_refills_the_delay() -> None:
    env = _env()
    manager = _manager(env)
    _step(env, manager, 1.0)
    _step(env, manager, 2.0)

    manager.on_episode_start(torch.tensor([0]))
    env.value[0] = 9.0
    assert _rows(manager.step_reset(torch.tensor([0]))) == [[9.0, 9.0]]

    assert _step(env, manager, 3.0) == [[9.0, 3.0], [2.0, 3.0]]


def test_the_group_history_stacks_delayed_observations() -> None:
    env = _env()
    manager = _manager(env, history_length=2)
    for value in (1.0, 2.0):
        _step(env, manager, value)

    assert _step(env, manager, 3.0) == [[1.0, 2.0, 2.0, 3.0]] * 2


def uint8_image(env: Any) -> torch.Tensor:
    return env.image


def test_an_uncopied_image_keeps_its_dtype_and_is_not_overwritten_by_the_next_frame() -> None:
    env = _env()
    env.image = torch.full((NUM_ENVS, 2, 3, 3), 7, dtype=torch.uint8)  # a camera buffer, rewritten in place
    term = ObsTermCfg(func=f"{_HERE}:uint8_image", global_clip=False, copy=False, delay=_fixed(1))
    groups = {"camera": ObsGroupCfg(terms={"image": term}, concatenate=False)}
    manager = ObservationManager(ObservationManagerCfg(groups=groups), env, device="cpu")
    manager.new_frame()
    manager.step()
    env.image.fill_(8)
    manager.new_frame()
    group = manager.step()["camera"]
    assert isinstance(group, dict)

    assert group["image"].dtype == torch.uint8
    assert torch.equal(group["image"], torch.full_like(env.image, 7))
