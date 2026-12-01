from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest

from holosoma.envs.base_task.base_task import _dr_base_seed
from holosoma.simulator.session import get_process_seed

pytestmark = pytest.mark.no_sim


def _config(seed: int, *, per_rank: bool) -> Any:
    return cast("Any", SimpleNamespace(training=SimpleNamespace(seed=seed, dr_seed_per_rank=per_rank)))


@pytest.mark.parametrize(("world_size", "rank", "expected"), [(1, 0, 7), (4, 0, 7), (4, 3, 10)])
def test_process_seed_is_the_seed_plus_the_global_rank(
    monkeypatch: pytest.MonkeyPatch, world_size: int, rank: int, expected: int
) -> None:
    monkeypatch.setenv("WORLD_SIZE", str(world_size))
    monkeypatch.setenv("RANK", str(rank))

    assert get_process_seed(_config(7, per_rank=False)) == expected


@pytest.mark.parametrize(("per_rank", "expected"), [(True, 10), (False, 7)])
def test_dr_seed_per_rank_selects_the_process_seed(
    monkeypatch: pytest.MonkeyPatch, per_rank: bool, expected: int
) -> None:
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setenv("RANK", "3")

    assert _dr_base_seed(_config(7, per_rank=per_rank)) == expected
