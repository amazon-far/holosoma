from __future__ import annotations

from types import SimpleNamespace

import pytest

from holosoma.envs.base_task import base_task as base_task_module
from holosoma.envs.base_task.base_task import BaseTask

pytestmark = pytest.mark.no_sim


class _StopAtSimulatorError(Exception):
    pass


def _seeded_task(
    monkeypatch: pytest.MonkeyPatch, *, seed: int, world_size: int, rank: int, per_rank: bool = True
) -> BaseTask:
    """Run BaseTask initialization up to the simulator constructor and return the partly built task."""
    monkeypatch.setenv("WORLD_SIZE", str(world_size))
    monkeypatch.setenv("RANK", str(rank))
    monkeypatch.setenv("LOCAL_RANK", str(rank))

    def stop_at_simulator(**_kwargs: object) -> None:
        raise _StopAtSimulatorError

    monkeypatch.setattr(base_task_module, "get_class", lambda _target: stop_at_simulator)
    monkeypatch.setattr(base_task_module, "FullSimConfig", lambda **kwargs: SimpleNamespace(**kwargs))
    monkeypatch.setattr(base_task_module, "TerrainManager", lambda *_args: SimpleNamespace())
    monkeypatch.setattr(base_task_module, "RobotNameResolver", lambda *_args: SimpleNamespace())
    monkeypatch.setattr(base_task_module, "resolve_simulation_device", lambda *_args: "cpu")
    monkeypatch.setattr(base_task_module, "get_timestamp", lambda: "timestamp")
    monkeypatch.setattr(base_task_module, "get_experiment_dir", lambda *_args, **_kwargs: ".")

    config = SimpleNamespace(
        simulator=SimpleNamespace(
            _target_="test.Simulator",
            config=SimpleNamespace(name="test", sim=SimpleNamespace(fps=200, control_decimation_steps=4)),
        ),
        terrain=object(),
        robot=object(),
        training=SimpleNamespace(
            num_envs=2, seed=seed, headless=True, torch_deterministic=False, dr_seed_per_rank=per_rank
        ),
        logger=object(),
        scene=object(),
        sensors={},
        plugin={},
    )
    task = object.__new__(BaseTask)
    with pytest.raises(_StopAtSimulatorError):
        task._initialize_base_task(config)  # type: ignore[arg-type]
    return task


def test_each_rank_keys_domain_randomization_on_its_own_seed(monkeypatch: pytest.MonkeyPatch) -> None:
    seeds = {_seeded_task(monkeypatch, seed=7, world_size=4, rank=rank).dr_base_seed for rank in range(4)}

    assert seeds == {7, 8, 9, 10}


def test_single_process_runs_keep_the_configured_seed(monkeypatch: pytest.MonkeyPatch) -> None:
    task = _seeded_task(monkeypatch, seed=7, world_size=1, rank=0)

    assert task.dr_base_seed == 7


def test_by_default_every_rank_keys_domain_randomization_on_the_configured_seed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seeds = {
        _seeded_task(monkeypatch, seed=7, world_size=4, rank=rank, per_rank=False).dr_base_seed for rank in range(4)
    }

    assert seeds == {7}
