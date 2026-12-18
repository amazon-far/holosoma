"""Simulation-only frames avoid data-dependent reset selection when no terms exist."""

from __future__ import annotations

from collections import Counter
from types import SimpleNamespace
from typing import Any, cast

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from holosoma.config_types.robot import RobotConfig
from holosoma.config_types.termination import TerminationManagerCfg, TerminationTermCfg
from holosoma.envs.base_task.base_task import BaseTask
from holosoma.envs.simulation_task import SimulationTask
from holosoma.managers.termination import TerminationManager
from holosoma.managers.termination.base import TIMEOUT_REASON


class _Operators(TorchDispatchMode):
    def __init__(self) -> None:
        super().__init__()
        self.calls: Counter[str] = Counter()

    def __torch_dispatch__(
        self, func: Any, types: tuple[type, ...], args: tuple[Any, ...] = (), kwargs: dict[str, Any] | None = None
    ) -> Any:
        self.calls[str(func)] += 1
        return func(*args, **({} if kwargs is None else kwargs))


def _failures(env: BaseTask) -> torch.Tensor:
    return torch.tensor([False, True, False], device=env.device)


def _timeouts(env: BaseTask) -> torch.Tensor:
    return torch.tensor([False, False, True], device=env.device)


def _outcomes(env: BaseTask) -> dict[str, torch.Tensor]:
    return {"success": torch.tensor([True, False, False]), "failure": torch.tensor([False, True, False])}


def _task(cfg: TerminationManagerCfg) -> SimulationTask:
    task = object.__new__(SimulationTask)
    task.num_envs = 3
    task.device = "cpu"
    task.robot_config = cast("RobotConfig", SimpleNamespace(default_dof_positions=dict))
    task.dof_names = []
    task._init_buffers()
    task.termination_manager = TerminationManager(cfg, task, task.device)
    return task


def test_without_terms_frames_clear_masks_without_reset_selection() -> None:
    task = _task(TerminationManagerCfg())
    task.reset_buf.fill_(1)
    task.episode_end_reason_masks = {TIMEOUT_REASON: torch.ones(3, dtype=torch.bool)}
    with _Operators() as operations:
        task._check_termination()
        ids = task._get_reset_env_ids()

    # nonzero() is a host sync on CUDA; without terms the empty result is known.
    assert operations.calls["aten.nonzero.default"] == 0
    assert ids.dtype == torch.long and ids.numel() == 0
    assert task.reset_buf.tolist() == [0, 0, 0]
    assert task.time_out_buf.tolist() == [False, False, False]


def test_terms_and_requests_set_resets_timeouts_and_reasons() -> None:
    cfg = TerminationManagerCfg(
        terms={
            "failure": TerminationTermCfg(func=f"{__name__}:_failures"),
            "timeout": TerminationTermCfg(func=f"{__name__}:_timeouts", is_timeout=True),
            "outcome": TerminationTermCfg(func=f"{__name__}:_outcomes"),
        }
    )
    task = _task(cfg)
    task.request_episode_end(torch.tensor([0]), reasons=("clip_end",))

    task._check_termination()

    assert task._get_reset_env_ids().tolist() == [0, 1, 2]
    assert task.reset_buf.tolist() == [1, 1, 1]
    assert task.time_out_buf.tolist() == [False, False, True]
    assert task.episode_end_mask_for("clip_end").tolist() == [True, False, False]
    assert task.episode_end_mask_for("success").tolist() == [True, False, False]
    assert task.episode_end_mask_for("failure").tolist() == [False, True, False]

    task._check_termination()  # requests last one frame
    assert task.episode_end_mask_for("clip_end").tolist() == [False, False, False]


def test_plugin_requests_end_episodes_without_termination_terms() -> None:
    task = _task(TerminationManagerCfg())
    task.request_episode_end(torch.tensor([False, False, True]))

    task._check_termination()

    assert task._get_reset_env_ids().tolist() == [2]


def test_held_envs_report_done_on_frames_without_requests() -> None:
    task = _task(TerminationManagerCfg())
    task.all_envs_reset_together = True
    task._episode_open = torch.ones(3, dtype=torch.bool)
    task.request_episode_end(torch.tensor([2]), reasons=("ended",))
    task._check_termination()
    task._episode_open[2] = False  # held: its episode ended, others are open

    task._check_termination()

    assert task.reset_buf.tolist() == [0, 0, 1]
    assert task.episode_end_mask_for("ended").tolist() == [False, False, True]
