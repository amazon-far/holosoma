"""The odometry-corrupted Holosoma-Global observations reproduce the reference implementation.

``fixtures/global/odometry_observation_reference.npz`` holds clean observations, an odometry error state (position
error, velocity estimate), pose-dropout window states (zeroed, belief and no window, with and without stale estimates)
and the corrupted observations the reference implementation computed.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from holosoma.config_types.observation import ObsTermCfg
from holosoma.managers.command.terms.wbt import MotionCommand
from holosoma_tracker.config_values.tracking_recipe import TRACKED_BODIES
from holosoma_tracker.terms import global_odometry
from holosoma_tracker.terms.global_observation import DEFAULT_KEYPOINT_BODIES, SparseKeypointTargets
from holosoma_tracker.terms.odometry import OdometryBias, OdometryCorruption, PoseDropoutWindows
from holosoma_tracker.terms.odometry_config import OdometryCrossfade, PoseDropoutModel

_DATA = Path(__file__).resolve().parent / "fixtures" / "global" / "odometry_observation_reference.npz"
REF = {k: torch.from_numpy(v) for k, v in np.load(_DATA).items()}
NUM_ENVS = REF["active"].shape[0]


class _Command(MotionCommand):
    def __init__(self) -> None:
        pass

    @property
    def robot_body_quat_w(self) -> torch.Tensor:
        return REF["body_quat"]

    @property
    def robot_ref_quat_w(self) -> torch.Tensor:
        return REF["body_quat"][:, 0]


def _env() -> Any:
    corruption: Any = OdometryCorruption.__new__(OdometryCorruption)
    corruption.process = SimpleNamespace(e_pos_w=REF["e_pos_w"], v_hat_w=REF["v_hat_w"], stale=REF["stale"])
    windows = PoseDropoutWindows(NUM_ENVS, "cpu", PoseDropoutModel())
    windows.active, windows.belief = REF["active"].clone(), REF["belief"].clone()
    windows.drift, windows.vel_bias, windows.vel_white = REF["drift"], REF["vel_bias"], REF["vel_white"]
    corruption.windows = windows
    corruption.crossfade = OdometryCrossfade()
    corruption.bias = OdometryBias(NUM_ENVS, "cpu", corruption.crossfade.bias)
    corruption.fade_weight = lambda: 1.0  # cross-fade complete: error process only
    command = _Command()
    return SimpleNamespace(
        num_envs=NUM_ENVS,
        episode_length_buf=torch.zeros(NUM_ENVS, dtype=torch.long),
        simulator=SimpleNamespace(base_quat=REF["body_quat"][:, 0]),
        command_manager=SimpleNamespace(get_state=lambda _: command),
        randomization_manager=SimpleNamespace(get_state=lambda _: corruption),
    )


def _term(cls: Any, env: Any) -> Any:
    term = cls.__new__(cls)
    term.cfg, term.env = ObsTermCfg(func="unused"), env
    return term


def test_root_position_delta(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(global_odometry, "future_root_position_delta", lambda *_: REF["clean_dense"])
    env = _env()
    out = _term(global_odometry.OdometryRootPositionDelta, env).read(env)
    torch.testing.assert_close(out, REF["dense"], rtol=1e-5, atol=1e-6)


def test_base_lin_vel(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(global_odometry, "base_lin_vel", lambda *_: torch.zeros(NUM_ENVS, 3))
    env = _env()
    out = _term(global_odometry.OdometryBaseLinVel, env).read(env)
    torch.testing.assert_close(out, REF["base_lin_vel"], rtol=1e-5, atol=1e-6)


def test_pose_validity() -> None:
    torch.testing.assert_close(global_odometry.pose_validity(_env()), REF["validity"])


def test_sparse_keypoints(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(SparseKeypointTargets, "read", lambda *_, **__: REF["clean_poses"])
    monkeypatch.setattr(SparseKeypointTargets, "visibility", lambda _: REF["visibility"])
    term: Any = _term(global_odometry.OdometrySparseKeypointTargets, None)
    term.frame_offsets, term.keypoint_names = (0, 2, 4, 6, 8), list(DEFAULT_KEYPOINT_BODIES)
    term._body_ids = torch.tensor([TRACKED_BODIES.index(body) for body in DEFAULT_KEYPOINT_BODIES.values()])
    torch.testing.assert_close(term.read(_env()), REF["sparse_poses"], rtol=1e-5, atol=1e-6)
