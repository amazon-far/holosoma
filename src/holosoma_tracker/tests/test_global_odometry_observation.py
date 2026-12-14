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
from _helpers import odometry_corruption, odometry_env, odometry_term

from holosoma_tracker.terms import global_odometry
from holosoma_tracker.terms.global_observation import SparseKeypointTargets
from holosoma_tracker.terms.odometry import PoseDropoutWindows
from holosoma_tracker.terms.odometry_config import OdometryCrossfade, PoseDropoutModel

_DATA = Path(__file__).resolve().parent / "fixtures" / "global" / "odometry_observation_reference.npz"
REF = {k: torch.from_numpy(v) for k, v in np.load(_DATA).items()}
NUM_ENVS = REF["active"].shape[0]


def _env() -> Any:
    process = SimpleNamespace(e_pos_w=REF["e_pos_w"], v_hat_w=REF["v_hat_w"], stale=REF["stale"])
    windows = PoseDropoutWindows(NUM_ENVS, "cpu", PoseDropoutModel())
    windows.active, windows.belief = REF["active"].clone(), REF["belief"].clone()
    windows.drift, windows.vel_bias, windows.vel_white = REF["drift"], REF["vel_bias"], REF["vel_white"]
    # Cross-fade complete: the error process only.
    corruption = odometry_corruption(process, windows, OdometryCrossfade(), 1.0)
    return odometry_env(corruption, REF["body_quat"], torch.zeros(NUM_ENVS, dtype=torch.long))


@pytest.mark.parametrize(
    ("clean_input", "clean", "cls", "expected"),
    [
        ("future_root_position_delta", REF["clean_dense"], global_odometry.OdometryRootPositionDelta, "dense"),
        ("base_lin_vel", torch.zeros(NUM_ENVS, 3), global_odometry.OdometryBaseLinVel, "base_lin_vel"),
    ],
    ids=["root_position_delta", "base_lin_vel"],
)
def test_dense_channel_matches_reference(
    monkeypatch: pytest.MonkeyPatch, clean_input: str, clean: torch.Tensor, cls: type, expected: str
) -> None:
    monkeypatch.setattr(global_odometry, clean_input, lambda *_: clean)
    env = _env()
    torch.testing.assert_close(odometry_term(cls, env).read(env), REF[expected], rtol=1e-5, atol=1e-6)


def test_pose_validity() -> None:
    torch.testing.assert_close(global_odometry.pose_validity(_env()), REF["validity"])


def test_sparse_keypoints(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(SparseKeypointTargets, "read", lambda *_, **__: REF["clean_poses"])
    monkeypatch.setattr(SparseKeypointTargets, "visibility", lambda _: REF["visibility"])
    env = _env()
    term = odometry_term(global_odometry.OdometrySparseKeypointTargets, env)
    torch.testing.assert_close(term.read(env), REF["sparse_poses"], rtol=1e-5, atol=1e-6)
