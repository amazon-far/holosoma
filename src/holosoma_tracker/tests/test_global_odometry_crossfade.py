"""The odometry bias channels and the bias-to-error-process cross-fade reproduce the reference.

``fixtures/global/odometry_crossfade_reference.npz`` holds clean observations, per-episode bias draws at several points
of the bias ramp, an error-process state, and the reference implementation's bias channels, cross-fade blend (weight
0.4, white noise excluded) and fade schedule.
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
from holosoma_tracker.terms.odometry import PoseDropoutWindows, crossfade_weight
from holosoma_tracker.terms.odometry_config import OdometryCrossfade, PoseDropoutModel

_DATA = Path(__file__).resolve().parent / "fixtures" / "global" / "odometry_crossfade_reference.npz"
REF = {k: torch.from_numpy(v) for k, v in np.load(_DATA).items()}
NUM_ENVS = REF["elen"].shape[0]
CROSSFADE = OdometryCrossfade(iterations=500)


def _env(weight: float) -> Any:
    process = SimpleNamespace(
        e_pos_w=REF["e_pos_w"], v_hat_w=REF["v_hat_w"], stale=torch.zeros(NUM_ENVS, dtype=torch.bool)
    )
    windows = PoseDropoutWindows(NUM_ENVS, "cpu", PoseDropoutModel())
    corruption = odometry_corruption(process, windows, CROSSFADE, weight)
    corruption.bias.resample(torch.arange(NUM_ENVS), REF["bias_uniforms"])
    return odometry_env(corruption, REF["body_quat"], REF["elen"])


@pytest.fixture(autouse=True)
def _clean_inputs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(global_odometry, "future_root_position_delta", lambda *_: REF["clean_dense"])
    monkeypatch.setattr(global_odometry, "future_root_orientation", lambda *_: REF["clean_ori"])
    monkeypatch.setattr(global_odometry, "base_lin_vel", lambda *_: REF["clean_vel"])
    monkeypatch.setattr(SparseKeypointTargets, "read", lambda *_, **__: REF["clean_poses"])
    monkeypatch.setattr(SparseKeypointTargets, "visibility", lambda _: REF["visibility"])


CHANNELS = [
    ("dense_root_pos", global_odometry.OdometryRootPositionDelta),
    ("base_lin_vel", global_odometry.OdometryBaseLinVel),
    ("dense_root_ori", global_odometry.OdometryRootOrientation),
    ("sparse_poses", global_odometry.OdometrySparseKeypointTargets),
]


@pytest.mark.parametrize(("weight", "prefix"), [(0.0, "bias"), (0.4, "blend")])
@pytest.mark.parametrize(("channel", "cls"), CHANNELS, ids=[c[0] for c in CHANNELS])
def test_channel_matches_reference(channel: str, cls: type, weight: float, prefix: str) -> None:
    # Weight 0: the bias channel alone; 0.4: the cross-fade blend of the bias and the error process.
    env = _env(weight)
    torch.testing.assert_close(odometry_term(cls, env).read(env), REF[f"{prefix}/{channel}"], rtol=1e-5, atol=1e-6)


def test_crossfade_schedule_matches_reference() -> None:
    weights = [crossfade_weight(CROSSFADE, int(steps)) for steps in REF["schedule/steps"]]
    torch.testing.assert_close(torch.tensor(weights, dtype=torch.float32), REF["schedule/weight"].float())
    assert crossfade_weight(OdometryCrossfade(iterations=0), 0) == 1.0


@pytest.mark.parametrize(
    ("cls", "magnitude"),
    [(global_odometry.OdometryRootOrientation, 0.05), (global_odometry.OdometryBaseLinVel, 1.0)],
)
def test_white_noise_fades_out(cls: type, magnitude: float) -> None:
    generator = torch.Generator().manual_seed(0)
    obs = torch.zeros(NUM_ENVS, 3)
    for weight in (0.0, 0.5, 1.0):
        noisy = odometry_term(cls, _env(weight)).generate_noise(obs, generator)
        assert noisy.abs().max() <= (1.0 - weight) * magnitude + 1e-7
        assert (noisy.abs().max() > 0) == (weight < 1.0)


def test_keypoint_noise_covers_every_pose() -> None:
    term = odometry_term(global_odometry.OdometrySparseKeypointTargets, _env(0.0))
    noisy = term.generate_noise(torch.zeros(NUM_ENVS, 270), torch.Generator().manual_seed(0))
    assert noisy.abs().max() > 0 and bool((noisy.abs() <= CROSSFADE.keypoint_noise).all())
