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

from holosoma.config_types.observation import ObsTermCfg
from holosoma.managers.command.terms.wbt import MotionCommand
from holosoma_tracker.config_values.tracking_recipe import TRACKED_BODIES
from holosoma_tracker.terms import global_odometry
from holosoma_tracker.terms.global_observation import DEFAULT_KEYPOINT_BODIES, SparseKeypointTargets
from holosoma_tracker.terms.odometry import OdometryBias, OdometryCorruption, PoseDropoutWindows, crossfade_weight
from holosoma_tracker.terms.odometry_config import OdometryCrossfade, PoseDropoutModel

_DATA = Path(__file__).resolve().parent / "fixtures" / "global" / "odometry_crossfade_reference.npz"
REF = {k: torch.from_numpy(v) for k, v in np.load(_DATA).items()}
NUM_ENVS = REF["elen"].shape[0]
CROSSFADE = OdometryCrossfade(iterations=500)


class _Command(MotionCommand):
    def __init__(self) -> None:
        pass

    @property
    def robot_body_quat_w(self) -> torch.Tensor:
        return REF["body_quat"]

    @property
    def robot_ref_quat_w(self) -> torch.Tensor:
        return REF["body_quat"][:, 0]


def _env(weight: float) -> Any:
    corruption: Any = OdometryCorruption.__new__(OdometryCorruption)
    corruption.crossfade = CROSSFADE
    corruption.process = SimpleNamespace(
        e_pos_w=REF["e_pos_w"], v_hat_w=REF["v_hat_w"], stale=torch.zeros(NUM_ENVS, dtype=torch.bool)
    )
    corruption.windows = PoseDropoutWindows(NUM_ENVS, "cpu", PoseDropoutModel())
    corruption.bias = OdometryBias(NUM_ENVS, "cpu", CROSSFADE.bias)
    corruption.bias.resample(torch.arange(NUM_ENVS), REF["bias_uniforms"])
    corruption.fade_weight = lambda: weight
    command = _Command()
    return SimpleNamespace(
        num_envs=NUM_ENVS,
        simulator=SimpleNamespace(base_quat=REF["body_quat"][:, 0]),
        episode_length_buf=REF["elen"],
        command_manager=SimpleNamespace(get_state=lambda _: command),
        randomization_manager=SimpleNamespace(get_state=lambda _: corruption),
    )


@pytest.fixture(autouse=True)
def _clean_inputs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(global_odometry, "future_root_position_delta", lambda *_: REF["clean_dense"])
    monkeypatch.setattr(global_odometry, "future_root_orientation", lambda *_: REF["clean_ori"])
    monkeypatch.setattr(global_odometry, "base_lin_vel", lambda *_: REF["clean_vel"])
    monkeypatch.setattr(SparseKeypointTargets, "read", lambda *_, **__: REF["clean_poses"])
    monkeypatch.setattr(SparseKeypointTargets, "visibility", lambda _: REF["visibility"])


def _term(cls: Any, env: Any) -> Any:
    term = cls.__new__(cls)
    term.cfg, term.env = ObsTermCfg(func="unused"), env
    if issubclass(cls, global_odometry.OdometrySparseKeypointTargets):
        term.frame_offsets, term.keypoint_names = (0, 2, 4, 6, 8), list(DEFAULT_KEYPOINT_BODIES)
        term._body_ids = torch.tensor([TRACKED_BODIES.index(body) for body in DEFAULT_KEYPOINT_BODIES.values()])
    return term


CHANNELS = [
    ("dense_root_pos", global_odometry.OdometryRootPositionDelta),
    ("base_lin_vel", global_odometry.OdometryBaseLinVel),
    ("dense_root_ori", global_odometry.OdometryRootOrientation),
    ("sparse_poses", global_odometry.OdometrySparseKeypointTargets),
]


@pytest.mark.parametrize(("channel", "cls"), CHANNELS, ids=[c[0] for c in CHANNELS])
def test_bias_channel_matches_reference(channel: str, cls: type) -> None:
    env = _env(0.0)
    torch.testing.assert_close(_term(cls, env).read(env), REF[f"bias/{channel}"], rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize(("channel", "cls"), CHANNELS, ids=[c[0] for c in CHANNELS])
def test_crossfade_blend_matches_reference(channel: str, cls: type) -> None:
    env = _env(0.4)
    torch.testing.assert_close(_term(cls, env).read(env), REF[f"blend/{channel}"], rtol=1e-5, atol=1e-6)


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
        noisy = _term(cls, _env(weight)).generate_noise(obs, generator)
        assert noisy.abs().max() <= (1.0 - weight) * magnitude + 1e-7
        assert (noisy.abs().max() > 0) == (weight < 1.0)


def test_keypoint_noise_covers_every_pose() -> None:
    term = _term(global_odometry.OdometrySparseKeypointTargets, _env(0.0))
    noisy = term.generate_noise(torch.zeros(NUM_ENVS, 270), torch.Generator().manual_seed(0))
    assert noisy.abs().max() > 0 and bool((noisy.abs() <= CROSSFADE.keypoint_noise).all())
