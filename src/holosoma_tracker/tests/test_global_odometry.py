"""The odometry error process and pose-dropout windows reproduce the reference implementation.

``fixtures/global/odometry_reference.npz`` holds trajectories produced by the implementation the released
Holosoma-Global with Super Odometry checkpoint was trained with, together with every random draw it made: the error
process over 300 steps for 8 envs (measured error preset, heavy tails, stale events, resets and a teleport), and the
pose-dropout window machine over 400 steps (resets of env subsets included). Fed the same draws, the release code must
produce the same states.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from holosoma.config_types.randomization import RandomizationTermCfg
from holosoma_tracker.terms.odometry import OdometryBias, OdometryCorruption, OdometryErrorProcess, PoseDropoutWindows
from holosoma_tracker.terms.odometry_config import (
    MEASURED_ODOMETRY_ERROR,
    OdometryBiasModel,
    OdometryCrossfade,
    OdometryErrorModel,
    PoseDropoutModel,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "global"
REFERENCE = dict(np.load(FIXTURES / "odometry_reference.npz").items())


def _tensor(key: str) -> torch.Tensor:
    return torch.from_numpy(REFERENCE[key])


def _params(key: str) -> dict:
    return {k: tuple(v) if isinstance(v, list) else v for k, v in json.loads(str(REFERENCE[key])).items()}


def test_error_process_matches_reference() -> None:
    params = _params("process/model")
    dt = params.pop("dt")
    model = OdometryErrorModel(**params)
    pos, vel, elen = _tensor("process/pos"), _tensor("process/vel"), _tensor("process/elen")
    u, w, g = _tensor("process/u"), _tensor("process/w"), _tensor("process/g")
    process = OdometryErrorProcess(pos.shape[1], "cpu", dt, model)
    for t in range(pos.shape[0]):
        if t in (120, 200):
            process.resample(torch.tensor([1, 4]) if t == 120 else torch.tensor([0, 7]))
        process.update(pos[t], vel[t], elen[t], episode_uniforms=u[t], stale_uniforms=w[t], step_gaussians=g[t])
        torch.testing.assert_close(process.e_pos_w, _tensor("process/e_pos")[t], rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(process.v_hat_w, _tensor("process/v_hat")[t], rtol=1e-5, atol=1e-6)
        assert torch.equal(process.stale, _tensor("process/stale")[t])
    assert bool(_tensor("process/stale").any())  # the trajectory exercises stale events


def test_error_process_is_exact_zero_without_noise() -> None:
    process = OdometryErrorProcess(3, "cpu", 0.02, OdometryErrorModel())
    for step in range(5):
        pos = torch.full((3, 3), 0.1 * step)
        process.update(
            pos,
            torch.ones(3, 3),
            torch.full((3,), step),
            episode_uniforms=torch.rand(3, 5),
            stale_uniforms=None,
            step_gaussians=torch.randn(3, 12),
        )
        assert torch.equal(process.e_pos_w, torch.zeros(3, 3))
        torch.testing.assert_close(process.v_hat_w, torch.ones(3, 3))


def test_pose_dropout_windows_match_reference() -> None:
    model = PoseDropoutModel(**_params("windows/model"))
    draws, kinds, env_ids = _tensor("windows/draws"), _tensor("windows/kind"), _tensor("windows/env_ids")
    windows = PoseDropoutWindows(draws.shape[1], "cpu", model)
    for t in range(draws.shape[0]):
        if int(kinds[t]) == 0:
            ids = env_ids[t][env_ids[t] >= 0]
            windows.resample(ids, draws[t, : ids.numel(), :6])
        else:
            windows.step(draws[t])
        assert torch.equal(windows.active, _tensor("windows/active")[t]), t
        assert torch.equal(windows.active & windows.belief, _tensor("windows/active")[t] & _tensor("windows/belief")[t])
        torch.testing.assert_close(windows.drift, _tensor("windows/drift")[t], rtol=1e-5, atol=1e-7)
        torch.testing.assert_close(windows.vel_bias, _tensor("windows/vel_bias")[t], rtol=1e-5, atol=1e-7)
        assert torch.equal(windows.reanchor, _tensor("windows/reanchor")[t])
    assert bool(_tensor("windows/active").any())


def test_invalid_models_are_rejected() -> None:
    with pytest.raises(ValueError, match="vel_lag_alpha"):
        OdometryErrorProcess(1, "cpu", 0.02, OdometryErrorModel(vel_lag_alpha=1.0))
    with pytest.raises(ValueError, match="length_steps"):
        PoseDropoutWindows(1, "cpu", PoseDropoutModel(length_steps=(0, 5)))


def test_bias_ramps_in_over_the_episode() -> None:
    bias = OdometryBias(2, "cpu", OdometryBiasModel(strength=2.0))
    bias.resample(torch.arange(2), torch.ones(2, 7))  # every draw at its +range bound
    torch.testing.assert_close(bias.yaw, torch.full((2,), 0.4))
    torch.testing.assert_close(bias.vel_bias, torch.tensor([[0.4, 0.4, 0.1]] * 2))
    torch.testing.assert_close(bias.ramp(torch.tensor([0, 125, 250, 1000])), torch.tensor([0.0, 0.5, 1.0, 1.0]))


def test_crossfade_clock_survives_checkpoints() -> None:
    crossfade = OdometryCrossfade(iterations=500)
    term = OdometryCorruption(RandomizationTermCfg(func="unused", params={"crossfade": crossfade}), env=None)
    assert term.fade_weight() == 0.0
    term.load_state_dict({"train_steps": 250 * crossfade.steps_per_iteration})
    assert term.fade_weight() == 0.5
    restored = OdometryCorruption(RandomizationTermCfg(func="unused", params={"crossfade": crossfade}), env=None)
    restored.load_state_dict(term.state_dict())
    assert restored.fade_weight() == 0.5


def test_measured_error_and_bias_models_match_the_reference_settings() -> None:
    """``fixtures/global/odometry_reference_config.json``: the odometry settings of the reference implementation."""
    reference = json.loads((FIXTURES / "odometry_reference_config.json").read_text())
    error = {name: getattr(MEASURED_ODOMETRY_ERROR, name) for name in reference["error_model"]}
    assert json.loads(json.dumps(error)) == reference["error_model"]
    crossfade, crossfade_reference = OdometryCrossfade(), reference["crossfade"]
    assert {name: getattr(crossfade.bias, name) for name in crossfade_reference["bias"]} == crossfade_reference["bias"]
    noise = [name for name in crossfade_reference if name.endswith("_noise") or name == "steps_per_iteration"]
    assert {name: getattr(crossfade, name) for name in noise} == {name: crossfade_reference[name] for name in noise}
