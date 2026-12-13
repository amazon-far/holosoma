"""``FailureAdaptiveSampler`` and the schedule ``GlobalMotionCommand`` runs it on, against reference values.

``fixtures/global/sampler_reference.npz`` holds counters and probabilities produced by the code that trained the
released Holosoma-Global checkpoint, for a 40-motion corpus with a per-motion prior, an 8-entry active pool (with a
repeated motion) and 50 steps of recorded exposure/failures. The sampler must reproduce them exactly.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from holosoma_tracker.command.config import FailureAdaptiveSamplerConfig
from holosoma_tracker.command.global_motion_command import GlobalMotionCommand
from holosoma_tracker.command.sampler import FailureAdaptiveSampler

REFERENCE = Path(__file__).resolve().parent / "fixtures" / "global" / "sampler_reference.npz"


def _command(lengths: list[int] | torch.Tensor, prior: torch.Tensor | None = None, **overrides: Any) -> Any:
    """A ``GlobalMotionCommand`` holding only its sampler (built from ``FailureAdaptiveSamplerConfig(**overrides)``)
    and an active pool drawn from it."""
    cfg = FailureAdaptiveSamplerConfig(**overrides)
    command: Any = object.__new__(GlobalMotionCommand)
    command.device = "cpu"
    command.motion_cfg = SimpleNamespace(failure_adaptive_sampler=cfg)
    command.clip_lengths = torch.as_tensor(lengths)
    command.sampler = FailureAdaptiveSampler(
        command.clip_lengths,
        bin_size_frames=cfg.bin_size_frames,
        uniform_ratio=cfg.uniform_ratio,
        failure_rate_max_over_mean=cfg.failure_rate_max_over_mean,
        initial_count=cfg.initial_count,
        pre_failure_window_frames=cfg.pre_failure_window_frames,
        device="cpu",
        motion_prior=prior,
    )
    command._sampler_steps = 0
    command.reloads = 0
    command._reload_pool = lambda: setattr(command, "reloads", command.reloads + 1)
    command._redraw_frozen_frames = lambda: None
    command._redraw_pool()
    return command


def _sampler(lengths: list[int], **overrides: Any) -> FailureAdaptiveSampler:
    sampler: FailureAdaptiveSampler = _command(lengths, **overrides).sampler
    return sampler


def test_matches_reference_implementation() -> None:
    ref = {key: torch.from_numpy(value) for key, value in np.load(REFERENCE).items()}
    sampler = _command(ref["motion_lengths"], ref["motion_prior"], active_pool_size=8).sampler
    sampler.set_pool(ref["pool"])
    for motion_ids, frames, failed in zip(
        ref["record_motion_ids"], ref["record_frames"], ref["record_failed"], strict=False
    ):
        sampler.record(motion_ids, frames, failed)
    sampler.refresh()

    torch.testing.assert_close(sampler.bin_exposures, ref["bin_exposures"], rtol=0, atol=0)
    torch.testing.assert_close(sampler.bin_failures, ref["bin_failures"], rtol=0, atol=0)
    torch.testing.assert_close(sampler.bin_probabilities, ref["bin_probabilities"], rtol=0, atol=0)
    torch.testing.assert_close(sampler.motion_probabilities, ref["motion_probabilities"], rtol=0, atol=0)
    torch.testing.assert_close(sampler.pool_bin_probabilities, ref["pool_bin_probabilities"], rtol=0, atol=0)


def test_bin_layout() -> None:
    sampler = _sampler([120, 50, 1])
    assert sampler.bins_per_motion.tolist() == [3, 1, 1]
    assert sampler.bin_frame_counts.tolist() == [50, 50, 20, 50, 1]
    assert sampler.bin_motion_ids.tolist() == [0, 0, 0, 1, 2]


def test_initial_distribution_weights_bins_by_frames_over_bin_count() -> None:
    sampler = _sampler([120, 50])
    # All failure rates equal the pseudo-count ratio, so only the sequence weights remain.
    expected = torch.tensor([50 / 3, 50 / 3, 20 / 3, 50.0])
    torch.testing.assert_close(sampler.bin_probabilities, expected / expected.sum())


def test_failures_attract_samples() -> None:
    sampler = _sampler([100, 100], pre_failure_window_frames=1)
    for _ in range(20):
        sampler.record(torch.tensor([1]), torch.tensor([75]), torch.tensor([True]))
        sampler.record(torch.tensor([0]), torch.tensor([10]), torch.tensor([False]))
    sampler.refresh()
    torch.manual_seed(0)
    entries, frames = sampler.sample(4000)
    assert sampler.pool_clip_ids is not None
    in_failed_bin = (sampler.pool_clip_ids[entries] == 1) & (frames >= 50)
    assert in_failed_bin.float().mean() > 0.7


def test_uniform_share_keeps_every_bin_reachable() -> None:
    sampler = _sampler([100, 100])
    for _ in range(100):
        sampler.record(torch.tensor([0]), torch.tensor([0]), torch.tensor([True]))
    sampler.refresh()
    assert torch.all(sampler.pool_bin_probabilities >= 0.1 / 4 * 0.5 - 1e-6)


def test_pre_failure_window_moves_frames_back_but_not_before_zero() -> None:
    sampler = _sampler([60], pre_failure_window_frames=30)
    torch.manual_seed(0)
    _, frames = sampler.sample(5000)
    assert frames.min().item() == 0
    assert frames.max().item() < 60
    assert frames.float().mean().item() < 29.5 - 5.0  # uniform mean minus a ~14.5-frame back-off


def test_pool_is_drawn_with_replacement_from_the_motion_marginal() -> None:
    sampler = _sampler([50] * 10, active_pool_size=4)
    pool = sampler.pool_clip_ids
    assert pool is not None and pool.numel() == 4
    assert set(sampler.bin_motion_ids[sampler.pool_bin_ids].tolist()) <= set(pool.tolist())
    entries, _ = sampler.sample(200)
    assert set(pool[entries].tolist()) <= set(pool.tolist())


def test_small_corpus_uses_every_motion() -> None:
    pool = _sampler([50] * 3, active_pool_size=8).pool_clip_ids
    assert pool is not None and pool.tolist() == [0, 1, 2]


def test_step_schedule() -> None:
    command = _command(
        [50] * 10, active_pool_size=4, probability_refresh_interval_steps=2, pool_resample_interval_steps=3
    )
    sampler = command.sampler
    sampler.record(torch.tensor([0]), torch.tensor([0]), torch.tensor([True]))
    before = sampler.bin_probabilities.clone()
    command._advance_sampler_schedule()
    torch.testing.assert_close(sampler.bin_probabilities, before)
    command._advance_sampler_schedule()
    assert not torch.allclose(sampler.bin_probabilities, before)
    assert command.reloads == 0
    command._advance_sampler_schedule()
    assert command.reloads == 1


def test_prior_only_scales_the_pool_draw() -> None:
    sampler = _command([50, 50], torch.tensor([1.0, 3.0])).sampler
    torch.testing.assert_close(sampler.motion_probabilities, torch.tensor([0.25, 0.75]))
    torch.testing.assert_close(sampler.pool_bin_probabilities, torch.tensor([0.5, 0.5]))


def test_state_dict_round_trip() -> None:
    command = _command([80, 40])
    command.sampler.record(torch.tensor([0, 1]), torch.tensor([60, 5]), torch.tensor([True, False]))
    command._sampler_steps = 7
    restored = _command([80, 40])
    restored.load_state_dict(command.state_dict())
    torch.testing.assert_close(restored.sampler.bin_failures, command.sampler.bin_failures)
    assert restored._sampler_steps == 7
    with pytest.raises(ValueError, match="different motion set"):
        _command([80, 41]).load_state_dict(command.state_dict())


def test_rejects_invalid_lengths() -> None:
    with pytest.raises(ValueError, match="positive"):
        _sampler([10, 0])
