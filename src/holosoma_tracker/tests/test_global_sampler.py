"""``FailureAdaptiveSampler`` against reference values.

``fixtures/global/sampler_reference.npz`` holds counters and probabilities produced by the code that trained the
released Holosoma-Global checkpoint, for a 40-motion corpus with a per-motion prior, an 8-entry active pool (with a
repeated motion) and 50 steps of recorded exposure/failures. The sampler must reproduce them exactly.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from holosoma_tracker.command.config import FailureAdaptiveSamplerConfig
from holosoma_tracker.command.global_sampler import FailureAdaptiveSampler

REFERENCE = Path(__file__).resolve().parent / "fixtures" / "global" / "sampler_reference.npz"


def _sampler(lengths: list[int], **overrides: object) -> FailureAdaptiveSampler:
    cfg = FailureAdaptiveSamplerConfig(**overrides)  # type: ignore[arg-type]
    return FailureAdaptiveSampler(torch.tensor(lengths), cfg, "cpu")


def test_matches_reference_implementation() -> None:
    ref = {key: torch.from_numpy(value) for key, value in np.load(REFERENCE).items()}
    sampler = FailureAdaptiveSampler(
        ref["motion_lengths"], FailureAdaptiveSamplerConfig(active_pool_size=8), "cpu", ref["motion_prior"]
    )
    sampler.set_pool(ref["pool"])
    for motion_ids, frames, failed in zip(
        ref["record_motion_ids"], ref["record_frames"], ref["record_failed"], strict=False
    ):
        sampler.record(motion_ids, frames, failed)
    sampler.refresh_probabilities()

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
    sampler.refresh_probabilities()
    torch.manual_seed(0)
    motion_ids, frames = sampler.sample(4000)
    in_failed_bin = (motion_ids == 1) & (frames >= 50)
    assert in_failed_bin.float().mean() > 0.7


def test_uniform_share_keeps_every_bin_reachable() -> None:
    sampler = _sampler([100, 100])
    for _ in range(100):
        sampler.record(torch.tensor([0]), torch.tensor([0]), torch.tensor([True]))
    sampler.refresh_probabilities()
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
    assert sampler.pool_motion_ids.numel() == 4
    assert set(sampler.bin_motion_ids[sampler.pool_bin_ids].tolist()) <= set(sampler.pool_motion_ids.tolist())
    motion_ids, _ = sampler.sample(200)
    assert set(motion_ids.tolist()) <= set(sampler.pool_motion_ids.tolist())


def test_small_corpus_uses_every_motion() -> None:
    sampler = _sampler([50] * 3, active_pool_size=8)
    assert sampler.pool_motion_ids.tolist() == [0, 1, 2]


def test_step_schedule() -> None:
    sampler = _sampler(
        [50] * 10, active_pool_size=4, probability_refresh_interval_steps=2, pool_resample_interval_steps=3
    )
    sampler.record(torch.tensor([0]), torch.tensor([0]), torch.tensor([True]))
    before = sampler.bin_probabilities.clone()
    sampler.step()
    torch.testing.assert_close(sampler.bin_probabilities, before)
    sampler.step()
    assert not torch.allclose(sampler.bin_probabilities, before)


def test_prior_only_scales_the_pool_draw() -> None:
    lengths = torch.tensor([50, 50])
    cfg = FailureAdaptiveSamplerConfig()
    sampler = FailureAdaptiveSampler(lengths, cfg, "cpu", motion_prior=torch.tensor([1.0, 3.0]))
    torch.testing.assert_close(sampler.motion_probabilities, torch.tensor([0.25, 0.75]))
    torch.testing.assert_close(sampler.pool_bin_probabilities, torch.tensor([0.5, 0.5]))


def test_state_dict_round_trip() -> None:
    sampler = _sampler([80, 40])
    sampler.record(torch.tensor([0, 1]), torch.tensor([60, 5]), torch.tensor([True, False]))
    sampler.steps = 7
    restored = _sampler([80, 40])
    restored.load_state_dict(sampler.state_dict())
    torch.testing.assert_close(restored.bin_failures, sampler.bin_failures)
    assert restored.steps == 7
    with pytest.raises(ValueError, match="different motion set"):
        _sampler([80, 41]).load_state_dict(sampler.state_dict())


def test_rejects_invalid_lengths() -> None:
    with pytest.raises(ValueError, match="positive"):
        _sampler([10, 0])
