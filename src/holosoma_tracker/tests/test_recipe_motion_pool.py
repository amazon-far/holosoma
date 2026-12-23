from __future__ import annotations

import dataclasses
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from _helpers import failure_adaptive_sampler

from holosoma.managers.command.terms.wbt import MotionCommand
from holosoma_tracker.command.config import FailureAdaptiveSamplerConfig
from holosoma_tracker.command.corpus import MotionCorpus, catalog_fingerprint, clip_key, read_catalog, read_clip_header
from holosoma_tracker.command.loader import TrackerMultiMotionLoader
from holosoma_tracker.command.motion_command import TrackerMotionCommand
from holosoma_tracker.command.rolling_pool import RollingMotionPool, retirement_quota, splice_pool
from holosoma_tracker.command.sampler import FailureAdaptiveSampler
from holosoma_tracker.config_values.recipe import holosoma_local_motion_config
from holosoma_tracker.envs.tracker_manager import TrackerTask

FPS = 10


def _write_clip(path: Path, values: list[float]) -> None:
    """A one-body, one-joint Holosoma motion NPZ whose joint position and pelvis x follow ``values``."""
    frames = len(values)
    joint_pos = np.zeros((frames, 8), dtype=np.float32)
    joint_pos[:, 7] = values
    body_pos_w = np.zeros((frames, 1, 3), dtype=np.float32)
    body_pos_w[:, 0, 0] = values
    body_quat_w = np.zeros((frames, 1, 4), dtype=np.float32)
    body_quat_w[:, 0, 0] = 1.0
    np.savez(
        path,
        fps=float(FPS),
        joint_pos=joint_pos,
        joint_vel=np.zeros((frames, 7), dtype=np.float32),
        body_pos_w=body_pos_w,
        body_quat_w=body_quat_w,
        body_lin_vel_w=np.zeros_like(body_pos_w),
        body_ang_vel_w=np.zeros_like(body_pos_w),
        body_names=np.array(["pelvis"]),
        joint_names=np.array(["joint"]),
    )


def _sampler(lengths: list[int], **overrides: Any) -> FailureAdaptiveSampler:
    return failure_adaptive_sampler(lengths, **{"pre_failure_window_frames": 1, **overrides})


def _install(sampler: FailureAdaptiveSampler, global_ids: list[int], mask: list[bool] | None = None) -> None:
    sampler.set_pool(torch.tensor(global_ids), None if mask is None else torch.tensor(mask))


# ---------------------------------------------------------------------------------------------------- corpus


def test_clip_keys_drop_the_source_namespace() -> None:
    assert clip_key("amass--walk1_subject1.npz") == "walk1_subject1"
    assert clip_key("walk1.npz") == "walk1"


def test_catalog_is_sorted_and_deduplicated(tmp_path: Path) -> None:
    catalog = tmp_path / "catalog.txt"
    catalog.write_text("# corpus\nb.npz\n\na.npz\nb.npz\n", encoding="utf-8")
    assert read_catalog(catalog) == ["a.npz", "b.npz"]
    catalog.write_text("sub/a.npz\n", encoding="utf-8")
    with pytest.raises(ValueError, match="file names"):
        read_catalog(catalog)


def test_catalog_fingerprint_is_pinned() -> None:
    # Checkpointed sampler counters are tied to this digest; it must not change.
    assert catalog_fingerprint(["a.npz", "b.npz", "c.npz"]) == 7582990737494357902


def test_corpus_scan_reads_frame_counts_from_the_headers(tmp_path: Path) -> None:
    _write_clip(tmp_path / "b.npz", [0.0] * 4)
    _write_clip(tmp_path / "a.npz", [0.0] * 7)
    assert read_clip_header(tmp_path / "a.npz") == (7, float(FPS))
    (tmp_path / "._a.npz").write_bytes(b"resource fork")
    corpus = MotionCorpus.scan(str(tmp_path), "", expected_fps=FPS, device="cpu")
    assert corpus.names == ("a.npz", "b.npz")
    assert corpus.motion_lengths.tolist() == [7, 4]
    assert corpus.fingerprint == catalog_fingerprint(["a.npz", "b.npz"])
    with pytest.raises(ValueError, match="Hz"):
        MotionCorpus.scan(str(tmp_path), "", expected_fps=50, device="cpu")


def test_recipient_regex_matches_locomotion_clip_names() -> None:
    corpus = MotionCorpus(
        root="",
        names=("a--walk_forward_01.npz", "a--cartwheel.npz", "b--Standing_idle.npz", "b--walkover.npz"),
        motion_lengths=torch.ones(4, dtype=torch.long),
        fingerprint=0,
    )
    regex = holosoma_local_motion_config.upper_body_replacement_recipient_filename_regex
    assert corpus.recipient_mask(regex) == [True, False, True, False]


# ---------------------------------------------------------------------------------------------------- sampler


def test_clips_split_into_bins_of_bin_size_frames() -> None:
    sampler = _sampler([120, 50, 1])
    assert sampler.bins_per_motion.tolist() == [3, 1, 1]
    assert sampler.bin_frame_counts.tolist() == [50, 50, 20, 50, 1]
    assert sampler.bin_motion_ids.tolist() == [0, 0, 0, 1, 2]


def test_corpus_distribution_does_not_favour_long_clips() -> None:
    sampler = _sampler([100, 50, 120])
    # Bins of 50 frames: [50, 50], [50], [50, 50, 20]; each clip scores the mean frame count of its bins.
    expected = torch.tensor([50.0, 50.0, 40.0]) / 140.0
    torch.testing.assert_close(sampler.motion_probabilities, expected)


def test_failures_raise_the_probability_of_their_bin() -> None:
    sampler = _sampler([100, 100])
    _install(sampler, [0, 1])
    before = sampler.motion_probabilities.clone()
    for _ in range(10):
        sampler.record(torch.tensor([1]), torch.tensor([60]), torch.tensor([True]))
    sampler.refresh()
    after = sampler.motion_probabilities
    assert after[1] > before[1]
    assert sampler.bin_failures.tolist() == [1.0, 1.0, 1.0, 11.0]
    torch.testing.assert_close(sampler.bin_exposures, torch.tensor([1.0, 1.0, 1.0, 1.0 + 10 / 50]))


def test_failure_rates_are_capped_at_a_multiple_of_their_mean_and_mixed_with_uniform() -> None:
    # Pinned values of the released sampler: rates 1000, 1, 1, 1 capped at 2 x mean (501.5), normalized, then 90/10
    # with uniform; equal-length one-bin clips keep those probabilities.
    sampler = _sampler([50, 50, 50, 50], failure_rate_max_over_mean=2.0)
    sampler.bin_failures.copy_(torch.tensor([1000.0, 1.0, 1.0, 1.0]))
    sampler.refresh()
    expected = torch.tensor([0.9196481665014867, 0.026783944499504463, 0.026783944499504463, 0.026783944499504463])
    torch.testing.assert_close(sampler.motion_probabilities, expected)


def test_reset_frames_start_up_to_the_pre_failure_window_early() -> None:
    torch.manual_seed(0)
    sampler = _sampler([400], pre_failure_window_frames=200, uniform_ratio=0.0)
    _install(sampler, [0])
    sampler.bin_failures.copy_(torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]))
    sampler.refresh()
    _, frames = sampler.sample(20000)
    # Every draw falls in the last bin (frames 350-399) and then moves back by 0-199 frames.
    assert 151 <= int(frames.min()) <= 170
    assert 380 <= int(frames.max()) <= 399
    assert 0.85 < float(frames.lt(350).float().mean()) < 0.9  # P(offset > position in the bin) = 0.8725


def test_out_of_range_credit_is_raised_at_the_next_counter_read() -> None:
    sampler = _sampler([100])
    _install(sampler, [0])
    sampler.record(torch.tensor([0]), torch.tensor([100]), torch.tensor([False]))
    with pytest.raises(ValueError, match="outside its clip"):
        sampler.raise_range_errors()


def test_reset_frames_stay_in_their_clips() -> None:
    torch.manual_seed(0)
    sampler = _sampler([30, 7, 120], pre_failure_window_frames=5)
    _install(sampler, [2, 0, 1])
    entries, frames = sampler.sample(4096)
    assert sampler.pool_clip_ids is not None
    lengths = sampler.motion_lengths[sampler.pool_clip_ids[entries]]
    assert bool((frames >= 0).all()) and bool((frames < lengths).all())
    assert int(frames.min()) == 0  # the pre-failure back-off stops at a clip's first frame
    assert set(entries.tolist()) == {0, 1, 2}


def test_masked_pool_slots_are_not_sampled() -> None:
    torch.manual_seed(0)
    sampler = _sampler([50, 50, 50])
    _install(sampler, [0, 1, 2], mask=[True, False, True])
    entries, _ = sampler.sample(1000)
    assert set(entries.tolist()) == {0, 2}


def _counter_command(lengths: list[int], fingerprint: int = 7) -> Any:
    """A ``TrackerMotionCommand`` holding only a corpus and its sampler, for the counter checkpoints."""
    command: Any = object.__new__(TrackerMotionCommand)
    command.device = "cpu"
    command.corpus = SimpleNamespace(fingerprint=fingerprint)
    command.sampler = _sampler(lengths)
    command._slot_errors = torch.zeros((), dtype=torch.bool)
    command.reload_pool = lambda: None
    return command


def test_counter_state_round_trips_and_skips_another_catalog() -> None:
    command = _counter_command([100, 60])
    command.sampler.record(torch.tensor([0, 1]), torch.tensor([10, 55]), torch.tensor([True, False]))
    state = command.state_dict()
    restored = _counter_command([100, 60])
    restored.load_state_dict(state)
    torch.testing.assert_close(restored.sampler.bin_failures, command.sampler.bin_failures)
    torch.testing.assert_close(restored.sampler.bin_exposures, command.sampler.bin_exposures)
    torch.testing.assert_close(restored.sampler.motion_failures, command.sampler.motion_failures)
    other_catalog = _counter_command([100, 60], fingerprint=8)
    other_catalog.load_state_dict(state)  # another catalog's counters are not restored
    torch.testing.assert_close(other_catalog.sampler.bin_failures, _sampler([100, 60]).bin_failures)
    with pytest.raises(RuntimeError, match="different lengths"):
        _counter_command([100, 61]).load_state_dict(state)


def test_tracker_task_checkpoints_its_command_and_randomization_term_state() -> None:
    class _Term:
        value = 3

        def state_dict(self) -> dict[str, int]:
            return {"value": self.value}

        def load_state_dict(self, state: dict[str, int]) -> None:
            self.value = state["value"]

    term = _Term()
    task: Any = object.__new__(TrackerTask)
    task.command_manager = SimpleNamespace(
        iter_terms=lambda: {"sampler": term}.items(), get_term=lambda name: term if name == "sampler" else None
    )
    task.randomization_manager = SimpleNamespace(iter_terms=lambda: {}.items(), get_term=lambda _name: None)
    state = TrackerTask.get_checkpoint_state(task)
    assert state == {"command": {"sampler": {"value": 3}}}
    term.value = 0
    TrackerTask.load_checkpoint_state(task, state)
    assert term.value == 3


def test_motion_config_validates_its_ranges() -> None:
    with pytest.raises(ValueError, match="upper_body_replacement_prob"):
        dataclasses.replace(holosoma_local_motion_config, upper_body_replacement_prob=1.0)
    with pytest.raises(ValueError, match="positive"):
        dataclasses.replace(
            holosoma_local_motion_config, failure_adaptive_sampler=FailureAdaptiveSamplerConfig(active_pool_size=0)
        )


def test_a_failed_episode_is_credited_once_at_the_next_step(monkeypatch: pytest.MonkeyPatch) -> None:
    # The episode end keeps the termination flags of episodes at least one frame long; the reset after it marks the
    # environments that failed an episode, and the next step credits that failure to the sampler, once.
    monkeypatch.setattr(MotionCommand, "on_episode_end", lambda *_: None)
    monkeypatch.setattr(MotionCommand, "on_episode_start", lambda *_: None)
    termination = SimpleNamespace(terminated=torch.tensor([True, True, False]))
    command: Any = object.__new__(TrackerMotionCommand)
    command.num_envs, command.device = 3, "cpu"
    command._env = SimpleNamespace(
        is_evaluating=False, termination_manager=termination, episode_length_buf=torch.tensor([5, 0, 7])
    )
    command.sampler = _sampler([100])
    _install(command.sampler, [0])
    command.motion = SimpleNamespace(motion_start_idx=torch.tensor([0]))
    command.motion_ids = torch.zeros(3, dtype=torch.long)
    command.time_steps = torch.tensor([10, 10, 10])
    command._terminated_at_episode_end = torch.zeros(3, dtype=torch.bool)
    command._pending_failures = torch.zeros(3, dtype=torch.bool)
    command._slot_errors = torch.zeros((), dtype=torch.bool)
    command._in_step, command._suppress_reset_credit = False, False

    command.on_episode_end(torch.tensor([0, 1, 2]))
    termination.terminated[:] = False
    command._env.episode_length_buf.zero_()
    command.on_episode_start(torch.tensor([0, 1, 2]))
    assert command._pending_failures.tolist() == [True, False, False]
    command._record_exposure(command._pending_failures)
    assert command.sampler.bin_failures.tolist() == [2.0, 1.0]


# ---------------------------------------------------------------------------------------------------- rolling pool


def test_retirement_quota_turns_the_pool_over_once_per_interval() -> None:
    quotas = [retirement_quota(iteration, 1024, 250) for iteration in range(1000)]
    assert set(quotas) == {4, 5}
    assert all(sum(quotas[start : start + 250]) == 1024 for start in range(750))
    with pytest.raises(ValueError, match="at least 0"):
        retirement_quota(-1, 1024, 250)


def test_splice_keeps_clips_in_order_and_appends_the_batch(tmp_path: Path) -> None:
    for name, values in (("a", [0.0, 1.0]), ("b", [10.0, 11.0, 12.0]), ("c", [20.0]), ("d", [30.0, 31.0])):
        _write_clip(tmp_path / f"{name}.npz", values)
    pool = TrackerMultiMotionLoader.from_files([str(tmp_path / f"{n}.npz") for n in "abc"], ["pelvis"], ["joint"])
    batch = TrackerMultiMotionLoader.from_files([str(tmp_path / "d.npz")], ["pelvis"], ["joint"])
    keep = torch.tensor([True, False, True])
    spliced = splice_pool(pool, keep, keep[pool.motion_idxs], batch)
    assert spliced.motion_filenames == ["a", "c", "d"]
    assert spliced.motion_start_idx.tolist() == [0, 2, 3]
    assert spliced.motion_end_idx.tolist() == [2, 3, 5]
    assert spliced.motion_idxs.tolist() == [0, 0, 1, 2, 2]
    torch.testing.assert_close(spliced._body_pos_w[:, 0, 0], torch.tensor([0.0, 1.0, 20.0, 30.0, 31.0]))
    assert spliced.motion_ends.tolist() == [False, True, True, False, True]
    assert pool.motion_filenames == ["a", "b", "c"]


class _Command:
    """The parts of ``TrackerMotionCommand`` the rolling pool reads and writes."""

    sampler: FailureAdaptiveSampler
    _recipients: list[bool]

    def __init__(self, motion: TrackerMultiMotionLoader, pool_size: int, num_envs: int) -> None:
        self.motion = motion
        self.device = "cpu"
        self.motion_cfg = SimpleNamespace(
            failure_adaptive_sampler=SimpleNamespace(active_pool_size=pool_size),
            upper_body_replacement_recipient_filename_regex=r"^$",
            upper_body_replacement_prob=0.0,
            freeze_frame_aug_prob=0.0,
            freeze_frame_loader_workers=1,
        )
        self._env = SimpleNamespace(
            simulator=SimpleNamespace(body_names=["pelvis"], dof_names=["joint"]), is_evaluating=False
        )
        self._robot_names = (["pelvis"], ["joint"])
        self.motion_ids = torch.zeros(num_envs, dtype=torch.long)
        self.time_steps = torch.zeros(num_envs, dtype=torch.long)
        self.cache_refreshes = 0

    def _pool(self) -> TrackerMultiMotionLoader:
        return self.motion

    def refresh_motion_indexes(self) -> None:
        self.cache_refreshes += 1

    install_pool = TrackerMotionCommand.install_pool
    _freeze_and_recompute_velocities = TrackerMotionCommand._freeze_and_recompute_velocities


def test_rolling_pool_retires_oldest_first_and_drains_occupied_clips(tmp_path: Path) -> None:
    torch.manual_seed(0)
    for index in range(4):
        _write_clip(tmp_path / f"clip{index}.npz", [float(10 * index + frame) for frame in range(index + 2)])
    corpus = MotionCorpus.scan(str(tmp_path), "", expected_fps=FPS, device="cpu")
    sampler = _sampler(corpus.motion_lengths.tolist())
    motion = TrackerMultiMotionLoader.from_files([corpus.path(0), corpus.path(1)], ["pelvis"], ["joint"])
    _install(sampler, [0, 1])
    command: Any = _Command(motion, pool_size=2, num_envs=3)
    command.sampler = sampler
    command._recipients = [False] * corpus.num_clips
    command.motion_ids[:] = torch.tensor([0, 1, 1])
    command.time_steps[:] = torch.tensor([1, 2 + 2, 2 + 0])  # local steps 1, 2, 0
    rolling = RollingMotionPool(command, sampler, corpus, interval=2, prefetch=False)

    # Iteration 0 retires slot 0, which environment 0 is still on: it drains instead of leaving.
    rolling.advance(0)
    assert sampler.pool_clip_ids is not None
    assert command.motion.num_motions == 3
    assert rolling.sampling.tolist() == [False, True, True]
    assert sampler.pool_clip_ids[:2].tolist() == [0, 1]
    assert 0 not in sampler.pool_bin_entries.tolist()
    assert command.motion_ids.tolist() == [0, 1, 1]
    new_clip = int(sampler.pool_clip_ids[2])
    assert int(command.motion.motion_end_idx[2] - command.motion.motion_start_idx[2]) == new_clip + 2

    # Environment 0 resets onto slot 1; iteration 1 retires slot 1 (now the oldest) and evicts the drained slot 0.
    command.motion_ids[0] = 1
    command.time_steps[0] = int(command.motion.motion_start_idx[1]) + 1
    rolling.advance(1)
    assert command.motion.num_motions == 3
    assert sampler.pool_clip_ids[0].item() == 1
    assert rolling.sampling.tolist() == [False, True, True]
    assert command.motion_ids.tolist() == [0, 0, 0]
    assert (command.time_steps - command.motion.motion_start_idx[command.motion_ids]).tolist() == [1, 2, 0]
    assert command.cache_refreshes == 2
