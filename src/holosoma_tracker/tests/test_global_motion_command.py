"""``GlobalMotionCommand`` and the reference-velocity convention it uses.

``fixtures/global/reference_velocities.npz`` holds velocities computed by the code that trained the released
global tracker; the ``augmentation`` velocity helpers must reproduce them.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from holosoma_tracker.command.augmentation import angular_velocity, joint_velocity, linear_velocity
from holosoma_tracker.command.config import FailureAdaptiveSamplerConfig, GlobalMotionConfig
from holosoma_tracker.command.global_motion_command import GlobalMotionCommand
from holosoma_tracker.command.sampler import FailureAdaptiveSampler

REFERENCE = Path(__file__).resolve().parent / "fixtures" / "global" / "reference_velocities.npz"


def test_velocities_match_reference_implementation() -> None:
    ref = {key: torch.from_numpy(value) for key, value in np.load(REFERENCE).items()}
    torch.testing.assert_close(linear_velocity(ref["body_pos"], 50.0), ref["body_lin_vel"])
    torch.testing.assert_close(angular_velocity(ref["body_quat"], 50.0), ref["body_ang_vel"])
    torch.testing.assert_close(joint_velocity(ref["joint_pos"], 50.0), ref["joint_vel"])


def test_linear_velocity_of_constant_motion() -> None:
    positions = torch.arange(20, dtype=torch.float32).unsqueeze(-1) * 0.1
    torch.testing.assert_close(linear_velocity(positions, 50.0), torch.full_like(positions, 5.0))


class _Motion:
    """Two concatenated clips of 10 and 20 frames."""

    def __init__(self) -> None:
        self.motion_start_idx = torch.tensor([0, 10])
        self.motion_end_idx = torch.tensor([10, 30])
        self.num_motions = 2
        self.fps = 50.0
        self._joint_pos = torch.arange(30, dtype=torch.float32).unsqueeze(-1).repeat(1, 2)
        self._joint_vel = torch.zeros(30, 2)
        self._body_pos_w = torch.arange(30, dtype=torch.float32).view(30, 1, 1).repeat(1, 1, 3)
        self._body_quat_w = torch.tensor([0.0, 0.0, 0.0, 1.0]).repeat(30, 1, 1)
        self._body_lin_vel_w = torch.zeros(30, 1, 3)
        self._body_ang_vel_w = torch.zeros(30, 1, 3)


def _motion_config(**motion_cfg: Any) -> GlobalMotionConfig:
    return GlobalMotionConfig(motion_file="", body_name_ref=["pelvis"], body_names_to_track=[], **motion_cfg)


def _command(num_envs: int = 4, **motion_cfg: Any) -> Any:
    """A ``GlobalMotionCommand`` with only the state its helper methods read."""
    command: Any = GlobalMotionCommand.__new__(GlobalMotionCommand)
    command.motion_cfg = _motion_config(**motion_cfg)
    command.device = "cpu"
    command.num_envs = num_envs
    command.motion = _Motion()
    command.corpus = None
    command._set_clip_ids(torch.arange(2))
    command.clip_lengths = command.motion.motion_end_idx - command.motion.motion_start_idx
    command.motion_ids = torch.zeros(num_envs, dtype=torch.long)
    command.time_steps = torch.zeros(num_envs, dtype=torch.long)
    command._env = SimpleNamespace(is_evaluating=False)
    command._time_warp_scale = torch.ones(num_envs)
    command._time_warp_residual = torch.zeros(num_envs)
    command._freeze_starts = {}
    command._frozen_segments = {}
    command._failed_env_ids = None
    return command


def test_time_warp_realizes_fractional_speed() -> None:
    command = _command(num_envs=1, time_warp_range=(1.0, 1.5))
    command.motion_ids[:] = 1
    command.time_steps[:] = 10
    command._time_warp_scale[:] = 1.5
    for _ in range(4):
        command._advance_time_steps(torch.ones(1, dtype=torch.bool))
    assert command.time_steps.item() == 16  # 4 frames at 1.5x


def test_time_warp_stays_inside_the_clip_and_respects_the_mask() -> None:
    command = _command(num_envs=2, time_warp_range=(1.0, 3.0))
    command.time_steps[:] = torch.tensor([8, 3])
    command._time_warp_scale[:] = 3.0
    command._advance_time_steps(torch.tensor([True, False]))
    assert command.time_steps.tolist() == [10, 3]  # clamped to the last frame (9), then advanced once


def test_restart_near_failure_backs_off_on_the_failed_clip() -> None:
    command = _command(num_envs=3, restart_near_failure_prob=1.0, restart_near_failure_backoff_frames=5)
    command._failed_env_ids = torch.tensor([0, 2])
    command._failed_motion_ids = torch.tensor([1, 1])
    command._failed_time_steps = torch.tensor([28, 12])
    command.motion_ids[:] = 0
    command.time_steps[:] = 4
    command._restart_near_failures()
    assert command.motion_ids.tolist() == [1, 0, 1]
    assert command.time_steps.tolist() == [23, 4, 10]  # 12 - 5 is clamped to the clip start (10)


def test_restart_near_failure_is_off_by_default() -> None:
    command = _command(num_envs=1)
    command._failed_env_ids = torch.tensor([0])
    command._failed_motion_ids = torch.tensor([1])
    command._failed_time_steps = torch.tensor([28])
    command._restart_near_failures()
    assert command.time_steps.tolist() == [0]


def test_freeze_frames_hold_the_reference_and_restore_on_redraw() -> None:
    command = _command(freeze_frame_prob=1.0, recompute_velocities=True)
    original = command.motion._body_pos_w.clone()
    torch.manual_seed(0)
    command._redraw_frozen_frames()
    assert set(command._frozen_segments) == {0, 1}
    for start, end in ((0, 10), (10, 30)):
        clip = command.motion._body_pos_w[start:end, 0, 0]
        freeze = start + int((clip == clip[-1]).nonzero()[0])
        assert torch.all(clip[freeze - start :] == original[freeze, 0, 0])
        assert command.motion._body_lin_vel_w[end - 1].abs().max() < 1e-3
    command.motion_cfg = _motion_config()
    command._redraw_frozen_frames()  # probability 0: nothing changes
    command.motion_cfg = _motion_config(freeze_frame_prob=1e-9, recompute_velocities=True)
    command._redraw_frozen_frames()
    torch.testing.assert_close(command.motion._body_pos_w, original)


def test_sampler_drives_reset_frames() -> None:
    command = _command(num_envs=64, failure_adaptive_sampler=FailureAdaptiveSamplerConfig(pre_failure_window_frames=1))
    command.sampler = FailureAdaptiveSampler(
        torch.tensor([10, 20]),
        bin_size_frames=50,
        uniform_ratio=0.1,
        failure_rate_max_over_mean=200.0,
        initial_count=1.0,
        pre_failure_window_frames=1,
        device="cpu",
    )
    command.sampler.set_pool(torch.tensor([0, 1]))
    env_ids = torch.arange(64)
    command._sample_motion_frames(env_ids)
    starts = command.motion.motion_start_idx[command.motion_ids]
    ends = command.motion.motion_end_idx[command.motion_ids]
    assert torch.all((command.time_steps >= starts) & (command.time_steps <= ends - 2))


@pytest.mark.parametrize("transition", ["enable_default_pose_prepend", "enable_default_pose_append"])
def test_the_failure_adaptive_sampler_rejects_default_pose_transitions(transition: str) -> None:
    # Its sampler indexes corpus clips; a default-pose transition clip has no corpus id.
    command = _command(
        failure_adaptive_sampler=FailureAdaptiveSamplerConfig(), motion_dir="corpus", **{transition: True}
    )
    with pytest.raises(ValueError, match="no corpus identity"):
        command.setup()
