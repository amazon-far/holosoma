from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from holosoma.utils.rotations import quat_apply, quat_from_angle_axis
from holosoma_tracker.command.augmentation import (
    UpperBodyReplacer,
    angular_velocity,
    freeze_frames,
    gaussian_filter_time,
    joint_velocity,
    linear_velocity,
    matching_frame_indices,
    recompute_velocities,
)
from holosoma_tracker.config_values.robot import G1_MODEL15_DOF_NAMES

FPS = 50.0
Z_AXIS = torch.tensor([0.0, 0.0, 1.0])


def _yaw_quats(angles: torch.Tensor) -> torch.Tensor:
    return quat_from_angle_axis(angles, Z_AXIS.expand(angles.shape[0], 3), w_last=True)


def _clips(lengths: list[int], joints: int = 1, bodies: int = 1) -> Any:
    frames = sum(lengths)
    ends = torch.tensor(np.cumsum(lengths), dtype=torch.long)
    motion_ends = torch.zeros(frames, dtype=torch.bool)
    motion_ends[ends - 1] = True
    quat = torch.zeros(frames, bodies, 4)
    quat[..., 3] = 1.0
    return SimpleNamespace(
        _joint_pos=torch.zeros(frames, joints),
        _joint_vel=torch.zeros(frames, joints),
        _body_pos_w=torch.zeros(frames, bodies, 3),
        _body_quat_w=quat,
        _body_lin_vel_w=torch.zeros(frames, bodies, 3),
        _body_ang_vel_w=torch.zeros(frames, bodies, 3),
        _joint_indexes=torch.arange(joints),
        _body_indexes=torch.arange(bodies),
        motion_ends=motion_ends,
        fps=FPS,
        motion_start_idx=ends - torch.tensor(lengths),
        motion_end_idx=ends,
    )


def test_joint_velocity_repeats_the_second_to_last_difference() -> None:
    positions = torch.tensor([[0.0], [1.0], [3.0], [6.0]])
    velocity = joint_velocity(positions, 10.0)
    assert velocity.flatten().tolist() == [10.0, 20.0, 30.0, 20.0]


def test_linear_velocity_of_a_constant_velocity_motion_is_exact() -> None:
    time = torch.arange(30, dtype=torch.float32) / FPS
    positions = torch.stack((2.0 * time, -time, torch.zeros_like(time)), dim=-1).unsqueeze(1)
    velocity = linear_velocity(positions, FPS)
    torch.testing.assert_close(velocity[:, 0], torch.tensor([2.0, -1.0, 0.0]).expand(30, 3), atol=1e-4, rtol=0.0)


def test_gaussian_filter_matches_sigma_2_radius_8_with_edge_padding() -> None:
    values = torch.zeros(40, 1)
    values[20] = 1.0
    filtered = gaussian_filter_time(values).flatten()
    offsets = torch.arange(-8, 9, dtype=torch.float32)
    kernel = torch.exp(-0.5 * (offsets / 2.0).square())
    torch.testing.assert_close(filtered[12:29], kernel / kernel.sum())
    torch.testing.assert_close(gaussian_filter_time(torch.ones(5, 2)), torch.ones(5, 2))


def test_angular_velocity_of_a_constant_yaw_rate() -> None:
    rate = 1.5
    angles = rate * torch.arange(40, dtype=torch.float32) / FPS
    velocity = angular_velocity(_yaw_quats(angles).unsqueeze(1), FPS)[:, 0]
    torch.testing.assert_close(velocity[:25], torch.tensor([0.0, 0.0, rate]).expand(25, 3), atol=1e-3, rtol=0.0)
    # The last frame has no successor: its zero enters the filter, which pulls the final frames down.
    assert float(velocity[-1, 2]) < rate


def test_velocities_are_recomputed_per_source_clip() -> None:
    clips = _clips([10, 12])
    clips._joint_pos[:10, 0] = torch.arange(10, dtype=torch.float32) / FPS
    clips._joint_pos[10:, 0] = 100.0 + torch.arange(12, dtype=torch.float32) / FPS * 3.0
    clips._body_pos_w[:10, 0, 0] = torch.arange(10, dtype=torch.float32) / FPS
    clips._body_pos_w[10:, 0, 0] = -50.0
    recompute_velocities(clips)
    torch.testing.assert_close(clips._joint_vel[:10, 0], torch.ones(10), atol=1e-4, rtol=0.0)
    torch.testing.assert_close(clips._joint_vel[10:, 0], torch.full((12,), 3.0), atol=1e-3, rtol=0.0)
    torch.testing.assert_close(clips._body_lin_vel_w[:10, 0, 0], torch.ones(10), atol=1e-4, rtol=0.0)
    torch.testing.assert_close(clips._body_lin_vel_w[10:, 0, 0], torch.zeros(12))


def test_angular_velocity_keeps_the_stored_quaternion_signs() -> None:
    # Stored signs are not made continuous: a sign flip between frames reverses that step's axis.
    step = 0.3
    quats = _yaw_quats(torch.tensor([0.0, step]))
    flipped = quats.clone()
    flipped[1] = -flipped[1]
    raw = torch.zeros(2, 3)
    raw[0, 2] = step * FPS
    for stored, expected in ((quats, raw), (flipped, -raw)):
        velocity = angular_velocity(stored.unsqueeze(1), FPS)[:, 0]
        torch.testing.assert_close(velocity, gaussian_filter_time(expected), atol=1e-4, rtol=1e-5)


def test_the_velocity_convention_is_the_corpus_tools_one() -> None:
    # data/kinematics.py derives the released clips' velocities with NumPy copies of these functions (wxyz quaternions).
    kinematics = pytest.importorskip("holosoma_tracker.data.kinematics", reason="the corpus tools need MuJoCo")
    generator = torch.Generator().manual_seed(0)
    positions = torch.randn(24, 3, 3, generator=generator, dtype=torch.float64)
    quaternions = F.normalize(torch.randn(24, 3, 4, generator=generator, dtype=torch.float64), dim=-1)
    wxyz = quaternions[..., [3, 0, 1, 2]].numpy()
    for ours, theirs in (
        (joint_velocity(positions, FPS), kinematics.joint_velocity(positions.numpy(), FPS)),
        (linear_velocity(positions, FPS), kinematics.linear_velocity(positions.numpy(), FPS)),
        (angular_velocity(quaternions, FPS), kinematics.angular_velocity(wxyz, FPS)),
    ):
        np.testing.assert_allclose(ours.numpy(), theirs, rtol=0.0, atol=1e-9)


def test_freeze_frames_holds_a_pose_to_the_clip_end() -> None:
    clips = _clips([20, 20])
    clips._joint_pos[:, 0] = torch.arange(40, dtype=torch.float32)
    np.random.seed(0)
    frozen = freeze_frames(clips, 1.0)
    for start, frame in zip((0, 20), frozen, strict=True):
        assert frame is not None
        held = clips._joint_pos[start + frame : start + 20, 0]
        assert torch.all(held == float(start + frame))
    assert freeze_frames(_clips([5]), 0.0) == [None]


def test_donor_frames_window_or_ping_pong() -> None:
    assert matching_frame_indices(10, 4, offset_seed=3).tolist() == [3, 4, 5, 6]
    assert matching_frame_indices(3, 7, offset_seed=0).tolist() == [0, 1, 2, 1, 0, 1, 2]
    assert matching_frame_indices(1, 3, offset_seed=5).tolist() == [0, 0, 0]


def test_upper_body_replacement_moves_the_donor_upper_body_onto_the_recipient_pelvis() -> None:
    bodies = ["pelvis", "left_hip_pitch_link", "torso_link", "left_wrist_yaw_link"]
    recipient = _clips([4], joints=29, bodies=4)
    donor = _clips([6], joints=29, bodies=4)
    donor._joint_pos[:] = torch.arange(29, dtype=torch.float32)
    # Donor: pelvis at x = 5 turned 90 degrees, its torso 0.3 m ahead of the pelvis and wrist 0.5 m to its left.
    turn = _yaw_quats(torch.full((6,), math.pi / 2))
    donor._body_pos_w[:, 0] = torch.tensor([5.0, 0.0, 0.8])
    donor._body_quat_w[:, 0] = turn
    donor._body_pos_w[:, 2] = donor._body_pos_w[:, 0] + quat_apply(turn, torch.tensor([[0.3, 0.0, 0.0]] * 6), True)
    donor._body_pos_w[:, 3] = donor._body_pos_w[:, 0] + quat_apply(turn, torch.tensor([[0.0, 0.5, 0.0]] * 6), True)
    donor._body_quat_w[:, 2] = turn
    donor._body_pos_w[:, 1] = 99.0
    recipient._body_pos_w[:, 0] = torch.tensor([0.0, 0.0, 0.7])

    UpperBodyReplacer(recipient, list(G1_MODEL15_DOF_NAMES), bodies).replace(recipient, 0, donor, 0, offset_seed=1)

    upper = [
        i for i, name in enumerate(G1_MODEL15_DOF_NAMES) if not any(part in name for part in ("hip", "knee", "ankle"))
    ]
    assert len(upper) == 17
    torch.testing.assert_close(recipient._joint_pos[:, upper], torch.tensor(upper, dtype=torch.float32).expand(4, -1))
    lower = sorted(set(range(29)) - set(upper))
    assert torch.all(recipient._joint_pos[:, lower] == 0.0)
    torch.testing.assert_close(recipient._body_pos_w[:, 2], torch.tensor([0.3, 0.0, 0.7]).expand(4, 3))
    torch.testing.assert_close(recipient._body_pos_w[:, 3], torch.tensor([0.0, 0.5, 0.7]).expand(4, 3))
    torch.testing.assert_close(recipient._body_quat_w[:, 2], torch.tensor([0.0, 0.0, 0.0, 1.0]).expand(4, 4))
    assert torch.all(recipient._body_pos_w[:, 1] == 0.0)
