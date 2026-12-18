"""Reference clips of the Holosoma trackers: joint order, forward differences and the absorbing final frame."""

from __future__ import annotations

import numpy as np
import pytest

from holosoma_inference.tracking.reference import ReferenceMotion, forward_difference_joint_velocity
from holosoma_inference.tracking.tests.helpers import ROBOT_DOF_NAMES, make_clip, release_contract


def _load(path, **kwargs):
    options = {
        "dof_names": release_contract("local").dof_names,
        "anchor_body": "pelvis",
        "joint_velocity": "forward_difference",
        "control_rate_hz": 50.0,
    }
    return ReferenceMotion.load(path, **{**options, **kwargs})


def test_forward_differences_are_per_segment_and_the_last_frame_repeats_an_earlier_difference():
    positions = np.array([[0.0], [1.0], [3.0], [10.0], [10.5], [12.0]], dtype=np.float32)
    velocity = forward_difference_joint_velocity(positions, 2.0, np.array([0, 0, 1, 0, 0, 1]))
    np.testing.assert_array_equal(velocity[:, 0], [2.0, 4.0, 2.0, 1.0, 3.0, 1.0])
    assert velocity.dtype == np.float32


def test_clip_is_read_in_the_requested_joint_order(tmp_path):
    clip = make_clip(12, walking=False)
    np.savez(tmp_path / "clip.npz", **clip)
    names = release_contract("local").dof_names
    reference = _load(tmp_path / "clip.npz", dof_names=names)
    order = [ROBOT_DOF_NAMES.index(name) for name in names]
    joints = clip["joint_pos"][:, 7:].astype(np.float32)
    np.testing.assert_array_equal(reference.joint_pos(4), joints[4, order])
    np.testing.assert_array_equal(reference.joint_vel(4), (joints[5, order] - joints[4, order]) * 50.0)
    np.testing.assert_array_equal(reference.anchor_quat_w(4), clip["body_quat_w"][4, 0].astype(np.float32))


def test_the_final_frame_is_absorbing_with_zero_joint_velocity(tmp_path):
    np.savez(tmp_path / "clip.npz", **make_clip(8, walking=True))
    reference = _load(tmp_path / "clip.npz")
    assert reference.terminal_frame == 7
    np.testing.assert_array_equal(reference.joint_pos(30), reference.joint_pos(7))
    np.testing.assert_array_equal(reference.anchor_quat_w(30), reference.anchor_quat_w(7))
    assert not reference.joint_vel(7).any() and not reference.joint_vel(30).any()
    assert reference.joint_vel(6).any()


def test_stored_joint_velocity_is_read_when_the_contract_asks_for_it(tmp_path):
    clip = make_clip(6, walking=False)
    clip["joint_vel"] = np.arange(6 * 35, dtype=np.float64).reshape(6, 35)
    np.savez(tmp_path / "clip.npz", **clip)
    reference = _load(tmp_path / "clip.npz", dof_names=ROBOT_DOF_NAMES, joint_velocity="stored")
    np.testing.assert_array_equal(reference.joint_vel(2), clip["joint_vel"][2, 6:].astype(np.float32))


def test_a_clip_at_another_rate_or_with_other_joints_is_rejected(tmp_path):
    clip = make_clip(6, walking=False)
    np.savez(tmp_path / "slow.npz", **{**clip, "fps": np.array(30)})
    with pytest.raises(ValueError, match="resample"):
        _load(tmp_path / "slow.npz")
    names = np.array([*ROBOT_DOF_NAMES[:-1], "extra_joint"])
    np.savez(tmp_path / "other.npz", **{**clip, "joint_names": names})
    with pytest.raises(ValueError, match="joint_names"):
        _load(tmp_path / "other.npz")
    np.savez(tmp_path / "clip.npz", **clip)
    with pytest.raises(ValueError, match="body_names"):
        _load(tmp_path / "clip.npz", anchor_body="torso_extra_link")


def test_a_clip_of_concatenated_motions_is_rejected(tmp_path):
    clip = make_clip(6, walking=False)
    np.savez(tmp_path / "one.npz", **{**clip, "motion_ends": np.array([0, 0, 0, 0, 0, 1])})
    assert _load(tmp_path / "one.npz").num_frames == 6
    np.savez(tmp_path / "two.npz", **{**clip, "motion_ends": np.array([0, 0, 1, 0, 0, 1])})
    with pytest.raises(ValueError, match="concatenates 2 motions"):
        _load(tmp_path / "two.npz")


def test_the_anchor_position_is_read_when_the_tracker_tracks_the_root_translation(tmp_path):
    clip = make_clip(12, walking=True)
    np.savez(tmp_path / "clip.npz", **clip)
    reference = _load(tmp_path / "clip.npz", anchor_position=True)
    np.testing.assert_array_equal(reference.anchor_pos_w(4), clip["body_pos_w"][4, 0].astype(np.float32))
    np.testing.assert_array_equal(reference.anchor_pos_w(40), clip["body_pos_w"][11, 0].astype(np.float32))
    with pytest.raises(ValueError, match="without the anchor position"):
        _load(tmp_path / "clip.npz").anchor_pos_w(4)
    np.savez(tmp_path / "no_pos.npz", **{key: value for key, value in clip.items() if key != "body_pos_w"})
    with pytest.raises(ValueError, match="body_pos_w"):
        _load(tmp_path / "no_pos.npz", anchor_position=True)
