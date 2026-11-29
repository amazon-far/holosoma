from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from holosoma_retargeting.cascaded_retargeting import bvh, bvh_source
from holosoma_retargeting.cascaded_retargeting.tests import synthetic


def frame_offsets_from_local_transforms(
    local_transforms: np.ndarray, parents: np.ndarray, joint_names: tuple[str, ...], calibrated_joints: tuple[str, ...]
) -> dict[str, np.ndarray]:
    """Rotation from each anatomical frame to the joint frame of a reference skeleton in one pose.

    ``local_transforms`` ``(J, 7)`` holds each joint's local translation and quaternion (x, y, z, w). This is how the
    table of ``zero_pose_frames.py`` was computed from soma-retargeter's zero pose.
    """
    values = np.asarray(local_transforms, dtype=np.float64)[None]
    local_rotations = Rotation.from_quat(values[:, :, 3:7].reshape(-1, 4)).as_matrix().reshape(*values.shape[:2], 3, 3)
    positions = np.empty((*values.shape[:2], 3), dtype=np.float64)
    rotations = np.empty((*values.shape[:2], 3, 3), dtype=np.float64)
    for joint, parent in enumerate(parents):
        if parent < 0:
            positions[:, joint] = values[:, joint, :3]
            rotations[:, joint] = local_rotations[:, joint]
            continue
        if parent >= joint:
            raise ValueError("parent indices must precede their children")
        rotations[:, joint] = rotations[:, parent] @ local_rotations[:, joint]
        positions[:, joint] = positions[:, parent] + np.einsum("fij,fj->fi", rotations[:, parent], values[:, joint, :3])
    frames = bvh_source.anatomical_joint_frames(positions, joint_names)
    index = {name: joint_index for joint_index, name in enumerate(joint_names)}
    return {name: np.asarray(frames[name][0].T @ rotations[0, index[name]]) for name in calibrated_joints}


def test_bvh_reader_uses_translation_channels_and_intrinsic_euler_order(tmp_path: Path) -> None:
    path = tmp_path / "clip.bvh"
    path.write_text(synthetic.bvh_text(frames=4))
    motion = bvh.read_bvh(path)
    assert len(motion.names) == bvh_source.SOURCE_JOINT_COUNT and motion.rotation_order == "ZXY"
    assert motion.frame_count == 4 and motion.fps == pytest.approx(90.0, abs=0.01)
    assert bvh.read_timing(path) == (4, motion.frame_time)
    hips, spine = motion.names.index("Hips"), motion.names.index("Spine")
    assert motion.parents[hips] == -1 and motion.parents[spine] == hips
    np.testing.assert_allclose(motion.translations[2, hips], (0.0, 95.0, 30.0 * 2 / 90.0), atol=1e-6)

    # ZXY channels compose as Rz @ Rx @ Ry; positions follow the translation channels, not OFFSET + channel.
    arm = motion.names.index("LeftArm")
    z, x, y = 10.0 * np.sin(2.0 * np.pi * 0.8 / 90.0), 5.0 * np.sin(2.0 * np.pi * 0.8 / 90.0), 0.0
    expected = Rotation.from_euler("z", z, degrees=True) * Rotation.from_euler("x", x, degrees=True)
    np.testing.assert_allclose(
        motion.rotations[1, arm], (expected * Rotation.from_euler("y", y, degrees=True)).as_matrix(), atol=1e-6
    )
    positions, rotations = bvh.forward_kinematics(motion)
    np.testing.assert_allclose(
        positions[:, spine], positions[:, hips] + np.einsum("fij,j->fi", rotations[:, hips], (0, 4, 0))
    )


def test_bvh_reader_refuses_other_layouts(tmp_path: Path) -> None:
    text = synthetic.bvh_text(frames=3)
    cases = {
        "three": text.replace("CHANNELS 6 Xposition Yposition Zposition Zrotation", "CHANNELS 3 Zrotation", 1),
        "mixed": text.replace("Zrotation Xrotation Yrotation", "Xrotation Yrotation Zrotation", 1),
        "short": text.replace("Frames: 3", "Frames: 4"),
    }
    messages = {"three": "six channels", "mixed": "mixed rotation orders", "short": "header lists 4 frames"}
    for name, body in cases.items():
        path = tmp_path / f"{name}.bvh"
        path.write_text(body)
        with pytest.raises(ValueError, match=messages[name]):
            bvh.read_bvh(path)


def test_timeline_keeps_samples_inside_the_clip() -> None:
    times = bvh_source.target_sample_times(91, 90.0)
    assert len(times) == 51 and times[-1] == pytest.approx(1.0)
    assert len(bvh_source.target_sample_times(90, 90.0)) == 50
    values = np.stack((np.arange(91.0), np.zeros(91), np.zeros(91)), axis=1)
    resampled = bvh_source.resample_vectors(values, 90.0)
    np.testing.assert_allclose(resampled[:, 0], times * 90.0)
    np.testing.assert_allclose(bvh_source.yup_to_zup_positions(np.array([[1.0, 2.0, 3.0]])), [[0.01, -0.03, 0.02]])


def test_zero_pose_offsets_are_rotations_and_package_loads(tmp_path: Path, soma_tables) -> None:
    assert set(soma_tables.zero_pose_frame_offsets) == set(soma_tables.calibrated_joints)
    for matrix in soma_tables.zero_pose_frame_offsets.values():
        np.testing.assert_allclose(matrix @ matrix.T, np.eye(3), atol=1e-9)
        assert np.linalg.det(matrix) == pytest.approx(1.0, abs=1e-9)
    package = bvh_source.load_package(synthetic.write_package(tmp_path, frames=46))
    assert package.frames == 46 and len(package.sha256) == 64
    targets = bvh_source.retarget_targets(package)
    frames = len(bvh_source.target_sample_times(package.frames, package.fps))
    assert frames == 25, "frame time 0.011111 s puts the 26th 50 Hz sample past the last source frame"
    assert len(targets.frames) == frames and set(targets.frames[0]) == set(bvh_source.TARGET_NAMES)
    contacts = targets.contacts
    assert contacts["contact_matrix"].shape == (8, frames)
    assert contacts["source_joint_positions"].shape == (frames, 14, 3)
    for position, quaternion in targets.frames[0].values():
        assert position.shape == (3,) and np.linalg.norm(quaternion) == pytest.approx(1.0)
    hips_height = targets.frames[0]["Hips"][0][2]
    assert hips_height == pytest.approx(0.95, abs=1e-6), "Y-up centimetres become Z-up metres"
    assert bvh_source.find_packages(tmp_path) == [tmp_path / "Gesture" / "wave" / "Gesture-wave_0001"]


def test_rest_pose_offsets_reproduce_identity_for_the_reference(tmp_path: Path, soma_tables) -> None:
    path = tmp_path / "rest.bvh"
    path.write_text(synthetic.bvh_text(frames=1))
    motion = bvh.read_bvh(path)
    names = tuple(bvh_source.JOINT_RENAMES.get(name, name) for name in motion.names)
    rest = bvh_source.rest_positions(motion.offsets, motion.parents)
    local = np.zeros((len(names), 7))
    local[:, :3] = motion.offsets
    local[:, 6] = 1.0
    joints = soma_tables.calibrated_joints
    offsets = frame_offsets_from_local_transforms(local, motion.parents, names, joints)
    # A skeleton calibrated against itself in its rest pose needs no orientation correction.
    for matrix in bvh_source.joint_orientation_offsets(rest, names, offsets).values():
        np.testing.assert_allclose(matrix, np.eye(3), atol=1e-12)
