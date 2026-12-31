from __future__ import annotations

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from holosoma.utils.rotations import (
    heading_to_quat,
    normalize_angle,
    quat_angle_axis,
    quat_apply,
    quat_apply_yaw,
    quat_conjugate,
    quat_error_magnitude,
    quat_from_angle_axis,
    quat_mul,
    quat_rotate,
    quat_to_exp_map,
    quat_unit,
    yaw_quat,
)


@pytest.fixture
def test_angles() -> list[list[float]]:
    return [
        [0.5, 0.3, 1.0],  # random angles
        [0.0, 0.0, 1.0],  # pure yaw
        [0.5, 0.5, 0.0],  # no yaw
        [0.0, 0.0, 0.0],  # zero rotation
    ]


@pytest.fixture
def test_vecs() -> list[list[float]]:
    return [
        [1.0, 0.0, 0.0],
        [0.2, 0.3, 0.4],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
    ]


def test_quat_yaw(test_angles: list[list[float]]) -> None:
    for euler in test_angles:
        rot = Rotation.from_euler("xyz", euler, degrees=False)
        quat_scipy = rot.as_quat()
        quat_torch = torch.tensor(quat_scipy).unsqueeze(0).float()
        yaw_quat_torch = yaw_quat(quat_torch, w_last=True)

        # Convert back to numpy and scipy format (xyzw)
        yaw_quat_np = yaw_quat_torch.squeeze().numpy()

        # Convert back to euler angles
        rot_yaw = Rotation.from_quat(yaw_quat_np)
        euler_yaw = rot_yaw.as_euler("xyz", degrees=False)

        assert np.allclose(euler_yaw[2], euler[2], atol=1e-6), f"Test failed: {euler_yaw} != {euler}"
        assert np.allclose(euler_yaw[0], 0.0, atol=1e-6), f"Test failed: {euler_yaw} != 0.0"
        assert np.allclose(euler_yaw[1], 0.0, atol=1e-6), f"Test failed: {euler_yaw} != 0.0"


def test_quat_apply_yaw(test_angles: list[list[float]], test_vecs: list[list[float]]) -> None:
    for euler, vec in zip(test_angles, test_vecs, strict=False):
        quat = Rotation.from_euler("xyz", euler, degrees=False).as_quat()
        quat_torch = torch.tensor(quat).unsqueeze(0).float()
        vec_torch = torch.tensor(vec).unsqueeze(0).float()
        vec_yaw = quat_apply_yaw(quat_torch, vec_torch, w_last=True)
        vec_yaw_np = vec_yaw.squeeze().numpy()
        euler_yaw = euler.copy()
        euler_yaw[0] = 0.0
        euler_yaw[1] = 0.0
        vec_yaw_gt = Rotation.from_euler("xyz", euler_yaw, degrees=False).apply(vec)
        assert np.allclose(vec_yaw_np, vec_yaw_gt, atol=1e-6), (
            f"Test failed: {vec_yaw_np} != {vec_yaw_gt} for Euler: {euler} and Vec: {vec}"
        )


# ==============================================================================
# Additional rotation tests (migrated from test_torch_utils.py)
# ==============================================================================


@pytest.fixture
def quaternion_data() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Create some test quaternions
    q1 = torch.tensor([0.5, 0.5, 0.5, 0.5], dtype=torch.float32)  # Unit quaternion
    q2 = torch.tensor([0.3, 0.4, 0.5, 0.6], dtype=torch.float32)  # Non-unit quaternion
    v = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32)  # Unit vector along x-axis
    return q1, q2, v


def test_quat_mul_properties(quaternion_data: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> None:
    q1, q2, _ = quaternion_data

    # Test associativity
    q3 = torch.tensor([0.2, 0.3, 0.4, 0.5], dtype=torch.float32)
    result1 = quat_mul(quat_mul(q1, q2, w_last=True), q3, w_last=True)
    result2 = quat_mul(q1, quat_mul(q2, q3, w_last=True), w_last=True)
    assert torch.allclose(result1, result2, atol=1e-6)

    # Test identity quaternion
    identity = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float32)
    assert torch.allclose(quat_mul(q1, identity, w_last=True), q1)
    assert torch.allclose(quat_mul(identity, q1, w_last=True), q1)


def test_quat_apply_vs_rotate(quaternion_data: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> None:
    q, _, v = quaternion_data

    # Reshape quaternion to match expected dimensions [1, 4]
    q = q.unsqueeze(0)
    v = v.unsqueeze(0)

    # Test that quat_apply and quat_rotate give same results
    result1 = quat_apply(q, v, w_last=True)
    result2 = quat_rotate(q, v, w_last=True)
    assert torch.allclose(result1, result2, atol=1e-6)

    # Test rotation of unit vector
    rotated = quat_apply(q, v, w_last=True)
    assert torch.allclose(torch.norm(rotated, dim=-1), torch.tensor(1.0), atol=1e-6)


def test_quat_conjugate_properties(quaternion_data: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> None:
    q, _, _ = quaternion_data

    # Test conjugate properties
    conj = quat_conjugate(q, w_last=True)
    assert torch.allclose(conj[:3], -q[:3])  # Vector part should be negated
    assert torch.allclose(conj[3], q[3])  # Scalar part should be same

    # Test that conjugate of conjugate is original
    assert torch.allclose(quat_conjugate(conj, w_last=True), q)


def test_quat_unit_normalization(quaternion_data: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> None:
    _, q2, _ = quaternion_data

    # Test that output is unit quaternion
    unit_q = quat_unit(q2)
    assert torch.allclose(torch.norm(unit_q), torch.tensor(1.0), atol=1e-6)

    # Test that already unit quaternion is unchanged
    q1, _, _ = quaternion_data
    assert torch.allclose(quat_unit(q1), q1)


def test_quat_from_angle_axis_rotation() -> None:
    # Test rotation around x-axis
    angle = torch.tensor(np.pi / 2, dtype=torch.float32)
    axis = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32)
    q = quat_from_angle_axis(angle, axis, w_last=True)

    # Should be unit quaternion
    assert torch.allclose(torch.norm(q), torch.tensor(1.0), atol=1e-6)

    # Test rotation of vector
    v = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32)
    rotated = quat_apply(q, v, w_last=True)
    expected = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32)
    assert torch.allclose(rotated, expected, atol=1e-6)


def test_normalize_angle_range() -> None:
    # Test normalization to [-pi, pi]
    angles = torch.tensor([3 * np.pi, -3 * np.pi, np.pi / 2, -np.pi / 2], dtype=torch.float32)
    normalized = normalize_angle(angles)
    assert torch.all(normalized >= -np.pi)
    assert torch.all(normalized <= np.pi)

    # Test that sin and cos are preserved
    original_sin = torch.sin(angles)
    original_cos = torch.cos(angles)
    normalized_sin = torch.sin(normalized)
    normalized_cos = torch.cos(normalized)
    assert torch.allclose(original_sin, normalized_sin, atol=1e-6)
    assert torch.allclose(original_cos, normalized_cos, atol=1e-6)


_WXYZ_FROM_XYZW = [3, 0, 1, 2]


@pytest.mark.parametrize("w_last", [True, False])
def test_heading_to_quat_matches_scipy(w_last: bool) -> None:
    headings = np.array([0.0, 0.7, -2.5])
    expected = Rotation.from_rotvec(np.stack([np.zeros(3), np.zeros(3), headings], axis=-1)).as_matrix()

    quat = heading_to_quat(torch.tensor(headings, dtype=torch.float32), w_last=w_last).numpy()
    quat_xyzw = quat if w_last else quat[:, [1, 2, 3, 0]]

    assert np.allclose(Rotation.from_quat(quat_xyzw).as_matrix(), expected, atol=1e-6)


def test_quat_to_exp_map_matches_scipy_rotvec() -> None:
    rotvec = np.array([[0.5, 0.0, 0.0], [0.0, 2.0, 0.0], [0.3, -0.4, 1.2]])
    quat_xyzw = torch.tensor(Rotation.from_rotvec(rotvec).as_quat(), dtype=torch.float32)

    assert np.allclose(quat_to_exp_map(quat_xyzw).numpy(), rotvec, atol=1e-5)


@pytest.mark.parametrize("w_last", [True, False])
def test_quat_angle_axis_leaves_its_input_unchanged(w_last: bool) -> None:
    quat = torch.tensor(Rotation.from_rotvec([[0.3, -0.4, 1.2], [0.0, 0.0, 0.5]]).as_quat(), dtype=torch.float32)
    if not w_last:
        quat = quat[:, _WXYZ_FROM_XYZW]
    before = quat.clone()

    angle, axis = quat_angle_axis(quat, w_last=w_last)

    assert torch.equal(quat, before)
    assert np.allclose(angle.numpy(), [1.3, 0.5], atol=1e-5)
    assert np.allclose(axis.norm(dim=-1).numpy(), 1.0, atol=1e-6)


@pytest.mark.parametrize("w_last", [True, False])
def test_quat_error_magnitude_matches_scipy(w_last: bool) -> None:
    rot_a = Rotation.from_euler("xyz", [[0.5, 0.3, 1.0], [-1.2, 0.4, 2.0]])
    rot_b = Rotation.from_euler("xyz", [[0.1, -0.6, 0.2], [0.3, 0.3, -0.9]])
    quat_a = torch.tensor(rot_a.as_quat(), dtype=torch.float32)
    quat_b = torch.tensor(rot_b.as_quat(), dtype=torch.float32)
    if not w_last:
        quat_a, quat_b = quat_a[:, _WXYZ_FROM_XYZW], quat_b[:, _WXYZ_FROM_XYZW]

    error = quat_error_magnitude(quat_a, quat_b, w_last=w_last)

    assert np.allclose(error.numpy(), (rot_a * rot_b.inv()).magnitude(), atol=1e-5)
