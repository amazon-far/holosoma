"""Whole-body tracking object observations, expressed in the reference robot frame."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from holosoma.managers.observation.terms import wbt
from holosoma.utils.safe_torch_import import torch

pytestmark = pytest.mark.no_sim


def test_obj_lin_vel_b_rotates_velocity_and_ignores_reference_position(monkeypatch: pytest.MonkeyPatch) -> None:
    half = math.pi / 4  # 90 deg yaw, xyzw
    motion_command = SimpleNamespace(
        robot_ref_pos_w=torch.tensor([[5.0, -3.0, 0.8]]),
        robot_ref_quat_w=torch.tensor([[0.0, 0.0, math.sin(half), math.cos(half)]]),
        simulator_object_lin_vel_w=torch.tensor([[1.0, 0.0, 0.5]]),
    )
    monkeypatch.setattr(wbt, "get_motion_command", lambda _env: motion_command)

    vel_b = wbt.obj_lin_vel_b(SimpleNamespace(num_envs=1, device="cpu"))  # type: ignore[arg-type]

    torch.testing.assert_close(vel_b, torch.tensor([[0.0, -1.0, 0.5]]))
