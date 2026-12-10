"""Reward terms of the Holosoma trackers."""

from __future__ import annotations

import functools
import math
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import torch

from holosoma.config_types.reward import RewardTermCfg
from holosoma.managers.command.terms.wbt import MotionCommand
from holosoma.managers.reward.terms.wbt import UndesiredContacts
from holosoma.simulator.shared.dof_limits import soft_limits
from holosoma.utils.path import resolve_asset_path
from holosoma.utils.rotations import quat_apply, quat_inverse
from holosoma_tracker.terms.common import motion_command


def _raise_if_non_finite(values: torch.Tensor, description: str) -> None:
    """Raise a ``FloatingPointError`` if ``values`` (environments first) holds a NaN or inf.

    On CUDA the check is an asynchronous device assert, so it adds no host sync; on CPU the error names up to ten of
    the environments involved.
    """
    invalid = ~torch.isfinite(values)
    if values.device.type == "cuda":
        torch._assert_async(~torch.any(invalid), f"{description}: non-finite values")
        return
    if not torch.any(invalid):
        return

    env_ids = torch.where(invalid.reshape(invalid.shape[0], -1).any(dim=1))[0]
    shown_ids = env_ids[:10].detach().cpu().tolist()
    suffix = "" if env_ids.numel() <= len(shown_ids) else f" (showing {len(shown_ids)} of {env_ids.numel()})"
    raise FloatingPointError(f"{description}: non-finite values; env_ids={shown_ids}{suffix}")


@functools.lru_cache(maxsize=64)
def _name_indices(names: tuple[str, ...], among: tuple[str, ...], device: str) -> torch.Tensor:
    return torch.tensor([among.index(name) for name in names if name in among], dtype=torch.long, device=device)


@functools.lru_cache(maxsize=64)
def _offsets(offsets: tuple[tuple[float, ...], ...], device: str) -> torch.Tensor:
    return torch.tensor(offsets, dtype=torch.float32, device=device)


def _tracked_indices(command: MotionCommand, body_names: Sequence[str], device: torch.device | str) -> torch.Tensor:
    """Positions of ``body_names`` among the tracked bodies; names that are not tracked are skipped."""
    return _name_indices(tuple(body_names), tuple(command.motion_cfg.body_names_to_track), str(device))


def motion_local_body_position_error_exp(
    env: Any, sigma: float, body_names: Sequence[str], body_offsets: Sequence[Sequence[float]] | None = None
) -> torch.Tensor:
    """``exp(-mean squared error / sigma^2)`` of body points, each expressed in its own anchor frame (position and
    full orientation of the reference anchor for the reference, of the robot anchor for the robot). ``body_offsets``
    move each point along its body frame."""
    command = motion_command(env)
    indices = _tracked_indices(command, body_names, env.device)
    if indices.numel() == 0:
        return torch.zeros(env.num_envs, device=env.device)
    reference = command.body_pos_w[:, indices]
    robot = command.robot_body_pos_w[:, indices]
    if body_offsets is not None:
        if len(body_offsets) != len(body_names):
            raise ValueError("body_offsets must hold one xyz offset per body name")
        tracked = set(command.motion_cfg.body_names_to_track)
        selected = tuple(
            tuple(float(v) for v in offset)
            for name, offset in zip(body_names, body_offsets, strict=False)
            if name in tracked
        )
        offsets = _offsets(selected, str(reference.device)).to(reference.dtype)
        offsets = offsets.unsqueeze(0).expand(reference.shape[0], -1, -1)
        reference = reference + quat_apply(command.body_quat_w[:, indices], offsets, w_last=True)
        robot = robot + quat_apply(command.robot_body_quat_w[:, indices], offsets, w_last=True)
    count = int(indices.numel())
    reference_anchor = command.ref_quat_w[:, None, :].expand(-1, count, -1)
    robot_anchor = command.robot_ref_quat_w[:, None, :].expand(-1, count, -1)
    reference_local = quat_apply(
        quat_inverse(reference_anchor, w_last=True), reference - command.ref_pos_w[:, None, :], w_last=True
    )
    robot_local = quat_apply(
        quat_inverse(robot_anchor, w_last=True), robot - command.robot_ref_pos_w[:, None, :], w_last=True
    )
    error = torch.sum(torch.square(reference_local - robot_local), dim=-1)
    return torch.exp(-error.mean(-1) / sigma**2)


def anti_shake_ang_vel_l2(
    env: Any,
    body_names: Sequence[str],
    threshold: float = 1.5,
    max_excess: float | None = None,
    reduction: Literal["sum", "mean"] = "sum",
) -> torch.Tensor:
    """Squared excess of each listed tracked body's angular speed over ``threshold`` (rad/s), optionally bounded by
    ``max_excess``. Slow tracking motion costs nothing."""
    if reduction not in ("sum", "mean"):
        raise ValueError(f"reduction must be 'sum' or 'mean', got {reduction!r}")
    command = motion_command(env)
    indices = _tracked_indices(command, body_names, env.device)
    if indices.numel() == 0:
        return torch.zeros(env.num_envs, device=env.device)
    angular_velocity = command.robot_body_ang_vel_w[:, indices]
    _raise_if_non_finite(angular_velocity, "Body angular velocities")
    excess = torch.clamp(torch.linalg.norm(angular_velocity, dim=-1) - float(threshold), min=0.0)
    if max_excess is not None:
        if not math.isfinite(max_excess) or max_excess <= 0.0:
            raise ValueError(f"max_excess must be finite and positive, got {max_excess}")
        excess = excess.clamp_max(float(max_excess))
    squared = excess.square()
    return squared.mean(dim=-1) if reduction == "mean" else squared.sum(dim=-1)


def penalty_joint_acc_ankles(env: Any, max_abs_acceleration: float | None = None) -> torch.Tensor:
    """Sum of squared ankle joint accelerations, each optionally bounded by ``max_abs_acceleration`` first."""
    simulator = env.simulator
    dof_acc = getattr(simulator, "dof_acc", None)
    if dof_acc is None:
        robot_data = getattr(getattr(simulator, "_robot", None), "data", None)
        joint_acc = getattr(robot_data, "joint_acc", None)
        dof_ids = getattr(simulator, "dof_ids", None)
        if joint_acc is None or dof_ids is None:
            raise RuntimeError("the ankle-acceleration penalty needs simulator.dof_acc or the IsaacLab joint_acc")
        dof_acc = joint_acc[:, dof_ids]
    dof_names = tuple(env.dof_names)
    indices = _name_indices(tuple(name for name in dof_names if "ankle" in name), dof_names, str(dof_acc.device))
    ankle_acc = dof_acc[:, indices]
    _raise_if_non_finite(ankle_acc, "Ankle accelerations")
    if max_abs_acceleration is not None:
        if not math.isfinite(max_abs_acceleration) or max_abs_acceleration <= 0.0:
            raise ValueError(f"max_abs_acceleration must be finite and positive, got {max_abs_acceleration}")
        ankle_acc = ankle_acc.clamp(min=-max_abs_acceleration, max=max_abs_acceleration)
    return torch.sum(torch.square(ankle_acc), dim=-1)


class UndesiredContactsRecentSubsteps(UndesiredContacts):
    """``UndesiredContacts`` over the last ``substeps`` physics substeps of the control step only.

    The trackers trained with a contact sensor that kept the three most recent physics steps of each 200 Hz / 50 Hz
    control step; core records all of them.
    """

    def __init__(self, cfg: RewardTermCfg, env: Any) -> None:
        super().__init__(cfg, env)
        self.substeps = int(cfg.params.get("substeps", 3))
        if self.substeps < 1:
            raise ValueError(f"substeps must be at least 1, got {self.substeps}")

    def _in_contact(self) -> torch.Tensor:
        """Whether each penalized body's contact force exceeded the threshold in any of the last substeps."""
        forces = self.env.simulator.contact_recorder.recorded_forces[:, -self.substeps :]
        magnitude = torch.norm(forces[:, :, self.undesired_contacts_body_indexes], dim=-1)
        return torch.max(magnitude, dim=1)[0] > self.threshold

    def __call__(self, env: Any, **kwargs: Any) -> torch.Tensor:
        return torch.sum(self._in_contact(), dim=1)


DEFAULT_REFERENCE_CONTACT_MARGIN = 0.02
"""Height (m) above the clip's ground (z = 0) up to which a reference collider counts as in contact."""

ColliderSegment = tuple[float, tuple[float, float, float], tuple[float, float, float]]


def _rpy_matrix(rpy: Sequence[float]) -> list[list[float]]:
    roll, pitch, yaw = rpy
    cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ]


def urdf_collider_segments(urdf_path: str | Path) -> dict[str, list[ColliderSegment | None]]:
    """Each link's own collision primitives as ``(radius, a, b)`` segments in the link frame, the way IsaacSim builds
    them with ``replace_cylinder_with_capsule``: a cylinder is the capsule of its axis, a sphere a zero-length
    segment, a box its 8 corners (radius 0). A mesh collider is ``None`` (its lowest point needs the mesh)."""
    root = ET.parse(urdf_path).getroot()  # noqa: S314 (the robot asset of the preset, not untrusted input)
    colliders: dict[str, list[ColliderSegment | None]] = {}
    for link in root.findall("link"):
        segments: list[ColliderSegment | None] = []
        for collision in link.findall("collision"):
            geometry = collision.find("geometry")
            if geometry is None or len(geometry) == 0:
                continue
            shape = geometry[0]
            origin = collision.find("origin")
            xyz = [float(v) for v in (origin.get("xyz", "0 0 0") if origin is not None else "0 0 0").split()]
            rotation = _rpy_matrix(
                [float(v) for v in (origin.get("rpy", "0 0 0") if origin is not None else "0 0 0").split()]
            )
            if shape.tag == "cylinder":
                half = float(shape.get("length", "0")) / 2
                axis = [rotation[0][2], rotation[1][2], rotation[2][2]]
                start = (xyz[0] - half * axis[0], xyz[1] - half * axis[1], xyz[2] - half * axis[2])
                end = (xyz[0] + half * axis[0], xyz[1] + half * axis[1], xyz[2] + half * axis[2])
                segments.append((float(shape.get("radius", "0")), start, end))
            elif shape.tag == "sphere":
                center = (xyz[0], xyz[1], xyz[2])
                segments.append((float(shape.get("radius", "0")), center, center))
            elif shape.tag == "box":
                half_size = [float(v) / 2 for v in shape.get("size", "0 0 0").split()]
                for sx in (-1, 1):
                    for sy in (-1, 1):
                        for sz in (-1, 1):
                            local = (sx * half_size[0], sy * half_size[1], sz * half_size[2])
                            x, y, z = (xyz[i] + sum(rotation[i][j] * local[j] for j in range(3)) for i in range(3))
                            segments.append((0.0, (x, y, z), (x, y, z)))
            else:
                segments.append(None)
        if segments:
            colliders[str(link.get("name"))] = segments
    return colliders


def _quat_xyzw_z_row(quat: torch.Tensor) -> torch.Tensor:
    """The world-z row of the rotation matrix of ``xyzw`` quaternions."""
    x, y, z, w = quat.unbind(-1)
    return torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], dim=-1)


class ReferenceAwareUndesiredContacts(UndesiredContactsRecentSubsteps):
    """``UndesiredContactsRecentSubsteps`` without the contacts the reference motion itself makes.

    A penalized body's contact does not count on frames where the reference puts that body on the ground: its lowest
    collider point, from the reference body pose, at most ``reference_contact_margin`` above the clip's ground (z = 0
    of the motion frame). Kneeling, sitting, lying and crawling clips need exactly those contacts. The colliders are
    read from the robot's URDF as IsaacSim builds them (``urdf_collider_segments``), so the test matches the simulated
    geometry; a penalized body without a collider never touches anything and is never exempt.

    The 2 cm default covers the corpus ground conventions (a few millimetres either side of z = 0), the rough-terrain
    heights, and the reference-to-robot pose error of a tracked contact; a body the reference holds higher than that
    is penalized as before.
    """

    PARAMS = frozenset({"threshold", "undesired_contacts_body_names", "substeps", "reference_contact_margin"})
    """The parameters the term reads; any other one means a config written under names from an earlier version."""

    def __init__(self, cfg: RewardTermCfg, env: Any) -> None:
        unknown = sorted(set(cfg.params) - self.PARAMS)
        if unknown:
            raise ValueError(
                f"undesired_contacts: unknown parameters {unknown}: this config uses names from an earlier version; "
                "regenerate it with the current release"
            )
        super().__init__(cfg, env)
        self.reference_contact_margin = float(
            cfg.params.get("reference_contact_margin", DEFAULT_REFERENCE_CONTACT_MARGIN)
        )
        asset = env.robot_config.asset
        if not asset.replace_cylinder_with_capsule:
            raise NotImplementedError("reference-aware contacts assume replace_cylinder_with_capsule")
        body_names = list(self.env.simulator.body_names)
        names = [body_names[int(index)] for index in self.undesired_contacts_body_indexes.tolist()]
        colliders = urdf_collider_segments(resolve_asset_path(asset.urdf_file, asset.asset_root))
        rows: list[list[ColliderSegment]] = []
        for name in names:
            segments = colliders.get(name, [])
            if any(segment is None for segment in segments):
                raise NotImplementedError(f"{name}: a penalized body with a mesh collider")
            rows.append([segment for segment in segments if segment is not None])
        # Padded per-body segment table (num_penalized, max_segments, 7): radius, a, b. Padding never wins the min.
        width = max([len(row) for row in rows] + [1])
        table = torch.zeros(len(names), width, 7)
        valid = torch.zeros(len(names), width, dtype=torch.bool)
        for body, row in enumerate(rows):
            for slot, (radius, start, end) in enumerate(row):
                table[body, slot] = torch.tensor([radius, *start, *end])
                valid[body, slot] = True
        self.penalized_body_names = names
        self._segments = table.to(self.env.device)
        self._valid = valid.to(self.env.device)

    def reference_lowest_collider_z(self) -> torch.Tensor:
        """``(num_envs, num_penalized)``: lowest collider point of each penalized body in the reference, in the motion
        frame."""
        command = motion_command(self.env)
        motion = command.motion
        robot_indexes = self.undesired_contacts_body_indexes
        motion_indexes = motion._body_indexes.to(robot_indexes.device)[robot_indexes]
        steps = command.time_steps[:, None]
        position = motion._body_pos_w[steps, motion_indexes]
        z_row = _quat_xyzw_z_row(motion._body_quat_w[steps, motion_indexes])
        segments = self._segments
        start = position[..., 2:3] + torch.einsum("ebj,bkj->ebk", z_row, segments[..., 1:4])
        end = position[..., 2:3] + torch.einsum("ebj,bkj->ebk", z_row, segments[..., 4:7])
        lowest = torch.minimum(start, end) - segments[..., 0]
        lowest = torch.where(self._valid, lowest, torch.full_like(lowest, float("inf")))
        return lowest.min(dim=-1).values

    def __call__(self, env: Any, **kwargs: Any) -> torch.Tensor:
        reference_contact = self.reference_lowest_collider_z() <= self.reference_contact_margin
        return torch.sum(self._in_contact() & ~reference_contact, dim=1)


def limits_dof_pos(env: Any, soft_dof_pos_limit: float = 0.95, max_excess: float | None = None) -> torch.Tensor:
    """The core ``limits_dof_pos`` penalty with each joint's excess past its soft limit capped at ``max_excess`` (rad).

    Within the soft-to-hard gap the cap does not bind; it bounds the penalty when a physics blow-up drives a joint far
    past its limits. ``None`` is the uncapped core penalty.
    """
    lower_soft_limit, upper_soft_limit = soft_limits(
        env.simulator.get_dof_limits_properties()[0], soft_dof_pos_limit
    ).unbind(1)
    out_of_limits = -(env.simulator.dof_pos - lower_soft_limit).clip(max=0.0)
    out_of_limits += (env.simulator.dof_pos - upper_soft_limit).clip(min=0.0)
    if max_excess is not None:
        out_of_limits = out_of_limits.clamp(max=float(max_excess))
    return torch.sum(out_of_limits, dim=1)


__all__ = [
    "DEFAULT_REFERENCE_CONTACT_MARGIN",
    "ReferenceAwareUndesiredContacts",
    "UndesiredContactsRecentSubsteps",
    "anti_shake_ang_vel_l2",
    "limits_dof_pos",
    "motion_local_body_position_error_exp",
    "penalty_joint_acc_ankles",
    "urdf_collider_segments",
]
