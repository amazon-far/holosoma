"""Reward terms for locomotion tasks.

These terms are migrated from LeggedRobotBase._reward_* methods to be
compatible with the reward manager system.
"""

from __future__ import annotations

import functools
import numbers
from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

from holosoma.managers.observation.terms.common import (
    base_forward_vector,
    get_base_ang_vel,
    get_base_lin_vel,
    get_projected_gravity,
    gravity_vector,
)

# Re-exported so configs naming these terms under this module keep resolving.
from holosoma.managers.reward.terms.common import limits_dof_pos, penalty_action_rate  # noqa: F401
from holosoma.simulator.plugins.scene_ground import SceneHeightSensor
from holosoma.utils.rotations import (
    quat_apply,
    quat_rotate_inverse,
)
from holosoma.utils.safe_torch_import import torch

if TYPE_CHECKING:
    from holosoma.envs.policy_task import PolicyTask
    from holosoma.managers.command.terms.locomotion import LocomotionGait


@functools.cache
def _pose_weights_tensor(pose_weights: tuple[float, ...], device: str | torch.device) -> torch.Tensor:
    return torch.tensor(pose_weights, device=device, dtype=torch.float32)


def _expected_foot_height(phi: torch.Tensor, swing_height: float) -> torch.Tensor:
    """Expected foot height from gait phase using a cubic Bézier profile."""

    def cubic_bezier_interpolation(y_start: torch.Tensor, y_end: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        y_diff = y_end - y_start
        bezier = x**3 + 3 * (x**2 * (1 - x))
        return y_start + y_diff * bezier

    x = (phi + torch.pi) / (2 * torch.pi)
    stance = cubic_bezier_interpolation(torch.zeros_like(x), torch.full_like(x, swing_height), 2 * x)
    swing = cubic_bezier_interpolation(torch.full_like(x, swing_height), torch.zeros_like(x), 2 * x - 1)
    return torch.where(x <= 0.5, stance, swing)


# ================================================================================================
# Termination Rewards
# ================================================================================================


def termination(env: PolicyTask) -> torch.Tensor:
    """Terminal reward/penalty for early termination (excluding timeouts).

    Args:
        env: The environment instance

    Returns:
        Reward tensor [num_envs]
    """
    return (env.reset_buf * ~env.time_out_buf).float()


# ================================================================================================
# Penalty Rewards
# ================================================================================================


def penalty_orientation(env: PolicyTask) -> torch.Tensor:
    """Penalize non-flat base orientation.

    Args:
        env: The environment instance

    Returns:
        Reward tensor [num_envs]
    """
    projected = get_projected_gravity(env)
    return torch.sum(torch.square(projected[:, :2]), dim=1)


def _is_axis_index(value: object) -> bool:
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def penalty_feet_ori(
    env: PolicyTask, feet: Sequence[str] = ("#feet",), sole_axes: Sequence[int] = (0, 1)
) -> torch.Tensor:
    """Penalize feet orientation deviation from flat.

    Args:
        env: The environment instance
        feet: Foot bodies (exact names or ``#tag`` references); the per-foot penalty is summed over them
        sole_axes: The two foot-frame axes spanning the sole plane; gravity projected onto them is the tilt.
            ``(0, 1)`` for a z-up foot frame, ``(0, 2)`` for a foot link whose x-z plane is the sole.

    Returns:
        Reward tensor [num_envs]
    """
    axes = [int(a) for a in sole_axes] if all(_is_axis_index(a) for a in sole_axes) else []
    if len(axes) != 2 or len(set(axes)) != 2 or not all(0 <= a <= 2 for a in axes):
        raise ValueError(
            f"penalty_feet_ori: sole_axes must be two distinct integer axes in 0..2, got {list(sole_axes)}"
        )
    idx = env.robot_names.resolve_body_indices(feet)
    quats = env.simulator.rigid_body_quat_w[:, idx]  # [N, F, 4]
    num_envs, num_feet = quats.shape[:2]
    gravity = gravity_vector(env).unsqueeze(1).expand(-1, num_feet, -1).reshape(-1, 3)
    foot_gravity = quat_rotate_inverse(quats.reshape(-1, 4), gravity, w_last=True).reshape(num_envs, num_feet, 3)
    tilt = foot_gravity[..., axes]
    return torch.sum(torch.sum(torch.square(tilt), dim=-1) ** 0.5, dim=1)


# ================================================================================================
# Tracking and Task Rewards
# ================================================================================================


def tracking_lin_vel(env: PolicyTask, tracking_sigma: float = 0.25) -> torch.Tensor:
    """Reward tracking of linear velocity commands (xy axes).

    Uses exponential reward: exp(-error / sigma)

    Args:
        env: The environment instance
        tracking_sigma: Sigma for exponential reward scaling

    Returns:
        Reward tensor [num_envs]
    """
    commands = env.command_manager.commands
    lin_vel_error = torch.sum(torch.square(commands[:, :2] - get_base_lin_vel(env)[:, :2]), dim=1)
    return torch.exp(-lin_vel_error / tracking_sigma)


def tracking_ang_vel(env: PolicyTask, tracking_sigma: float = 0.25) -> torch.Tensor:
    """Reward tracking of angular velocity commands (yaw).

    Uses exponential reward: exp(-error / sigma)

    Args:
        env: The environment instance
        tracking_sigma: Sigma for exponential reward scaling

    Returns:
        Reward tensor [num_envs]
    """
    commands = env.command_manager.commands
    ang_vel = get_base_ang_vel(env)
    ang_vel_error = torch.square(commands[:, 2] - ang_vel[:, 2])
    return torch.exp(-ang_vel_error / tracking_sigma)


def penalty_ang_vel_xy(env: PolicyTask) -> torch.Tensor:
    """Penalize xy axes base angular velocity.

    Args:
        env: The environment instance

    Returns:
        Reward tensor [num_envs]
    """
    ang_vel = get_base_ang_vel(env)
    return torch.sum(torch.square(ang_vel[:, :2]), dim=1)


def penalty_close_feet_xy(
    env: PolicyTask, close_feet_threshold: float = 0.05, feet: Sequence[str] = ("#feet",)
) -> torch.Tensor:
    """Penalize when feet are too close together in xy plane.

    Args:
        env: The environment instance
        close_feet_threshold: Minimum distance threshold between feet
        feet: The left/right foot pair (exact names or ``#tag`` references); must resolve to exactly 2 bodies

    Returns:
        Reward tensor [num_envs]
    """
    idx = env.robot_names.resolve_body_indices(feet)
    if idx.numel() != 2:
        raise ValueError(
            f"penalty_close_feet_xy is a lateral left/right pair term: feet={list(feet)!r} resolved to "
            f"{idx.numel()} bodies ({env.robot_names.resolve_body_names(feet)}), expected exactly 2."
        )
    feet_xy = env.simulator.rigid_body_pos_w[:, idx, :2]  # [N, 2, 2]
    left_foot_xy, right_foot_xy = feet_xy[:, 0], feet_xy[:, 1]

    # Get base orientation
    base_forward = quat_apply(env.simulator.base_quat, base_forward_vector(env), w_last=True)
    base_yaw = torch.atan2(base_forward[:, 1], base_forward[:, 0])

    # Calculate perpendicular distance in base-local coordinates
    feet_distance = torch.abs(
        torch.cos(base_yaw) * (left_foot_xy[:, 1] - right_foot_xy[:, 1])
        - torch.sin(base_yaw) * (left_foot_xy[:, 0] - right_foot_xy[:, 0])
    )

    # Return penalty when feet are too close
    return (feet_distance < close_feet_threshold).float()


def _height_sensor(env: PolicyTask, name: str | None) -> SceneHeightSensor:
    if name is not None:
        sensor = env.installed_plugins.get(name)
        if isinstance(sensor, SceneHeightSensor):
            return sensor
        raise ValueError(f"Set plugin.{name}:scene-height to give the height reward a scene height sensor.")

    sensors = [plugin for plugin in env.installed_plugins.values() if isinstance(plugin, SceneHeightSensor)]
    if len(sensors) == 1:
        return sensors[0]
    if sensors:
        raise ValueError("Multiple scene height sensors are installed. Set height_plugin to a plugin slot name.")
    raise ValueError("The height reward needs a scene height sensor. Add one with plugin.heights:scene-height.")


def base_height(
    env: PolicyTask,
    desired_base_height: float = 0.89,
    zero_vel_penalty_scale: float = 1.0,
    stance_penalty_scale: float = 1.0,
    height_plugin: str | None = None,
) -> torch.Tensor:
    """Penalize base height away from target.

    Args:
        env: The environment instance
        desired_base_height: Target base height
        zero_vel_penalty_scale: Multiplier for base height penalty when robot has zero velocity commands
        stance_penalty_scale: Multiplier for base height penalty when robot is in stance mode
        height_plugin: Slot name of the scene height sensor to read.

    Returns:
        Reward tensor [num_envs]
    """
    terrain_state = env.terrain_manager.get_term("locomotion_terrain") if height_plugin is None else None
    if terrain_state is not None:
        heights = terrain_state.base_heights
    else:
        heights, _ = _height_sensor(env, height_plugin).read_base()
    base_height_penalty = torch.square(heights - desired_base_height)

    # Apply stronger penalty for zero velocity commands if configured
    if zero_vel_penalty_scale != 1.0:
        commands = env.command_manager.commands
        zero_vel_mask = torch.norm(commands[:, :2], dim=1) < 0.1
        base_height_penalty = torch.where(
            zero_vel_mask, base_height_penalty * zero_vel_penalty_scale, base_height_penalty
        )

    # Apply stronger penalty for stance mode if configured (used in decoupled locomotion)
    if stance_penalty_scale != 1.0 and hasattr(env, "stance_mask"):
        base_height_penalty = torch.where(
            env.stance_mask, base_height_penalty * stance_penalty_scale, base_height_penalty
        )

    return base_height_penalty


def feet_phase(
    env: PolicyTask, swing_height: float = 0.08, tracking_sigma: float = 0.25, height_plugin: str | None = None
) -> torch.Tensor:
    """Reward for tracking desired foot height based on gait phase.

    Based on MuJoCo Playground's implementation.

    Args:
        env: The environment instance
        swing_height: Maximum height during swing phase
        tracking_sigma: Sigma for exponential reward scaling
        height_plugin: Slot name of the scene height sensor to read.

    Returns:
        Reward tensor [num_envs]
    """
    # Foot heights relative to the terrain, one column per foot: [N, F]
    terrain_state = env.terrain_manager.get_term("locomotion_terrain") if height_plugin is None else None
    if terrain_state is not None:
        feet_heights = terrain_state.feet_heights
    else:
        feet_heights, _ = _height_sensor(env, height_plugin).read_feet()
    gait_state = cast("LocomotionGait", env.command_manager.get_term("locomotion_gait"))
    phase = cast("torch.Tensor", gait_state.phase)  # [N, F]
    if feet_heights.ndim != 2 or feet_heights.shape[1] != phase.shape[1]:
        hint = (
            "Declare the robot's 'feet_height' body tag (or set TerrainTermCfg.feet_height_bodies) "
            "so the terrain term raycasts one height per foot."
            if terrain_state is not None
            else "Configure the scene height sensor with one body per gait phase column."
        )
        raise ValueError(
            f"feet_phase needs one terrain foot height per gait phase column: feet_heights has shape "
            f"{tuple(feet_heights.shape)}, phase has {phase.shape[1]} columns. {hint}"
        )

    # Expected foot height from the phase, per foot; squared error summed over feet
    expected_heights = _expected_foot_height(phase, swing_height)
    total_error = torch.sum(torch.square(feet_heights - expected_heights), dim=1)

    return torch.exp(-total_error / tracking_sigma)


def pose(
    env: PolicyTask,
    pose_weights: list[float],
) -> torch.Tensor:
    """Reward for maintaining default pose.

    Penalizes deviation from default joint positions with weighted importance.

    Args:
        env: The environment instance
        pose_weights: List of weights for each DOF (must match num_dof)

    Returns:
        Reward tensor [num_envs]
    """
    # Get current joint positions
    qpos = env.simulator.dof_pos

    weights = _pose_weights_tensor(tuple(pose_weights), env.device)

    # Calculate squared deviation from default pose
    # Use env.default_dof_pos which is already set up from robot config
    pose_error = torch.square(qpos - env.default_dof_pos)

    # Weight and sum the errors
    weighted_error = pose_error * weights.unsqueeze(0)

    return torch.sum(weighted_error, dim=1)


def penalty_stumble(env: PolicyTask, feet: Sequence[str] = ("#feet",)) -> torch.Tensor:
    """Penalize feet hitting vertical surfaces.

    Args:
        env: The environment instance
        feet: Foot bodies (exact names or ``#tag`` references)

    Returns:
        Reward tensor [num_envs]
    """
    idx = env.robot_names.resolve_body_indices(feet)
    return torch.any(
        torch.norm(env.simulator.contact_forces[:, idx, :2], dim=2)
        > 4 * torch.abs(env.simulator.contact_forces[:, idx, 2]),
        dim=1,
    )


def alive(env: PolicyTask) -> torch.Tensor:
    """Reward for staying alive.

    Args:
        env: The environment instance

    Returns:
        Reward tensor [num_envs]
    """
    return torch.ones(env.num_envs, dtype=torch.float, device=env.device)
