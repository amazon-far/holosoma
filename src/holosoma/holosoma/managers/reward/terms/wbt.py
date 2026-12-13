"""Reward terms for Whole Body Tracking tasks."""

from __future__ import annotations

import functools
import re
from typing import TYPE_CHECKING, Any

import torch
from loguru import logger

from holosoma.config_types.reward import RewardTermCfg
from holosoma.managers.command.terms.wbt import MotionCommand
from holosoma.managers.reward.base import RewardTermBase

# Re-exported so configs naming these terms under this module keep resolving.
from holosoma.managers.reward.terms.common import limits_dof_pos, penalty_action_rate  # noqa: F401
from holosoma.utils.rotations import quat_error_magnitude

if TYPE_CHECKING:
    from holosoma.envs.policy_task import PolicyTask


def get_motion_command(env: PolicyTask) -> MotionCommand:
    """The environment's ``motion_command`` term."""
    motion_command = env.command_manager.get_state("motion_command")
    assert motion_command is not None, "motion_command not found in command manager"
    assert isinstance(motion_command, MotionCommand), f"Expected MotionCommand, got {type(motion_command)}"
    return motion_command


@functools.lru_cache(maxsize=64)
def _body_index_tensor(body_names: tuple[str, ...], tracked: tuple[str, ...], device: str) -> torch.Tensor:
    missing = [name for name in body_names if name not in tracked]
    if missing:
        raise ValueError(f"body_names {missing} are not tracked; tracked bodies: {list(tracked)}")
    return torch.tensor([tracked.index(name) for name in body_names], dtype=torch.long, device=device)


def tracked_body_indices(motion_command: MotionCommand, body_names: list[str] | None) -> torch.Tensor | slice:
    """Indices of ``body_names`` within the tracked bodies (``body_names_to_track``); every tracked body if None."""
    if body_names is None:
        return slice(None)
    tracked = tuple(motion_command.motion_cfg.body_names_to_track)
    return _body_index_tensor(tuple(body_names), tracked, str(motion_command.device))


def body_error_exp(
    motion_command: MotionCommand, error: torch.Tensor, body_names: list[str] | None, sigma: float
) -> torch.Tensor:
    """``exp(-mean error / sigma**2)``, the mean over ``body_names`` (every tracked body if None)."""
    return torch.exp(-error[:, tracked_body_indices(motion_command, body_names)].mean(-1) / sigma**2)


#########################################################################################################
## terms specific to Whole Body Tracking
#########################################################################################################

# ================================================================================================
# Robot Tracking Rewards
# ================================================================================================


def motion_global_ref_position_error_exp(env: PolicyTask, sigma: float) -> torch.Tensor:
    motion_command = get_motion_command(env)
    error = torch.sum(torch.square(motion_command.ref_pos_w - motion_command.robot_ref_pos_w), dim=-1)
    return torch.exp(-error / sigma**2)


def motion_global_ref_orientation_error_exp(env: PolicyTask, sigma: float) -> torch.Tensor:
    motion_command = get_motion_command(env)
    error = quat_error_magnitude(motion_command.ref_quat_w, motion_command.robot_ref_quat_w) ** 2
    return torch.exp(-error / sigma**2)


def motion_relative_body_position_error_exp(env: PolicyTask, sigma: float) -> torch.Tensor:
    motion_command = get_motion_command(env)
    error = torch.sum(torch.square(motion_command.body_pos_relative_w - motion_command.robot_body_pos_w), dim=-1)
    return torch.exp(-error.mean(-1) / sigma**2)


def motion_relative_body_orientation_error_exp(
    env: PolicyTask, sigma: float, body_names: list[str] | None = None
) -> torch.Tensor:
    motion_command = get_motion_command(env)
    error = quat_error_magnitude(motion_command.body_quat_relative_w, motion_command.robot_body_quat_w) ** 2
    return body_error_exp(motion_command, error, body_names, sigma)


def motion_global_body_position_error_exp(
    env: PolicyTask, sigma: float, body_names: list[str] | None = None
) -> torch.Tensor:
    """World-frame body position tracking (no re-anchoring: accumulated root drift is penalized)."""
    motion_command = get_motion_command(env)
    error = torch.sum(torch.square(motion_command.body_pos_w - motion_command.robot_body_pos_w), dim=-1)
    return body_error_exp(motion_command, error, body_names, sigma)


def motion_global_body_orientation_error_exp(
    env: PolicyTask, sigma: float, body_names: list[str] | None = None
) -> torch.Tensor:
    """World-frame body orientation tracking."""
    motion_command = get_motion_command(env)
    error = quat_error_magnitude(motion_command.body_quat_w, motion_command.robot_body_quat_w) ** 2
    return body_error_exp(motion_command, error, body_names, sigma)


def motion_global_body_lin_vel(env: PolicyTask, sigma: float, body_names: list[str] | None = None) -> torch.Tensor:
    motion_command = get_motion_command(env)
    error = torch.sum(torch.square(motion_command.body_lin_vel_w - motion_command.robot_body_lin_vel_w), dim=-1)
    return body_error_exp(motion_command, error, body_names, sigma)


def motion_global_body_ang_vel(env: PolicyTask, sigma: float, body_names: list[str] | None = None) -> torch.Tensor:
    motion_command = get_motion_command(env)
    error = torch.sum(torch.square(motion_command.body_ang_vel_w - motion_command.robot_body_ang_vel_w), dim=-1)
    return body_error_exp(motion_command, error, body_names, sigma)


# ================================================================================================
# Object Tracking Rewards
# ================================================================================================


def object_global_ref_position_error_exp(env: PolicyTask, sigma: float) -> torch.Tensor:
    motion_command = get_motion_command(env)
    error = torch.sum(torch.square(motion_command.object_pos_w - motion_command.simulator_object_pos_w), dim=-1)
    return torch.exp(-error / sigma**2)


def object_global_ref_orientation_error_exp(env: PolicyTask, sigma: float) -> torch.Tensor:
    motion_command = get_motion_command(env)
    error = quat_error_magnitude(motion_command.object_quat_w, motion_command.simulator_object_quat_w) ** 2
    return torch.exp(-error / sigma**2)


# ================================================================================================
# Undesired Contacts Rewards
# ================================================================================================


class UndesiredContacts(RewardTermBase):
    def __init__(self, cfg: RewardTermCfg, env: PolicyTask):
        super().__init__(cfg, env)
        self.env = env
        pattern = cfg.params.get("undesired_contacts_body_names", "")
        body_names = self.env.simulator.body_names
        undesired_contacts_body_names = [body_name for body_name in body_names if re.match(pattern, body_name)]
        # The default empty pattern "" matches every body, so an empty result can only come from an
        # explicit, non-empty pattern that matched nothing: warn
        if pattern and not undesired_contacts_body_names:
            logger.warning(
                f"UndesiredContacts: pattern '{pattern}' matched no body names in "
                f"{body_names}; contact penalty will be a permanent no-op (always zero)."
            )
        self.undesired_contacts_body_indexes = self._get_index_of_a_in_b(
            undesired_contacts_body_names,
            body_names,
            self.env.device,
        )
        self.threshold = cfg.params.get("threshold", 1.0)

    def __call__(self, env: PolicyTask, **kwargs: Any) -> torch.Tensor:
        # (num_envs, decimation, num_bodies, 3) — every substep of the control step just finished
        net_contact_forces = self.env.simulator.contact_recorder.recorded_forces
        is_contact = (
            torch.max(torch.norm(net_contact_forces[:, :, self.undesired_contacts_body_indexes], dim=-1), dim=1)[0]
            > self.threshold
        )
        return torch.sum(is_contact, dim=1)

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        pass

    #########################################################################################################
    ## Internal Helper functions
    #########################################################################################################
    def _get_index_of_a_in_b(self, a_names: list[str], b_names: list[str], device: str = "cpu") -> torch.Tensor:
        indexes = []
        for name in a_names:
            assert name in b_names, f"The specified name ({name}) doesn't exist: {b_names}"
            indexes.append(b_names.index(name))
        return torch.tensor(indexes, dtype=torch.long, device=device)
