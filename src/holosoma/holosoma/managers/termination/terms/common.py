"""Common termination term helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from loguru import logger

from holosoma.config_types.simulator import MujocoBackend
from holosoma.hooks import Phase
from holosoma.managers.termination.base import TerminationTermBase
from holosoma.utils.safe_torch_import import torch

if TYPE_CHECKING:
    from holosoma.config_types.termination import TerminationTermCfg

PHYSICS_DIVERGED_REASON = "physics_diverged"
"""Reason that labels episodes ended by :class:`PhysicsDiverged`."""


def timeout_exceeded(env: Any, **_: Any) -> torch.Tensor:
    """Terminate environments that exceeded the maximum episode length."""
    return env.episode_length_buf > env.max_episode_length


class PhysicsDiverged(TerminationTermBase):
    """Terminate environments whose physics went non-finite or whose speed exceeded ``max_abs_qvel``.

    Checked at ``FRAME_END`` before sensors capture, over the robot root, joint and object states. A diverged env is
    put at rest at its configured start pose (the task's reset writes, with zero velocities; episode-start plugins do
    not re-run) and its episode ends that frame. ``rest_hook`` orders frame readers after that write.
    Params: ``max_abs_qvel`` (rad/s or m/s, any root, joint or object velocity; ``None`` checks finiteness only).
    Ended episodes get the :data:`PHYSICS_DIVERGED_REASON` reason.
    """

    def __init__(self, cfg: TerminationTermCfg, env: Any) -> None:
        super().__init__(cfg, env)
        max_abs_qvel = cfg.params.get("max_abs_qvel")
        self._max_abs_qvel = float("inf") if max_abs_qvel is None else float(max_abs_qvel)
        self.diverged = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self._warned = torch.zeros_like(self.diverged)
        sim_config = env.config.simulator.config
        if sim_config.name == "mujoco" and sim_config.mujoco_backend == MujocoBackend.CLASSIC:
            import mujoco

            # Leave bad states for this check instead of MuJoCo resetting them to qpos0.
            env.simulator.backend.model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_AUTORESET
        self.rest_hook = env.hooks.add(
            Phase.FRAME_END, self._rest_diverged, name="physics_diverged.rest", before=env.simulator.sensor_capture_hook
        )

    def _find_diverged(self) -> torch.Tensor:
        simulator = self.env.simulator
        root, objects = simulator.robot_root_states, simulator.object_root_states
        positions = torch.cat((root[:, :7], simulator.dof_pos, objects[..., :7].flatten(1)), dim=1)
        velocities = torch.cat((root[:, 7:], simulator.dof_vel, objects[..., 7:].flatten(1)), dim=1)
        # Non-finite velocities fail the comparison too.
        diverged = ~(torch.isfinite(positions).all(1) & (velocities.abs() < self._max_abs_qvel).all(1))
        native = simulator._find_diverged_envs(self._max_abs_qvel)
        return diverged if native is None else diverged | native

    def _rest_diverged(self) -> None:
        self.diverged = self._find_diverged()
        if not bool(self.diverged.any()):
            return
        env, simulator = self.env, self.env.simulator
        env_ids = self.diverged.nonzero().flatten()
        simulator._rest_envs(env_ids)
        env._reset_robot_states_callback(env_ids)
        env._reset_objects_callback(env_ids)
        simulator.robot_root_states[env_ids, 7:] = 0.0
        simulator.dof_vel[env_ids] = 0.0
        simulator.object_root_states[env_ids, :, 7:] = 0.0
        simulator.forward_kinematics()
        first = env_ids[~self._warned[env_ids]]
        if first.numel():
            self._warned[first] = True
            logger.warning(f"Physics diverged in envs {first.tolist()}; put at rest at their start pose")

    def on_episode_start(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            self._warned.zero_()
        else:
            self._warned[env_ids] = False

    def __call__(self, env: Any, **_: Any) -> dict[str, torch.Tensor]:
        return {PHYSICS_DIVERGED_REASON: self.diverged}
