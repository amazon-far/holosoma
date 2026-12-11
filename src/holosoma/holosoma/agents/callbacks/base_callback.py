from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy.typing as npt
from torch.nn import Module

from holosoma.utils.safe_torch_import import torch

if TYPE_CHECKING:
    from holosoma.agents.callbacks.recording import EvalRecordingCallback


class RLEvalCallback(Module):
    def __init__(self, config: Any, training_loop: Any) -> None:
        super().__init__()
        self.config = config
        self.training_loop = training_loop
        self.device = self.training_loop.device

    def _get_env(self) -> Any:
        """Get the unwrapped BaseTask environment."""
        return self.training_loop._unwrap_env()

    def on_pre_evaluate_policy(self) -> None:
        pass

    def on_pre_eval_env_step(self, actor_state: dict[str, Any]) -> dict[str, Any]:
        return actor_state

    def on_post_eval_env_step(self, actor_state: dict[str, Any]) -> dict[str, Any]:
        return actor_state

    def on_post_evaluate_policy(self) -> None:
        pass


class IsaacForceCallback(RLEvalCallback):
    """Base for eval callbacks that apply external forces to IsaacSim robot bodies at every physics substep.

    ``config`` must carry ``env_id`` and a comma-separated ``body_names``. When an
    :class:`EvalRecordingCallback` is configured, its buffers and metadata are shared so the
    subclass can record into the same NPZ.
    """

    def __init__(self, config: Any, training_loop: Any = None) -> None:
        super().__init__(config, training_loop)
        self.env_id = config.env_id
        self.candidate_body_names = [s.strip() for s in config.body_names.split(",")]
        self._record_buffers: dict[str, list[npt.NDArray[Any]]] | None = None
        self._record_metadata: dict[str, Any] | None = None

        # Resolved at on_pre_evaluate_policy
        self._resolved_bodies: list[tuple[str, int, int]] = []
        self._sim: Any = None
        self._original_apply_force: Any = None
        self._step_count: int = 0

    def _find_recording_callback(self) -> EvalRecordingCallback | None:
        from holosoma.agents.callbacks.recording import EvalRecordingCallback

        for cb in self.training_loop.eval_callbacks:
            if isinstance(cb, EvalRecordingCallback):
                return cb
        return None

    def _attach_to_isaacsim(self) -> Any:
        """Share the recording callback's buffers, check for IsaacSim and resolve the bodies; return the env."""
        recording_cb = self._find_recording_callback()
        if recording_cb is not None:
            self._record_buffers = recording_cb._buffers
            self._record_metadata = recording_cb._metadata

        name = type(self).__name__
        env = self._get_env()
        self._sim = env.simulator
        if self._sim.simulator_config.name != "isaacsim":
            raise RuntimeError(f"{name} requires IsaacSim, got '{self._sim.simulator_config.name}'")

        # (name, index into body_names, IsaacLab body id)
        self._resolved_bodies = []
        available = list(getattr(self._sim, "body_names", []))
        for body_name in self.candidate_body_names:
            body_names_idx = self._sim.find_rigid_body_indice(body_name)
            if isinstance(body_names_idx, int) and body_names_idx >= 0:
                self._resolved_bodies.append((body_name, body_names_idx, self._sim.body_ids[body_names_idx]))
            else:
                raise ValueError(f"{name}: body '{body_name}' not found. Available: {available}")
        return env

    def _install_substep_force(self, env: Any, apply_force: Any) -> None:
        """Wrap ``env._apply_force_in_physics_step`` so ``apply_force()`` runs after it at every substep."""
        self._original_apply_force = env._apply_force_in_physics_step

        def _patched_apply_force() -> None:
            self._original_apply_force()
            apply_force()

        env._apply_force_in_physics_step = _patched_apply_force

    def _restore_substep_force(self) -> None:
        self._get_env()._apply_force_in_physics_step = self._original_apply_force

    def _set_body_force(self, isaac_body_id: int, force_b: torch.Tensor) -> None:
        """Set the external force on one body of ``env_id``, in the body frame, with zero torque."""
        device = self._sim.sim_device
        forces = force_b.reshape(1, 1, 3)
        self._sim._robot.set_external_force_and_torque(
            forces=forces,
            torques=torch.zeros_like(forces),
            env_ids=torch.tensor([self.env_id], device=device),
            body_ids=torch.tensor([isaac_body_id], device=device),
        )

    def _apply_world_force(self, isaac_body_id: int, force_w: torch.Tensor) -> None:
        """Apply a world-frame force to one body of ``env_id``."""
        from isaaclab.utils.math import quat_apply_inverse

        # IsaacLab 2.1 hardcodes is_global=False, so the force is given in the body frame.
        body_quat_w = self._sim._robot.data.body_quat_w[self.env_id, isaac_body_id]
        self._set_body_force(isaac_body_id, quat_apply_inverse(body_quat_w, force_w))
