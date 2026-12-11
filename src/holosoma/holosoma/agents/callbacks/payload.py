"""Eval callback that applies constant downward forces on wrists to simulate a held payload.

Applies F = mass * g / num_bodies on each resolved wrist/elbow link
as a sustained downward (-Z) force throughout the evaluation episode. Uses the same
IsaacLab set_external_force_and_torque API as the push callback, with substep-level
force application via monkey-patching.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from loguru import logger

from holosoma.agents.callbacks.base_callback import IsaacForceCallback
from holosoma.config_types.eval_callback import PayloadConfig
from holosoma.utils.safe_torch_import import torch

GRAVITY = 9.81


class EvalPayloadCallback(IsaacForceCallback):
    """Applies constant downward forces on wrist links to simulate holding a payload.

    The total payload weight (mass * g) is split evenly across all resolved
    wrist bodies. Forces are applied at every physics substep via monkey-patch.

    Recorded arrays (per env step):
        payload_force_per_body [T]     force magnitude per body in N
        payload_body_pos_w     [T, N, 3] world positions of payload bodies
    """

    def __init__(
        self,
        config: PayloadConfig,
        training_loop: Any = None,
    ) -> None:
        super().__init__(config, training_loop)
        self._force_per_body: float = 0.0

    def on_pre_evaluate_policy(self) -> None:
        env = self._attach_to_isaacsim()

        total_force = self.config.mass_kg * GRAVITY
        self._force_per_body = total_force / len(self._resolved_bodies)

        resolved_names = [name for name, _, _ in self._resolved_bodies]
        logger.info(
            f"EvalPayloadCallback: {len(self._resolved_bodies)} payload bodies: {resolved_names}, "
            f"mass={self.config.mass_kg}kg, total_force={total_force:.1f}N, "
            f"force_per_body={self._force_per_body:.1f}N"
        )

        # Store config in recording metadata
        if self._record_metadata is not None:
            self._record_metadata["payload_config"] = {
                "body_names": resolved_names,
                "mass_kg": self.config.mass_kg,
                "total_force_n": total_force,
                "force_per_body_n": self._force_per_body,
            }

        # Initialize recording buffers
        if self._record_buffers is not None:
            self._record_buffers["payload_force_per_body"] = []
            self._record_buffers["payload_body_pos_w"] = []

        self._install_substep_force(env, self._apply_payload_forces)

    def on_post_eval_env_step(self, actor_state: dict[str, Any]) -> dict[str, Any]:
        buffers = self._record_buffers
        if buffers is not None:
            eid = self.env_id
            body_positions = []
            for _name, _body_names_idx, isaac_body_id in self._resolved_bodies:
                pos = self._sim._robot.data.body_pos_w[eid, isaac_body_id].detach().cpu().numpy().copy()
                body_positions.append(pos)

            buffers["payload_force_per_body"].append(np.array(self._force_per_body, dtype=np.float32))
            buffers["payload_body_pos_w"].append(np.stack(body_positions, axis=0).astype(np.float32))

        self._step_count += 1
        return actor_state

    def on_post_evaluate_policy(self) -> None:
        self._restore_substep_force()
        logger.info(
            f"EvalPayloadCallback: completed {self._step_count} steps, "
            f"payload={self.config.mass_kg}kg on {len(self._resolved_bodies)} bodies"
        )

    def _apply_payload_forces(self) -> None:
        """Apply downward force on all resolved wrist bodies (called each substep)."""
        # Force in world frame: straight down (-Z)
        force_world = torch.tensor(
            [0.0, 0.0, -self._force_per_body],
            dtype=torch.float32,
            device=self._sim.sim_device,
        )
        for _name, _body_names_idx, isaac_body_id in self._resolved_bodies:
            self._apply_world_force(isaac_body_id, force_world)
