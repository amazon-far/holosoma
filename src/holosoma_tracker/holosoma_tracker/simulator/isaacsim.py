"""IsaacSim of Holosoma-Local: center-of-mass body velocities and the robot state rewrite after a push.

Environments start at the terrain term's tile origins (``holosoma_tracker.simulator.terrain_origins``).
``rigid_body_lin_vel_w`` reports each robot body's center-of-mass velocity (Isaac Lab's ``body_lin_vel_w``) instead of
the core's link-origin velocity. The recipe imports the robot with ``keep_inertial_fixed_links`` (fixed joints merge
only into links without inertia, so the G1 keeps the 51 bodies its checkpoints trained on) and builds no height
scanner (``height_scanner=False``: no term reads it).

``rewrite_robot_state`` writes environments' robot root and joint state back to the simulation as it is, one frame
after a push (``TrackerManager``).

The class keeps the name ``IsaacSim``: the simulator type is derived from the class name.
"""

from __future__ import annotations

import torch

from holosoma.simulator.base_simulator.state import DERIVED, STATE, Columns
from holosoma_tracker.simulator.terrain_origins import IsaacSim as TerrainOriginIsaacSim


class IsaacSim(TerrainOriginIsaacSim):
    """IsaacSim at the terrain origins with COM body velocities and the push rewrite (module docstring)."""

    def _register_state(self) -> None:
        super()._register_state()
        data = self._robot.data
        com_velocity = Columns(lambda: data.body_lin_vel_w, self.body_ids)
        self.state.register("rigid_body_lin_vel_w", com_velocity, stale_with=(DERIVED,), stales=())

    def rewrite_robot_state(self, env_ids: torch.Tensor) -> None:
        """Write ``env_ids``' current robot root pose, root velocity and joint state back to the simulation.

        Unchanged rows are not flushed by the state registry, so the writes are made here: root pose, root velocity,
        then joint position and velocity. The articulation's accelerations restart from zero and every state tensor is
        read again after.
        """
        root_states = self.robot_root_states[env_ids]
        dof_pos = self.dof_pos[env_ids]
        dof_vel = self.dof_vel[env_ids]
        with self.state.mutation(STATE):
            self._state_adapter.write_object_states("robot", root_states, env_ids)
            self._robot.write_joint_state_to_sim(dof_pos, dof_vel, self.dof_ids, env_ids)


__all__ = ["IsaacSim"]
