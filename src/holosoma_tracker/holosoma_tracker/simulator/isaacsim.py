"""IsaacSim of Holosoma-Local: the recipe's articulation, no height scanner and center-of-mass body velocities.

Environments start at the terrain term's tile origins (``holosoma_tracker.simulator.terrain_origins``).

No height scanner is built (no term reads it, and it ray-casts against the terrain on every scene update), and
``rigid_body_lin_vel_w`` reports each robot body's center-of-mass velocity (Isaac Lab's ``body_lin_vel_w``) instead of
the core's link-origin velocity.

The robot's URDF is imported with the articulation the released checkpoints trained on: fixed joints are merged only
into links without inertia, so the hand, head, logo, pelvis-contour and foot-frame links stay bodies of their own
(51 bodies for the G1). That is Isaac Sim 5.1's importer behaviour; Isaac Lab 2.3.2 pins an older importer and merges
every fixed joint (30 bodies), the same rigid system but a different articulation, and so different floating-point
dynamics.

``rewrite_robot_state`` writes environments' robot root and joint state back to the simulation as it is, one frame
after a push (``TrackerManager``'s tracker frame order).

The class keeps the name ``IsaacSim``: the simulator type is derived from the class name.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch

from holosoma.simulator.base_simulator.state import DERIVED, STATE, Columns
from holosoma_tracker.simulator.terrain_origins import IsaacSim as TerrainOriginIsaacSim


@contextmanager
def keep_inertial_fixed_links() -> Iterator[None]:
    """Within the block, Isaac Lab's URDF converter merges fixed joints only into links without inertia."""
    from isaaclab.sim.converters.urdf_converter import UrdfConverter

    original = UrdfConverter._get_urdf_import_config

    def _get_urdf_import_config(converter: Any) -> Any:
        import_config = original(converter)
        # Isaac Lab 2.3.2 sets this to merge_fixed_joints; Isaac Lab 2.3.0 left the importer's default (False).
        if hasattr(import_config, "set_merge_fixed_ignore_inertia"):
            import_config.set_merge_fixed_ignore_inertia(False)
        return import_config

    UrdfConverter._get_urdf_import_config = _get_urdf_import_config
    try:
        yield
    finally:
        UrdfConverter._get_urdf_import_config = original


@contextmanager
def without_height_scanner() -> Iterator[None]:
    """Within the block, the core IsaacSim builds its terrain fixtures without the height scanner."""
    from holosoma.simulator.isaacsim import isaacsim as core_isaacsim

    original = core_isaacsim.build_terrain_fixtures

    def build_terrain_fixtures(*args: Any, **kwargs: Any) -> Any:
        return original(*args, **kwargs)._replace(height_scanner_cfg=None)

    core_isaacsim.build_terrain_fixtures = build_terrain_fixtures
    try:
        yield
    finally:
        core_isaacsim.build_terrain_fixtures = original


class IsaacSim(TerrainOriginIsaacSim):
    """IsaacSim at the terrain origins with the recipe's articulation, no height scanner and COM velocities."""

    def _setup_scene(self) -> None:
        with keep_inertial_fixed_links(), without_height_scanner():
            super()._setup_scene()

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


__all__ = ["IsaacSim", "keep_inertial_fixed_links", "without_height_scanner"]
