"""State adapter for IsaacSim with quaternion format conversion.

This module provides a lightweight adapter that handles object state access
with automatic quaternion format conversion between IsaacSim's native wxyz
format and holosoma's standard xyzw format.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import torch

from holosoma.simulator.shared.root_states import root_pose_changed

from .state_utils import fullstate_wxyz_to_xyzw, fullstate_xyzw_to_wxyz

if TYPE_CHECKING:
    from holosoma.simulator.base_simulator.state import SimState
    from holosoma.simulator.shared.object_registry import ObjectRegistry


class IsaacSimStateAdapter:
    """Lightweight adapter for IsaacSim state access with quaternion conversion.

    This adapter provides a clean interface for object state management while
    handling the quaternion format conversion between IsaacSim (wxyz) and
    holosoma (xyzw) automatically.

    Parameters
    ----------
    device : torch.device
        Device for tensor operations
    object_registry : ObjectRegistry
        Registry for object index resolution
    objects : Mapping[str, Any]
        Isaac Lab handle of every non-robot actor by name (rigid objects and articulated objects)
    robot : Articulation
        Robot articulation handle used by write_object_states
    state : SimState
        The simulator's state registry, serving ``robot_root_states`` in xyzw
    """

    def __init__(
        self,
        device: torch.device,
        object_registry: ObjectRegistry,
        objects: Mapping[str, Any],
        robot: Any,
        state: SimState,
    ) -> None:
        self.device = device
        self._object_registry = object_registry
        self._objects = objects
        self._robot = robot
        self._state = state
        self._objects_dirty = False

    def resolve_indices(self, indices: torch.Tensor) -> list[tuple[str, torch.Tensor]]:
        """Resolve flat indices to (object_name, env_ids) pairs.

        Parameters
        ----------
        indices : torch.Tensor
            Flat tensor indices to resolve

        Returns
        -------
        list[tuple[str, torch.Tensor]]
            List of (object_name, env_ids) pairs
        """
        return self._object_registry.resolve_indices(indices)

    def get_states_by_index(self, indices: torch.Tensor) -> torch.Tensor:
        """Gather unified [N, 13] xyzw world states for flat actor indices.

        Resolves ``indices`` (robot + object actors) to (object, env_ids) groups and reads each
        via :meth:`get_object_states` (which applies wxyz->xyzw), concatenating in resolution
        order. Empty ``indices`` -> empty ``[0, 13]``.
        """
        if not isinstance(indices, torch.Tensor):
            indices = torch.tensor(indices, device=self.device)
        if len(indices) == 0:
            return torch.empty(0, 13, device=self.device, dtype=torch.float32)
        resolved_objects = self.resolve_indices(indices)
        if not resolved_objects:
            return torch.empty(0, 13, device=self.device, dtype=torch.float32)
        results = [self.get_object_states(obj_name, env_ids) for obj_name, env_ids in resolved_objects]
        return torch.cat(results, dim=0) if len(results) > 1 else results[0]

    def write_states_by_index(self, indices: torch.Tensor, states: torch.Tensor) -> None:
        """Scatter unified [N, 13] xyzw world states into per-object sim buffers (sets dirty).

        Resolves ``indices`` to (object, env_ids) groups and writes each via
        :meth:`write_object_states` (xyzw->wxyz, per-object pose/velocity), consuming ``states``
        row-for-row in resolution order. Expects full 13-vec states. Empty ``indices`` -> no-op.
        Does not flush; the caller syncs via ``write_state_updates``.
        """
        if not isinstance(indices, torch.Tensor):
            indices = torch.tensor(indices, device=self.device)
        if len(indices) == 0:
            return
        resolved_objects = self.resolve_indices(indices)
        offset = 0
        for obj_name, env_ids in resolved_objects:
            num_envs_for_obj = len(env_ids)
            self.write_object_states(obj_name, states[offset : offset + num_envs_for_obj], env_ids)
            offset += num_envs_for_obj

    def get_object_states(self, obj_name: str, env_ids: torch.Tensor) -> torch.Tensor:
        """Get object states with automatic wxyz->xyzw conversion.

        Parameters
        ----------
        obj_name : str
            Name of the object to get states for
        env_ids : torch.Tensor
            Environment IDs to query

        Returns
        -------
        torch.Tensor
            Object states in xyzw format, shape [len(env_ids), 13]

        Raises
        ------
        ValueError
            If object type is unknown
        """
        obj_type = self._object_registry.get_object_type(obj_name)

        if obj_type == "robot":
            return self._state.get("robot_root_states")[env_ids]

        elif obj_type in ("individual", "scene") and obj_name in self._objects:
            # A scene object — free (INDIVIDUAL) or kinematic/static (SCENE). Every object,
            # including multi-body scene-file bodies, has its own handle; read directly (wxyz->xyzw).
            rigid_object = self._objects[obj_name]
            raw_states = rigid_object.data.root_state_w[env_ids]
            return fullstate_wxyz_to_xyzw(raw_states)

        else:
            raise ValueError(f"Cannot resolve object '{obj_name}' (type '{obj_type}')")

    def write_object_states(self, obj_name: str, states: torch.Tensor, env_ids: torch.Tensor) -> None:
        """Write object states with automatic xyzw->wxyz conversion.

        Parameters
        ----------
        obj_name : str
            Name of the object to update
        states : torch.Tensor
            New states in xyzw format, shape [len(env_ids), 13]
        env_ids : torch.Tensor
            Environment IDs to update

        Raises
        ------
        ValueError
            If the object cannot be resolved or a static actor receives nonzero velocity.
        """
        obj_type = self._object_registry.get_object_type(obj_name)

        if obj_type == "robot":
            # Robot states are world-frame with env origins included, as robot_root_states serves them.
            self.write_robot_root_states(states, env_ids)

        elif obj_type in ("individual", "scene") and obj_name in self._objects:
            # A scene object — free (INDIVIDUAL) or static (SCENE). Every object,
            # including multi-body scene-file bodies, has its own handle.
            rigid_object = self._objects[obj_name]
            self._write_root_states(obj_name, rigid_object, states, env_ids)

        else:
            raise ValueError(f"Cannot resolve object '{obj_name}' (type '{obj_type}')")

        # Mark states as dirty for batch synchronization
        self.mark_dirty()

    def write_robot_root_states(self, states: torch.Tensor, env_ids: torch.Tensor) -> None:
        """Write ``[len(env_ids), 13]`` xyzw robot root states; the single robot root writer.

        Floating base: pose and velocity go to the sim. Fixed base: nonzero velocity raises ValueError,
        and the pose is written (a kinematic teleport) only when it differs from the robot's current
        root pose; a zero-velocity same-pose write is a no-op. Does not mark the adapter dirty.
        """
        self._write_root_states("robot", self._robot, states, env_ids)

    def _write_root_states(self, actor_name: str, actor: Any, states: torch.Tensor, env_ids: torch.Tensor) -> None:
        """Write xyzw root states without marking the adapter dirty."""
        fixed = self._object_registry.objects[self._object_registry.name_to_index[actor_name]].is_static
        if fixed and torch.any(states[:, 7:13] != 0):
            raise ValueError(f"Cannot set nonzero root velocity for static actor '{actor_name}'.")
        states_wxyz = fullstate_xyzw_to_wxyz(states)
        if fixed:
            current = actor.data.root_state_w[env_ids, :7]
            if root_pose_changed(states_wxyz[:, :7], current):
                actor.write_root_pose_to_sim(states_wxyz[:, :7], env_ids)
            return
        actor.write_root_pose_to_sim(states_wxyz[:, :7], env_ids)
        actor.write_root_velocity_to_sim(states_wxyz[:, 7:], env_ids)

    def is_dirty(self) -> bool:
        """Check if states have been modified and need synchronization.

        Returns
        -------
        bool
            True if states are dirty and need sync
        """
        return self._objects_dirty

    def clear_dirty(self) -> None:
        """Clear the dirty flag after synchronization."""
        self._objects_dirty = False

    def mark_dirty(self) -> None:
        """Explicitly mark states as dirty."""
        self._objects_dirty = True
