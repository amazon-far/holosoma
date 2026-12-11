from __future__ import annotations

from typing import Any
from unittest.mock import Mock

import pytest
import torch

from holosoma.simulator.isaacsim.state_adapter import IsaacSimStateAdapter
from holosoma.simulator.isaacsim.state_utils import fullstate_wxyz_to_xyzw
from holosoma.simulator.shared.object_registry import ObjectRegistry, ObjectType

# Pure torch/mock accessor tests (no isaaclab); runs in the no_sim CPU job, not the isaacsim job.
pytestmark = pytest.mark.no_sim


class TestStateAccessors:
    """Test state access patterns for IsaacSim objects.

    Covers the IsaacSimStateAdapter index path (``get_states_by_index`` /
    ``write_states_by_index``) and ObjectRegistry. End-to-end behavior of the
    unified view on a live sim is covered by ``all_root_states_unified_assert.py``.
    """

    # fmt: off

    # Test data constants
    env_ids = torch.tensor([0])

    # Robot test data - wxyz format (IsaacSim internal)
    robot_wxyz = torch.tensor([[
        1.0, 0.0, 1.0,
        1.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0,
        0.0, 0.0, 0.0
    ]], dtype=torch.float32)

    robot_new_wxyz = torch.tensor([[
        2.0, 1.0, 1.5,
        0.707, 0.707, 0.0, 0.0,
        0.5, 0.2, 0.1,
        0.1, 0.05, 0.02
    ]], dtype=torch.float32)

    # Box test data - wxyz format (IsaacSim internal)
    box_wxyz = torch.tensor([[
        2.0, 1.0, 0.5,
        1.0, 0.2, 0.4, 0.6,
        0.1, 0.2, 0.0,
        0.01, 0.02, 0.03
    ]], dtype=torch.float32)

    box_new_wxyz = torch.tensor([[
        3.0, 2.0, 1.0,
        0.707, 0.1, 0.2, 0.3,
        0.5, 0.3, 0.1,
        0.05, 0.03, 0.08
    ]], dtype=torch.float32)

    # Multi-environment test data (2 envs)
    multi_robot_wxyz = torch.tensor([
        [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.5, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0],
    ], dtype=torch.float32)
    multi_box_wxyz = torch.tensor([
        [2.0, 1.0, 0.5, 0.707, 0.707, 0.0, 0.0, 0.1, 0.1, 0.0, 0.01, 0.01, 0.01],
        [2.5, 1.0, 0.5, 0.707, 0.707, 0.0, 0.0, 0.2, 0.1, 0.0, 0.02, 0.01, 0.01],
    ], dtype=torch.float32)

    # Scene object test data - wxyz format (IsaacSim internal)
    scene_wxyz = torch.tensor([[
        0.0, 0.0, 0.5,
        1.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0,
        0.0, 0.0, 0.0
    ]], dtype=torch.float32)

    # Convert manually, used to assert tests after read/writes
    robot_xyzw          = fullstate_wxyz_to_xyzw(robot_wxyz)
    robot_new_xyzw      = fullstate_wxyz_to_xyzw(robot_new_wxyz)
    box_xyzw            = fullstate_wxyz_to_xyzw(box_wxyz)
    box_new_xyzw        = fullstate_wxyz_to_xyzw(box_new_wxyz)
    multi_robot_xyzw    = fullstate_wxyz_to_xyzw(multi_robot_wxyz)
    multi_box_xyzw      = fullstate_wxyz_to_xyzw(multi_box_wxyz)
    scene_xyzw          = fullstate_wxyz_to_xyzw(scene_wxyz)

    # fmt: on

    def _create_mock_object(self, wxyz_state: torch.Tensor) -> Mock:
        """Test helper to create a mock object (robot or rigid_object) with functional write methods."""

        # Create a mutable tensor that can be updated by write operations
        # Ensure it's 2D: [num_envs, 13]
        if wxyz_state.dim() == 1:
            wxyz_state = wxyz_state.unsqueeze(0)

        # Create the mock object structure
        mock_object = Mock()
        mock_data = Mock()

        # Store the state tensor (mutable, in wxyz format like IsaacSim)
        state_tensor = wxyz_state.clone()
        mock_data.root_state_w = state_tensor  # For rigid objects

        # Functional write methods that update the internal tensor
        def write_root_pose_to_sim(pose_tensor: torch.Tensor, env_ids: torch.Tensor) -> None:
            state_tensor[env_ids, 0:7] = pose_tensor

        def write_root_velocity_to_sim(velocity_tensor: torch.Tensor, env_ids: torch.Tensor) -> None:
            state_tensor[env_ids, 7:13] = velocity_tensor

        # Attach the working write methods
        mock_object.write_root_pose_to_sim = write_root_pose_to_sim
        mock_object.write_root_velocity_to_sim = write_root_velocity_to_sim
        mock_object.data = mock_data  # For rigid objects
        mock_object._internal_state = state_tensor  # For direct access

        return mock_object

    def _create_mock_robot_states(self, xyzw_state: torch.Tensor) -> Mock:
        """Read-only robot states mock returning ``xyzw_state``; see ``_bind_robot_states_to_write_tensor``."""
        mock_robot_states = Mock()
        mock_robot_states.__getitem__ = Mock(return_value=xyzw_state)
        return mock_robot_states

    def _bind_robot_states_to_write_tensor(self, adapter: IsaacSimStateAdapter) -> None:
        """Back the robot-states *read* path with the wxyz tensor the robot *write* path mutates.

        The adapter reads the robot from ``robot_root_states`` (xyzw) but writes the robot handle
        (wxyz). Reading the written tensor back through wxyz->xyzw makes a ``write -> read``
        round-trip fail if the write is dropped or the conversion is wrong.
        """
        write_tensor_wxyz = adapter._robot._internal_state  # mutated by write_root_*_to_sim

        def read_xyzw(env_ids: torch.Tensor) -> torch.Tensor:
            return fullstate_wxyz_to_xyzw(write_tensor_wxyz[env_ids])

        adapter._state.get("robot_root_states").__getitem__ = Mock(side_effect=read_xyzw)

    def _create_state_adapter(
        self,
        object_configs: list[tuple[str, dict[str, Any]]],
        default_robot_wxyz_state: torch.Tensor | None = None,
        num_envs: int = 1,
    ) -> IsaacSimStateAdapter:
        """Test helper to create a IsaacSimStateAdapter with mocks

           Simplifies each test case, avoids repetition.

        Example:
            object_configs = [
                ("robot", {"robot": mock_robot_states}),
                ("individual", {"box1": wxyz_tensor, "box2": wxyz_tensor})
            ]
        """

        def create_object_registry() -> ObjectRegistry:
            # Create real ObjectRegistry with minimal setup
            object_registry = ObjectRegistry(device="cpu")

            # Count objects for range setup
            robot_count = 1 if any(obj_type == "robot" for obj_type, _ in object_configs) else 0
            individual_count = sum(
                len(objects_dict) for obj_type, objects_dict in object_configs if obj_type == "individual"
            )
            scene_count = sum(len(objects_dict) for obj_type, objects_dict in object_configs if obj_type == "scene")
            object_registry.setup_ranges(
                num_envs=num_envs, robot_count=robot_count, scene_count=scene_count, individual_count=individual_count
            )

            # Register objects with dummy poses (we don't actually use the poses in our tests)
            dummy_pose = torch.zeros(num_envs, 7, dtype=torch.float32)
            dummy_pose[:, 6] = 1.0  # Set identity quaternions
            position_counters = {"robot": 0, "scene": 0, "individual": 0}

            for object_type, objects_dict in object_configs:
                for obj_name in objects_dict:
                    obj_type_enum = (
                        ObjectType.ROBOT
                        if object_type == "robot"
                        else (ObjectType.SCENE if object_type == "scene" else ObjectType.INDIVIDUAL)
                    )
                    object_registry.register_object(
                        name=obj_name,
                        object_type=obj_type_enum,
                        position_in_type=position_counters[object_type],
                        initial_poses=dummy_pose,
                    )
                    position_counters[object_type] += 1

            object_registry.finalize_registration()
            return object_registry

        # Setup references for StateAdapter, collect all object for the real registry, robot state mocks
        object_type_mapping = {}
        all_rigid_objects = {}
        robot_states_mock = Mock()
        robot_wxyz_state = (
            default_robot_wxyz_state
            if default_robot_wxyz_state is not None
            else torch.tensor([[0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
        )
        robot_mock = self._create_mock_object(robot_wxyz_state)

        # Process each object type configuration
        for object_type, objects_dict in object_configs:
            for obj_name, obj_data in objects_dict.items():
                object_type_mapping[obj_name] = object_type
                if object_type == "individual":
                    all_rigid_objects[obj_name] = self._create_mock_object(obj_data)
                elif object_type == "robot":
                    robot_states_mock = obj_data
                elif object_type == "scene":
                    all_rigid_objects[obj_name] = self._create_mock_object(obj_data)
                else:
                    raise NotImplementedError("Unknown type")

        # Setup scene with all rigid objects
        mock_scene = Mock()
        mock_scene.rigid_objects = all_rigid_objects

        return IsaacSimStateAdapter(
            device=torch.device("cpu"),
            object_registry=create_object_registry(),
            scene=mock_scene,
            robot=robot_mock,
            state=Mock(get=Mock(return_value=robot_states_mock)),
        )

    def test_robot_state_roundtrip_via_index_path(self) -> None:
        """Robot state read/write through the adapter index path (get/write_states_by_index)."""

        # Create StateAdapter with internal IsaacSim robot states
        mock_robot_states = self._create_mock_robot_states(self.robot_xyzw)
        object_configs = [("robot", {"robot": mock_robot_states})]
        adapter = self._create_state_adapter(object_configs, self.robot_wxyz)
        self._bind_robot_states_to_write_tensor(adapter)

        # robot is the only actor -> index 0 in env 0
        indices = torch.tensor([0])

        # Test read
        actual_result = adapter.get_states_by_index(indices)
        torch.testing.assert_close(actual_result, self.robot_xyzw)

        # Test write via the index path, then read back.
        adapter.write_states_by_index(indices, self.robot_new_xyzw)
        actual_result_after_write = adapter.get_states_by_index(indices)
        torch.testing.assert_close(actual_result_after_write, self.robot_new_xyzw)

    def test_object_states_roundtrip_via_index_path(self) -> None:
        """Individual object read/write through the adapter index path."""
        # Create adapter with individual object
        object_configs = [("individual", {"box": self.box_wxyz})]
        adapter = self._create_state_adapter(object_configs)
        indices = torch.tensor([0])  # box is the only actor

        # Test read (should convert wxyz → xyzw)
        actual_state = adapter.get_states_by_index(indices)
        torch.testing.assert_close(actual_state, self.box_xyzw)

        # Test write (should convert xyzw → wxyz internally)
        adapter.write_states_by_index(indices, self.box_new_xyzw)

        # Test roundtrip - read back to verify write worked
        actual_after_write = adapter.get_states_by_index(indices)
        torch.testing.assert_close(actual_after_write, self.box_new_xyzw)

    def test_multiple_envs_and_objects_roundtrip_via_index_path(self) -> None:
        """Multi-object, multi-env read/write through the adapter index path."""
        # Create real adapter with multiple object types and 2 environments
        mock_robot_states = self._create_mock_robot_states(self.multi_robot_xyzw)
        object_configs = [("robot", {"robot": mock_robot_states}), ("individual", {"box": self.multi_box_wxyz})]
        adapter = self._create_state_adapter(object_configs, self.multi_robot_wxyz, num_envs=2)
        self._bind_robot_states_to_write_tensor(adapter)

        # Test read - should concatenate robot + box states (2 objects x 2 envs = 4 states)
        nobjects = torch.arange(4)
        actual_states = adapter.get_states_by_index(nobjects)  # 2 objects x 2 envs = 4 states

        # Expected states in xyzw format (what the index path should return)
        expected_states = torch.cat([self.multi_robot_xyzw, self.multi_box_xyzw], dim=0)
        torch.testing.assert_close(actual_states, expected_states)

        # Test write
        new_states = torch.zeros(4, 13, dtype=torch.float32)
        new_states[:, 6] = 1.0  # Set identity quaternions
        adapter.write_states_by_index(nobjects, new_states)

        # Read back: both the robot and box rows must reflect the write.
        actual_states_after_write = adapter.get_states_by_index(nobjects)
        torch.testing.assert_close(actual_states_after_write, new_states)

    def test_reset_environments_via_index_path(self) -> None:
        """Multi-env, multi-object partial/batch reset through the adapter index path.

        Covers strided per-env subset writes, read-modify-write of pose-only columns, and the
        dirty-flag bookkeeping.
        """

        # Setup comprehensive multi-object scenario with scene objects (2 envs)
        num_boxes = 3
        box_configs = {f"box_{i}": self.multi_box_wxyz for i in range(num_boxes)}
        box_names = list(box_configs.keys())
        mock_robot_states = self._create_mock_robot_states(self.multi_robot_xyzw)
        multi_scene_wxyz = self.scene_wxyz.repeat(2, 1)  # Duplicate for 2 envs

        object_configs = [
            ("robot", {"robot": mock_robot_states}),
            ("scene", {"table": multi_scene_wxyz}),
            ("individual", box_configs),
        ]
        adapter = self._create_state_adapter(object_configs, self.multi_robot_wxyz, num_envs=2)
        registry = adapter._object_registry

        expected_total_objects = 10  # 1 robot + 1 table + 3 boxes, each in 2 envs
        assert len(registry.objects) * registry.num_envs == expected_total_objects, (
            f"Expected {expected_total_objects} total objects, got {len(registry.objects) * registry.num_envs}"
        )

        # Get initial poses from registry (covers get_initial_poses_batch)
        all_objects = ["table", "robot"] + box_names
        env_ids = torch.tensor([0, 1])
        initial_poses = registry.get_initial_poses_batch(all_objects, env_ids)

        # Verify initial poses shape: (5 objects * 2 envs, 7)
        assert initial_poses.shape == (len(all_objects) * 2, 7), (
            f"Expected ({len(all_objects) * 2}, 7) initial poses, got {initial_poses.shape}"
        )

        # Check get_object_indices
        box_indices = registry.get_object_indices(box_names, env_ids=None)
        assert box_indices.shape == (num_boxes * 2,), f"Expected ({num_boxes * 2},) indices, got {box_indices.shape}"

        # Capture original states for env_ids=0 before reset operations
        env_0_ids = torch.tensor([0])
        env_0_indices = registry.get_object_indices(["robot", "table"] + box_names, env_0_ids)
        original_env_0_states = adapter.get_states_by_index(env_0_indices).clone()

        # Reset specific environments (covers partial updates)
        reset_env_ids = torch.tensor([1])

        # Reset robot
        robot_reset_indices = registry.get_object_indices("robot", reset_env_ids)
        reset_state = torch.zeros(1, 13, dtype=torch.float32)
        reset_state[:, 6] = 1.0  # Identity quaternion
        adapter.write_states_by_index(robot_reset_indices, reset_state)

        # Reset scene and individual objects (read-modify-write pose-only columns)
        object_reset_indices = registry.get_object_indices(["table"] + box_names, reset_env_ids)
        current_object_states = adapter.get_states_by_index(object_reset_indices)
        current_object_states[:, 0:7] = initial_poses[object_reset_indices, 0:7]  # Update poses only
        adapter.write_states_by_index(object_reset_indices, current_object_states)

        # Verify robot reset worked
        reset_robot_state = adapter.get_states_by_index(robot_reset_indices)
        assert torch.allclose(reset_robot_state[:, 3:7], torch.tensor([[0.0, 0.0, 0.0, 1.0]])), (
            "Robot quaternion not reset to identity"
        )

        # Verify objects were reset to initial poses
        reset_object_states = adapter.get_states_by_index(object_reset_indices)
        assert torch.allclose(reset_object_states[:, 0:7], initial_poses[object_reset_indices, 0:7]), (
            "Objects not reset to initial poses"
        )

        # Verify env_ids=0 states remain unchanged during env_ids=1 reset
        current_env_0_states = adapter.get_states_by_index(env_0_indices)
        assert torch.allclose(current_env_0_states, original_env_0_states), (
            "Env 0 states should remain unchanged during env 1 reset"
        )

        # Verify that env_ids=0 states are different from env_ids=1 reset states
        # (confirms reset actually changed something)
        # Compare only the corresponding objects (table + boxes, excluding robot)
        env_0_object_indices = registry.get_object_indices(["table"] + box_names, env_0_ids)
        current_env_0_object_states = adapter.get_states_by_index(env_0_object_indices)
        assert not torch.allclose(current_env_0_object_states, reset_object_states), (
            "Env 0 states should be different from reset env 1 states"
        )

        # Verify dirty flag after reset operations
        assert adapter.is_dirty(), "Adapter should be dirty after reset writes"
        adapter.clear_dirty()
        assert not adapter.is_dirty(), "Adapter should be clean after clear_dirty"

    def test_error_recovery_and_edge_cases(self) -> None:
        """Test error handling in realistic scenarios."""

        adapter = self._create_state_adapter([("individual", {"box": self.box_wxyz})])

        # 1. Test graceful handling of partial failures
        # Mix valid and invalid indices -> registry resolve_indices raises out-of-range.
        mixed_indices = torch.tensor([0, 999])  # 0 valid, 999 invalid
        with pytest.raises((ValueError, KeyError), match=r"out of range|No objects found"):
            adapter.get_states_by_index(mixed_indices)

        # 2. Empty indices return an empty [0, 13] tensor.
        empty_indices = torch.tensor([], dtype=torch.long)
        empty_states = adapter.get_states_by_index(empty_indices)
        assert empty_states.shape == (0, 13), f"Expected (0, 13) empty states, got {empty_states.shape}"

        # 3. Test registry operations on empty registry
        empty_registry = ObjectRegistry(device="cpu")
        empty_registry.setup_ranges(num_envs=1, robot_count=0, scene_count=0, individual_count=0)
        empty_registry.finalize_registration()

        # Should return empty results, not crash
        empty_objects = empty_registry.list_all_objects()
        assert len(empty_objects) == 0, f"Expected empty object list, got {empty_objects}"

        empty_poses = empty_registry.get_initial_poses_batch([], torch.tensor([0]))
        assert empty_poses.shape == (0, 7), f"Expected (0, 7) empty poses, got {empty_poses.shape}"

        # 4. Test adapter with unknown object type error handling
        with pytest.raises(KeyError, match="not found"):
            adapter.get_object_states("nonexistent_object", torch.tensor([0]))

    def test_register_object_after_finalization_raises_error(self) -> None:
        """Test that registering objects after finalization raises RuntimeError."""
        registry = ObjectRegistry(device="cpu")
        registry.setup_ranges(num_envs=1, robot_count=1, scene_count=0, individual_count=0)

        # Register and finalize
        dummy_pose = torch.zeros(1, 7, dtype=torch.float32)
        dummy_pose[:, 6] = 1.0
        registry.register_object("robot", ObjectType.ROBOT, 0, dummy_pose)
        registry.finalize_registration()

        # Attempt to register after finalization should fail
        with pytest.raises(RuntimeError, match="ObjectRegistry already finalized, cannot register object 'box'"):
            registry.register_object("box", ObjectType.INDIVIDUAL, 0, dummy_pose)
