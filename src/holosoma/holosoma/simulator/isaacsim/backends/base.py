"""Small native API boundary shared by the Isaac Sim 5 and 6 backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from argparse import Namespace
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, nullcontext
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from torch import Tensor

    from holosoma.config_types.simulator import SimEngineConfig


class IsaacLabBackendAdapter(ABC):
    """SDK operations and runtime requirements, without simulation state."""

    isaaclab_major: int
    env_regex_ns: str

    def __init__(self, *, rendering: bool = True, camera_rendering: bool | None = None, video_enabled: bool = False):
        self._rendering = rendering
        self.needs_camera_rendering = rendering if camera_rendering is None else camera_rendering
        self.video_enabled = video_enabled

    @property
    def needs_rendering(self) -> bool:
        """Whether cameras, movies, a viewer or explicit Kit arguments need visual runtimes."""
        return self._rendering

    supports_mount_pose_edit = True
    raycast_mesh_is_shared = True
    movie_camera_is_scene_sensor = False
    requires_viewer_scene_update = True
    requires_robot_physics = False

    @property
    def height_scanner_alignment(self) -> dict[str, str | bool]:
        return {"attach_yaw_only": True}

    def register_terrain_mesh_cache(self, terrain_manager: Any, scene: Any) -> None:
        from ..scene_fixtures import register_terrain_mesh_cache

        register_terrain_mesh_cache(terrain_manager, scene)

    def camera_updates_pose(self, mount: Any) -> bool:
        """Whether a mounted native camera must publish its latest pose."""
        return False

    def raycast_terrain_paths(self, discover: Callable[[str, str], list[str]]) -> list[str]:
        from ..raycast_targets import TERRAIN_PRIM_PATH

        return [TERRAIN_PRIM_PATH]

    def movie_camera_path(self, name: str) -> str:
        return f"/World/{name}"

    def movie_camera_index(self, record_env_id: int) -> int:
        return 0

    def create_movie_pose_view(self, frontend: Any, name: str, record_env_id: int) -> Any:
        """Create a separate USD pose publisher when native cameras need one."""
        return None

    def author_robot_physics(self, prim_path: str, asset_config: Any, *, stage: Any, material_defaults: Any) -> None:
        """Author engine-specific robot schemas before scene replication."""

    def configure_launcher_args(self, args: Any) -> None:
        if self.needs_camera_rendering:
            args.enable_cameras = True

    @abstractmethod
    def enable_offscreen_rendering(self) -> None:
        """Enable native camera output before constructing the simulation context."""

    @abstractmethod
    def close_app(self, app: Any, exit_code: int) -> None:
        """Close the runtime with the requested process exit status."""

    @property
    def is_isaaclab3(self) -> bool:
        """Whether this adapter implements the Isaac Lab 3 API."""
        return self.isaaclab_major == 3

    @property
    def uses_kit(self) -> bool:
        """Whether scene and viewer operations run inside Isaac Sim Kit."""
        return True

    @property
    def uses_kit_physx(self) -> bool:
        """Whether live USD PhysX edits reach the selected running engine."""
        return self.uses_kit

    @property
    def uses_newton(self) -> bool:
        """Whether the selected physics engine uses Newton's native model."""
        return False

    def configure_physics_scene(self, sim: Any, config: Any) -> None:
        """Apply engine scene settings before assets are authored."""

    @abstractmethod
    def mutable_ray_caster_class(self) -> type[Any]:
        """Return this API family's ray caster with fixed-shape scan updates."""

    def world_lidar_mount(self, name: str, position: Any, orientation: Any) -> tuple[str, Any]:
        """Author a fixed sensor frame under each environment."""
        import isaaclab.sim as sim_utils
        from isaaclab.sensors import MultiMeshRayCasterCfg

        path = f"{self.env_regex_ns}/holosoma_lidar_{name}"
        sim_utils.create_prim(
            path.replace(self.env_regex_ns, "/World/envs/env_0", 1),
            prim_type="Xform",
        )
        return path, MultiMeshRayCasterCfg.OffsetCfg(pos=tuple(position), rot=self.config_quat_to_native(orientation))

    @property
    def material_channels(self) -> tuple[str, ...]:
        return ("static_friction", "dynamic_friction", "restitution")

    def camera_depth(self, value: Any) -> Tensor:
        return self.tensor(value)

    @abstractmethod
    def tensor(self, value: Any) -> Tensor:
        """Return a zero-copy Torch view of a native data field."""

    @abstractmethod
    def config_quat_to_native(self, quat: Sequence[float]) -> tuple[float, float, float, float]:
        """Translate WXYZ scene or sensor configuration to the native convention."""

    @abstractmethod
    def config_quat_from_native(self, quat: Sequence[float]) -> tuple[float, float, float, float]:
        """Translate a native scene quaternion to the scalar-first USD convention."""

    @abstractmethod
    def quat_from_native(self, quat: Tensor) -> Tensor:
        """Translate native runtime quaternions to XYZW."""

    @property
    @abstractmethod
    def stage_utils(self) -> Any:
        """Native stage utility module."""

    @abstractmethod
    def add_launcher_args(self, parser: Any) -> None:
        """Add the runtime's supported launcher arguments."""

    @abstractmethod
    def launch_app(self, args: dict[str, Any] | Namespace, *, sim_config: Any = None) -> Any:
        """Launch and retain the native application's lifetime."""

    @abstractmethod
    def root_view(self, asset: Any) -> Any:
        """Return the native physics view for an articulation or rigid body."""

    @abstractmethod
    def physics_property(self, asset: Any, name: str) -> Tensor:
        """Read physics properties in public body order."""

    @abstractmethod
    def write_physics_property(self, asset: Any, name: str, value: Tensor, env_ids: Any) -> None:
        """Write selected environments and invalidate native property caches."""

    @abstractmethod
    def root_state(self, asset: Any) -> Tensor:
        """Read XYZW root link pose and root COM velocity."""

    @abstractmethod
    def default_root_pose(self, asset: Any) -> Tensor:
        """Read the default XYZW root link pose."""

    @abstractmethod
    def body_quat(self, asset: Any) -> Tensor:
        """Read XYZW body link orientations."""

    @abstractmethod
    def write_root_pose(self, asset: Any, pose: Tensor, env_ids: Any) -> None:
        """Write selected XYZW root link poses."""

    @abstractmethod
    def write_root_velocity(self, asset: Any, velocity: Tensor, env_ids: Any) -> None:
        """Write selected root COM velocities."""

    @abstractmethod
    def write_joint_position(self, asset: Any, value: Tensor, joint_ids: Any, env_ids: Any) -> None:
        """Write selected joint positions."""

    @abstractmethod
    def write_joint_velocity(self, asset: Any, value: Tensor, joint_ids: Any, env_ids: Any) -> None:
        """Write selected joint velocities."""

    @abstractmethod
    def set_joint_effort(self, asset: Any, value: Tensor, joint_ids: Any) -> None:
        """Set effort targets without clearing other joints."""

    @abstractmethod
    def applied_effort(self, asset: Any) -> Tensor:
        """Read applied actuator efforts."""

    @abstractmethod
    def contact_forces(self, sensor: Any, config: SimEngineConfig) -> Tensor:
        """Read normal or total contact forces according to configuration."""

    @abstractmethod
    def simulation_config(self, config: SimEngineConfig, device: str) -> Any:
        """Build the native simulation configuration."""

    @abstractmethod
    def clone_environments(self, scene: Any) -> None:
        """Replicate the authored source environment."""

    @abstractmethod
    def has_gui(self, sim: Any) -> bool:
        """Whether the native application has an interactive viewer."""

    @abstractmethod
    def is_rendering(self, sim: Any) -> bool:
        """Whether the native renderer needs scheduled simulation renders."""

    @abstractmethod
    def physics_time(self, sim: Any) -> float:
        """Return the physics clock in seconds."""

    @abstractmethod
    def forward_kinematics(self, sim: Any, asset: Any) -> None:
        """Refresh native kinematics after state writes without integrating."""

    @abstractmethod
    def write_external_wrench(self, asset: Any, wrench: Tensor, body_ids: Any, env_ids: Any) -> None:
        """Submit world-frame forces and torques for the selected bodies."""

    @abstractmethod
    def create_camera_cfg(self, *, offset_position: Any, offset_orientation: Any, **kwargs: Any) -> Any:
        """Build the runtime's optimized camera configuration."""

    @abstractmethod
    def create_camera(self, cfg: Any) -> Any:
        """Create the runtime's optimized camera."""

    @property
    def shared_camera_rendering(self) -> bool:
        """Whether a capture must prepare all perception cameras together."""
        return False

    def refresh_cameras(self, cameras: list[Any], *, force: bool = False) -> None:
        """Prepare due cameras for readout; Lab 2 reads its existing render pass."""

    def body_positions(self, asset: Any) -> Tensor:
        return self.tensor(asset.data.body_link_pos_w)

    def body_linear_velocity(self, asset: Any) -> Tensor:
        return self.tensor(asset.data.body_link_lin_vel_w)

    def body_angular_velocity(self, asset: Any) -> Tensor:
        return self.tensor(asset.data.body_com_ang_vel_w)

    def write_root_state(self, asset: Any, states: Tensor, env_ids: Any) -> None:
        """Write XYZW root link poses and COM velocities for the selected rows."""
        self.write_root_pose(asset, states[:, :7], env_ids)
        self.write_root_velocity(asset, states[:, 7:], env_ids)

    def has_viewport(self, sim: Any) -> bool:
        return self.has_gui(sim)

    def render(self, sim: Any) -> None:
        sim.render()

    def prepare_scene(self, scene: Any) -> None:
        """Prepare cloning before assets are authored."""

    def stage_context(self, sim: Any) -> AbstractContextManager[None]:
        """Select the simulation stage while authoring or initializing assets."""
        return nullcontext()

    def configure_scene_cameras(self, scene_cfg: Any) -> None:
        """Add cameras that the SDK declares for its viewer."""

    def register_scene(self, sim: Any, scene: Any) -> None:
        """Publish a constructed scene to native renderer and visualizer consumers."""

    def write_scene_data(self, sim: Any, scene: Any) -> None:
        """Flush staged scene writes to the native simulation."""
        scene.write_data_to_sim()

    def restore_initial_articulation_state(self, asset: Any, env_origins: Tensor) -> None:
        """Restore configured state when native physics initialization advances it."""

    def create_viewport_controller(self, frontend: Any, viewer_cfg: Any) -> Any:
        """Create the frontend's camera controller when an interactive view exists."""
        if not self.has_viewport(frontend.sim):
            return None
        from holosoma.simulator.isaacsim.isaaclab_viewpoint_camera_controller import ViewportCameraController

        return ViewportCameraController(frontend, viewer_cfg)


GPU_MAX_RIGID_PATCH_COUNT = 10 * 2**15


def physx_scene_kwargs(config: Any) -> dict[str, Any]:
    """Map Holosoma's PhysX scene policy to the SDK fields."""
    return {
        "bounce_threshold_velocity": config.bounce_threshold_velocity,
        "solver_type": config.solver_type,
        "max_position_iteration_count": config.num_position_iterations,
        "max_velocity_iteration_count": config.num_velocity_iterations,
        "gpu_max_rigid_patch_count": GPU_MAX_RIGID_PATCH_COUNT,
    }
