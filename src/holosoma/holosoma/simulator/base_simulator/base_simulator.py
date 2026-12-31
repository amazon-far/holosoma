from __future__ import annotations

import dataclasses
import math
import warnings
from collections.abc import Mapping, Sequence
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from loguru import logger

from holosoma.config_types.experiment import TrainingConfig
from holosoma.config_types.full_sim import FullSimConfig
from holosoma.config_types.robot import RobotConfig
from holosoma.config_types.scene import SceneConfig
from holosoma.config_types.sensor import ContactSensorConfig, RaycastTargetsConfig
from holosoma.config_types.simulator import SimulatorInitConfig
from holosoma.hooks import HookHandle, HookRef, HookRegistry, Phase, if_present
from holosoma.managers.terrain import TerrainManager
from holosoma.simulator.base_simulator.state import DERIVED, STATE, SimState, StateTensor
from holosoma.simulator.shared.external_wrench import ExternalWrenchAccumulator, WrenchTarget
from holosoma.simulator.shared.object_registry import ObjectRegistry, ObjectType
from holosoma.simulator.shared.scene_types import SceneInterface
from holosoma.simulator.shared.sensor_manager import SensorManager
from holosoma.simulator.types import ActorIndices, ActorNames, ActorPoses, ActorStates, EnvIds
from holosoma.task_hooks import TASK_SLOT, EpisodeStart
from holosoma.utils.experiment_paths import get_video_dir
from holosoma.utils.safe_torch_import import torch
from holosoma.utils.simulator_config import SimulatorType, get_simulator_type

if TYPE_CHECKING:
    from holosoma.config_types.articulation import ArticulationConfig
    from holosoma.simulator.shared.camera_controller import CameraController
    from holosoma.simulator.shared.contact_substep import ContactSubstepRecorder
    from holosoma.simulator.shared.simulator_bridge import SimulatorBridge
    from holosoma.simulator.shared.video_recorder import VideoRecorderInterface
    from holosoma.simulator.shared.virtual_gantry import VirtualGantry


RIGID_BODY_STATE_FIELDS = ("rigid_body_pos_w", "rigid_body_quat_w", "rigid_body_lin_vel_w", "rigid_body_ang_vel_w")
"""The per-link state fields, for the robot and (suffixed ``/<object>``) each articulated object."""


def _dof_state_by_names(
    names: Sequence[str] | None,
    dof_names: Sequence[str],
    owner: str,
    dof_pos: torch.Tensor,
    dof_vel: torch.Tensor,
    env_ids: EnvIds | None,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """``{joint: (position, velocity)}`` of ``owner``'s named DOFs (all by default) from its state tensors."""
    names = list(dof_names) if names is None else list(names)
    cols = _dof_indices(names, dof_names, owner)
    rows = slice(None) if env_ids is None else env_ids
    positions, velocities = dof_pos[rows][:, cols], dof_vel[rows][:, cols]
    return {name: (positions[:, i], velocities[:, i]) for i, name in enumerate(names)}


def _dof_indices(names: Sequence[str], dof_names: Sequence[str], owner: str) -> list[int]:
    """Each of ``names``' index in ``dof_names``; raise ``ValueError`` naming ``owner`` for an unknown name."""
    index = {name: i for i, name in enumerate(dof_names)}
    unknown = [name for name in names if name not in index]
    if unknown:
        raise ValueError(f"Unknown DOF names {unknown}; {owner}'s DOFs are {list(dof_names)}")
    return [index[name] for name in names]


def validate_ray_query(
    num_envs: int,
    origins: torch.Tensor,
    directions: torch.Tensor,
    max_distance: float,
    env_ids: torch.Tensor | None,
) -> tuple[int, int]:
    if env_ids is not None and (env_ids.ndim != 1 or env_ids.dtype != torch.long):
        raise ValueError("Ray environment IDs must be a one-dimensional int64 tensor.")
    num_envs = num_envs if env_ids is None else env_ids.numel()
    if directions.ndim != 3 or directions.shape[0] != num_envs or directions.shape[-1] != 3:
        raise ValueError("Ray directions must have shape [environments, rays, 3].")
    if origins.shape not in ((num_envs, 1, 3), directions.shape):
        raise ValueError("Ray origins must have shape [environments, 1 or rays, 3].")
    if not math.isfinite(max_distance) or max_distance <= 0:
        raise ValueError("Ray max_distance must be finite and positive.")
    return num_envs, directions.shape[1]


class BaseSimulator:
    """Base class for robotic simulation environments.

    Provides a unified framework for simulation setup, environment creation, and control
    over robotic assets and simulation properties. Includes unified state accessors
    for cross-simulator compatibility.

    The unified interface abstracts differences between the flat tensor approach
    and IsaacSim's object-based tensors, providing consistent APIs for object state
    management across both simulators.

    Robot State
    -----------
    Robot state tensors (``dof_pos``, ``robot_root_states``, body state, ...) are served by
    ``self.state`` (:class:`~holosoma.simulator.base_simulator.state.SimState`). They are current at
    every read, and written by assigning into them in place; call :meth:`forward_kinematics` when a
    write must be visible before the next physics step. Code that changes the simulation's state
    through the backend instead must wrap the change in ``with sim.state.mutation(STATE):``, so the served
    tensors are re-read afterwards.

    Actor Concept
    -------------
    An "actor" in this simulation framework refers to any named physical entity
    that can be manipulated in the simulation. This includes:

    - **Robots**: Articulated bodies with controllable joints (e.g., "humanoid_robot")
    - **Objects**: Rigid bodies like tools, furniture, or obstacles (e.g., "hammer_tool", "workbench_table")
    - **Scene Elements**: Environmental objects loaded from scene files (e.g., "wall_001", "floor_plane")

    All actors have:
    - Unique string identifiers for name-based access
    - 6DOF pose (position + orientation) relative to their asset-defined origin
    - Physical properties (mass, collision geometry, material properties)
    - State information including velocities and accelerations

    **Important**: The pose reference point (origin) is **asset-dependent** and defined
    by the asset file (URDF, USD, etc.), not by the simulator framework. For example:
    - Robot origins might be at the base link center, pelvis, or foot contact point
    - Object origins could be at geometric center, bottom corner, or functional point

    Note that different simulation frameworks use varying terminology for actors e.g., objects,
    models, bodies, entities.

    This abstraction allows the same API to work with any physical entity in the simulation,
    whether it's a complex robot or a simple rigid body object, while respecting each
    asset's coordinate frame conventions.

    Important Implementation Notes
    ------------------------------
    **Actor Index Ordering**: Actor indices returned by get_actor_indices() may have
    different ordering between simulator implementations. Always get indices dynamically
    to maintain maximum simulator-agnostic code. Never assume or hardcode specific
    index values in task/environment code.

    **State Synchronization**:
    - MuJoCo: State changes applied immediately
    - IsaacSim: State changes can be deferred for batching (see write_state_updates)

    Examples
    --------
    **Unified Interface (Recommended)**:
    >>> # Works identically across both simulators
    >>> states = sim.get_actor_states(["obj0", "table"], env_ids)
    >>> sim.set_actor_states(["obj0", "table"], env_ids, new_states)

    **Direct Tensor-Like Access (Advanced)**:
    >>> # Always get indices dynamically on or after setup - don't hardcode values.
    >>> indices = sim.get_actor_indices(["robot", "obj0", "obj1"], env_ids)
    >>>
    >>> states = sim.all_root_states[indices]          # gather [len(indices), 13]
    >>> sim.all_root_states[indices] = new_states      # scatter
    >>> sim.write_state_updates()                      # Sync changes

    ``all_root_states`` is a duck-typed proxy (NOT a ``torch.Tensor``) spanning all actors
    (robot, scene, and individual objects), routing ``[indices]`` reads/writes through
    ``get/set_actor_states_by_index``. Supported surface: ``[indices]`` and
    ``[indices, column_slice]`` read/write, ``.shape``, ``.device``, ``.dtype``, ``.clone()``.
    Tensor-only methods (``.view``/``.reshape``/``.to``) and ``isinstance(_, torch.Tensor)`` are
    not supported.

    Use ``set_actor_states`` to write objects.

    **Anti-Pattern (Don't Do This)**:
    >>> # Never assume specific index values
    >>> indices = torch.tensor([0, 1, 2])  # WRONG - hardcoded indices
    >>> # Always get indices dynamically to remain simulator-agnostic
    >>> indices = sim.get_actor_indices(["robot", "obj0"], env_ids)

    **Batched Updates (Performance)**:
    >>> # Batch multiple updates for efficiency in IsaacSim
    >>> sim.set_actor_states(["obj0"], env_ids, states1, write_updates=False)
    >>> sim.set_actor_states(["obj1"], env_ids, states2, write_updates=False)
    >>> sim.write_state_updates()  # Single batch sync

    **External forces (cross-backend)**: apply a world-frame force/torque to a robot or object body
    via :meth:`apply_external_force`. Forces accumulate per substep and reset after each step, so
    re-apply every step (e.g. from a ``PRE_STEP`` hook) to sustain them:
    >>> sim.apply_external_force("robot", forces=f, body_names=["torso_link"], env_ids=env_ids)
    >>> sim.apply_external_force("tbox", torques=t, env_ids=env_ids)  # torque only
    >>> sim.apply_external_force("obj0", forces=f, torques=t, env_ids=env_ids)

    **Robot rigid-body kinematics (cross-backend)**: read per-body world-frame pose/velocity of the
    robot's link frames via the state tensors :attr:`rigid_body_pos_w`,
    :attr:`rigid_body_quat_w` (xyzw), :attr:`rigid_body_lin_vel_w`,
    :attr:`rigid_body_ang_vel_w` — each ``[num_envs, num_bodies, k]`` in holosoma body order.
    Position and linear velocity refer to the same link-frame origin (not the inertial COM). Index
    the body axis by name with :meth:`find_rigid_body_indice`:
    >>> foot_z = sim.rigid_body_pos_w[:, sim.find_rigid_body_indice("left_ankle_roll_link"), 2]
    An object (non-robot actor) body state is its root state — use :meth:`get_actor_states`.
    """

    training_config: TrainingConfig
    simulator_config: SimulatorInitConfig
    scene_config: SceneConfig
    robot_config: RobotConfig

    sim_dt: float
    viewer: object | None
    # Robot state, bound by each backend in prepare_sim (see holosoma.simulator.base_simulator.state).
    dof_pos = StateTensor("Robot DOF positions, ``[num_envs, num_dof]`` in ``robot_config.dof_names`` order.")
    dof_vel = StateTensor("Robot DOF velocities, ``[num_envs, num_dof]``.")
    dof_acc = StateTensor("Robot DOF accelerations, ``[num_envs, num_dof]``.")
    robot_root_states = StateTensor(
        "Robot root state ``[num_envs, 13]``: position, orientation (xyzw), world-frame linear and angular velocity."
    )
    object_root_states = StateTensor(
        "Non-robot root states ``[num_envs, num_objects, 13]`` in ``object_state_names`` order; world-frame, xyzw."
    )
    base_linear_acc = StateTensor("Robot root linear acceleration, ``[num_envs, 3]``.")
    contact_forces = StateTensor("Net contact force per robot body, ``[num_envs, num_bodies, 3]``.")
    contact_recorder: ContactSubstepRecorder

    # Backend mappings populated during setup. Canonical names/counts are properties of robot_config.
    body_ids: list[int]
    dof_ids: list[int]
    body_name_map: dict[str, str]
    root_body_name: str | None  # None if the physical root is omitted from canonical body observations.
    scene: SceneInterface
    # Unified all-actors (robot + objects) root-state view: a duck-typed UnifiedRootStatesView,
    # not a torch.Tensor. Index with get_actor_indices results for any actor; supports [indices]
    # read/write, .shape/.device/.dtype/.clone(), not Tensor-only methods (.view/.reshape/.to).
    all_root_states: torch.Tensor

    height_samples: None | torch.Tensor

    num_envs: int

    debug_viz_enabled: bool = False

    env_origins: torch.Tensor

    # Robot per-body kinematics, [num_envs, num_bodies, k] in holosoma body order.
    rigid_body_pos_w = StateTensor("Robot per-body world positions, ``[num_envs, num_bodies, 3]``.")
    rigid_body_quat_w = StateTensor("Robot per-body world orientations (xyzw), ``[num_envs, num_bodies, 4]``.")
    rigid_body_lin_vel_w = StateTensor("Robot link-origin world linear velocities, ``[num_envs, num_bodies, 3]``.")
    rigid_body_ang_vel_w = StateTensor("Robot per-body world angular velocities, ``[num_envs, num_bodies, 3]``.")

    def __init__(self, tyro_config: FullSimConfig, terrain_manager: TerrainManager, device: str, hooks: HookRegistry):
        """
        Initializes the base simulator with configuration settings and simulation device.

        Parameters
        ----------
        tyro_config: FullSimConfig
            Tyro configuration for the simulation.
        terrain_manager: TerrainManager
            Manager for the legacy terrain term, which can be disabled.
        device: str
            Device type for simulation ('cpu' or 'cuda').
        hooks: HookRegistry
            The owning task's hook registry; the simulator registers its own callbacks on it.

        """
        self.state = SimState()
        self.viewer = None
        self.terrain_manager = terrain_manager
        self.training_config = tyro_config.training
        self.simulator_config = tyro_config.simulator
        self.scene_config = tyro_config.scene
        self.tyro_config = tyro_config
        self.sensor_config = tyro_config.sensors
        if "contact_sensor" in self.sensor_config and not isinstance(
            self.sensor_config["contact_sensor"], ContactSensorConfig
        ):
            raise ValueError("Camera and LiDAR name 'contact_sensor' conflicts with Isaac's native robot contact view.")
        self.robot_config = tyro_config.robot
        self.joint_drive = tyro_config.joint_drive
        self.video_config = tyro_config.logger.video
        self.sim_device = device
        self.headless = False
        self.debug_viz_enabled = self.simulator_config.debug_viz
        self.object_registry = ObjectRegistry(device)
        self._object_state_pairs: tuple[tuple[str, torch.Tensor], ...] = ()
        # External-force accumulator (apply_external_force / flush_external_wrench). Composed
        # helper, like the bridge/gantry below; allocates per-actor buffers lazily on first use.
        self._external_wrench = ExternalWrenchAccumulator(self)
        self.kinematic_playback: bool = self.simulator_config.sim.kinematic_playback
        # The clock time() reports under kinematic playback: one sim dt per step, or as a caller sets it.
        self.kinematic_time = 0.0
        self.hooks = hooks
        # A frame whose capture hook is disabled leaves nothing due.
        self.hooks.add(Phase.FRAME_BEGIN, lambda: self.sensor_manager.clear_due(), name="sensors.clear_due")
        # Buffer-filling hooks order between capture and render; egress consumers follow render.
        self.sensor_capture_hook: HookHandle = self.hooks.add(
            Phase.FRAME_END, self.render_sensors, name="sensors.capture"
        )
        self.sensor_render_hook: HookHandle = self.hooks.add(
            Phase.FRAME_END, self._sensors_rendered, name="sensors.render", after=self.sensor_capture_hook
        )
        # Cooperative shutdown flag: set via request_shutdown(), polled by the SimulationTask run loop.
        self.shutdown_requested = False
        self._shutdown_reason = ""

        # Virtual gantry system
        self.virtual_gantry: VirtualGantry | None = None

        # Camera controller for viewer tracking
        self.camera_controller: CameraController | None = None

        # Video recording system
        self.video_recorder: VideoRecorderInterface | None = None

        # Bridge system
        self.bridge: SimulatorBridge | None = None

        # The registry stays available even without sensors; native resources are created at setup.
        sim_cfg = self.simulator_config.sim
        self.sensor_manager = SensorManager(
            device,
            sim_cfg.fps / sim_cfg.control_decimation_steps,
            num_envs=self.training_config.num_envs,
            state=self.state,
            physics_hz=sim_cfg.fps,
        )
        self.sensor_contact_hook: HookHandle = self.hooks.add(
            Phase.POST_STEP, self._publish_contact_sensors, name="sensors.contact"
        )

        # To be overridden by subclasses
        self.height_samples = None

        if tyro_config.experiment_dir is not None and self.video_config.save_dir is None:
            self.video_config = dataclasses.replace(
                self.video_config, save_dir=str(get_video_dir(Path(tyro_config.experiment_dir)))
            )

        self.logger_cfg = tyro_config.logger

        # force video recording when headless_recording=true for backwards compatibility
        video_recording_enabled = self.logger_cfg.headless_recording or self.video_config.enabled
        self.video_config = dataclasses.replace(self.video_config, enabled=video_recording_enabled)

    @property
    def num_dof(self) -> int:
        """Number of canonical robot DOFs."""
        return len(self.robot_config.dof_names)

    @property
    def num_bodies(self) -> int:
        """Number of canonical robot bodies."""
        return len(self.robot_config.body_names)

    @property
    def dof_names(self) -> list[str]:
        """Canonical robot DOFs in configured order."""
        return self.robot_config.dof_names

    @property
    def body_names(self) -> list[str]:
        """Canonical robot bodies in configured observation order."""
        return self.robot_config.body_names

    @property
    def _body_list(self) -> list[str]:
        """Legacy backend alias of canonical ``body_names``."""
        return self.robot_config.body_names

    # ----- Configuration Setup Methods -----

    def set_headless(self, headless: bool) -> None:
        """
        Sets the headless mode for the simulator.

        Args:
            headless (bool): If True, runs the simulation without graphical display.
        """
        self.headless = headless

    def setup(self) -> None:
        """
        Initializes the simulator parameters and environment. This method should be implemented
        by subclasses to set specific simulator configurations.
        """
        raise NotImplementedError("The 'setup' method must be implemented in subclasses.")

    def prepare_manager_fields(self, **managers: Any) -> None:
        """Scan managers for field requirements and prepare them.

        Parameters
        ----------
        **managers : Any
            Manager instances to scan for field requirements.
        """
        # default is no-op

    # ----- Terrain Setup Methods -----

    def setup_terrain(self) -> None:
        """
        Configures the terrain based on specified mesh type.

        Args:
            mesh_type (str): Type of terrain mesh ('plane', 'trimesh').
        """
        raise NotImplementedError("The 'setup_terrain' method must be implemented in subclasses.")

    # ----- Robot Asset Setup Methods -----

    def load_assets(self) -> None:
        """Load robot assets and establish backend name/ID mappings."""
        raise NotImplementedError("The 'load_assets' method must be implemented in subclasses.")

    def get_supported_scene_formats(self) -> list[str]:
        """Returns the scene formats supported by this simulator in order of preference.

        This method should be implemented by subclasses to specify which scene file
        formats they can load and in what order of preference they should be tried.

        Returns
        -------
        list[str]
            List of supported scene formats in preference order (e.g., ['urdf', 'usd'])

        Raises
        ------
        NotImplementedError
            If not implemented by subclass
        """
        raise NotImplementedError(
            f"Simulator {type(self).__name__} must implement get_supported_scene_formats() method"
        )

    # ----- Environment Creation Methods -----

    def create_envs(
        self,
        num_envs: int,
        env_origins: torch.Tensor,
        base_init_state: torch.Tensor,
        env_config: dict[str, Any],
    ) -> None:
        """
        Creates and initializes environments with specified configurations.

        Args:
            num_envs (int): Number of environments to create.
            env_origins (list): List of origin positions for each environment.
            base_init_state (array): Initial state of the base.
            env_config (dict): Configuration for each environment.
        """
        raise NotImplementedError("The 'create_envs' method must be implemented in subclasses.")

    # ----- Scene-asset registration (shared across backends) -----

    def _register_scene_assets(self) -> None:
        """Register the robot and every scene asset in the ObjectRegistry.

        Shared across backends: each supplies its spawned data via ``_collect_spawned_actors``;
        this sorts the actors by name, prepends the robot, splits the rest into SCENE (static) /
        INDIVIDUAL (free) bands (each numbered from 0), sizes the registry ranges from the
        per-type counts, and registers each entry.
        """
        robot_pose, items = self._collect_spawned_actors()

        # Sort scene actors by name so the registry slot (position_in_type) each one lands
        # at is backend-independent. Robot stays first (it's prepended after the sort and
        # is not part of `items`).
        items = sorted(items, key=lambda item: item[0])

        # The robot's name/type/position are fixed and it carries no scene-configured velocity,
        # so it's the same constant entry for every backend (only its pose differs). A fixed-base
        # robot stays in the ROBOT band at slot 0 but is flagged static like a welded SCENE body.
        # The rest split into the SCENE (static) / INDIVIDUAL (free) bands; pose/velocity pass through.
        entries = [("robot", ObjectType.ROBOT, 0, robot_pose, None, self.robot_config.asset.fix_base_link)]
        free_pos = scene_pos = 0
        for name, is_static, pose, velocity in items:
            if is_static:
                entries.append((name, ObjectType.SCENE, scene_pos, pose, velocity, True))
                scene_pos += 1
            else:
                entries.append((name, ObjectType.INDIVIDUAL, free_pos, pose, velocity, False))
                free_pos += 1

        self.object_registry.setup_ranges(
            self.num_envs,
            robot_count=1,
            scene_count=scene_pos,
            individual_count=free_pos,
        )

        for name, object_type, position, pose, velocity, is_static in entries:
            self.object_registry.register_object(name, object_type, position, pose, velocity, is_static=is_static)
        self.object_registry.finalize_registration()
        # Resolved once, so cache refreshes need no host readback and keep one ordering.
        self._object_state_pairs = tuple(
            (name, env_ids) for name, env_ids in self.object_registry.resolved_objects() if name != "robot"
        )

    @property
    def object_state_names(self) -> tuple[str, ...]:
        """Names of all non-robot actors in the cached root-state column order."""
        return tuple(name for name, _env_ids in self._object_state_pairs)

    @property
    def object_dof_names(self) -> dict[str, list[str]]:
        """Joint names of each articulated object, in the column order of its joint state."""
        return {name: list(obj.dof_names) for name, obj in self.scene_config.articulated_objects.items()}

    @property
    def object_body_names(self) -> dict[str, list[str]]:
        """Served links of each articulated object, in the column order of its link state."""
        return {name: list(obj.body_names) for name, obj in self.scene_config.articulated_objects.items()}

    def object_default_dof_pos(self, name: str) -> torch.Tensor:
        """Default joint positions of articulated object ``name``, ``[n]`` in its ``dof_names`` order."""
        return self._object_default_dof_pos[name]

    @cached_property
    def _object_default_dof_pos(self) -> dict[str, torch.Tensor]:
        return {
            name: torch.tensor(list(obj.default_dof_positions().values()), device=self.sim_device)
            for name, obj in self.scene_config.articulated_objects.items()
        }

    def object_rigid_body_states(self, name: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """World position, xyzw orientation, linear and angular velocity of articulated object ``name``'s served links.

        Each is ``[num_envs, len(body_names), k]``, as the robot's ``rigid_body_*_w``; state ``rigid_body_*_w/<name>``.
        """
        return cast(
            "tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]",
            tuple(self.state.get(f"{field}/{name}") for field in RIGID_BODY_STATE_FIELDS),
        )

    def object_dof_pos(self, name: str) -> torch.Tensor:
        """Joint positions of articulated object ``name``, ``[num_envs, n]``: writable ``object_dof_pos/<name>``."""
        return self.state.get(f"object_dof_pos/{name}")

    def object_dof_vel(self, name: str) -> torch.Tensor:
        """Joint velocities of articulated object ``name``, ``[num_envs, n]``: writable ``object_dof_vel/<name>``."""
        return self.state.get(f"object_dof_vel/{name}")

    def _collect_spawned_actors(
        self,
    ) -> tuple[torch.Tensor, list[tuple[str, bool, torch.Tensor, torch.Tensor | None]]]:
        """Return ``(robot_pose, items)`` describing what this backend spawned.

        - ``robot_pose``: the robot's ``[num_envs, 7]`` initial pose, in the backend's own
          world/local convention.
        - ``items``: one ``(name, is_static, pose, velocity)`` per spawned scene actor, free
          and static bodies alike, including the 1->N bodies a scene file expands into. ``pose``
          is ``[num_envs, 7]``; ``velocity`` is ``[num_envs, 6]`` or ``None`` for zero. Order is
          irrelevant (``_register_scene_assets`` sorts by name), so collect them however is
          natural for the backend.

        ``_register_scene_assets`` turns this into the registry: it sorts, prepends the robot, and
        classifies ``items`` into type bands identically for every backend, so the subclass only
        describes its actors, not how they map to the registry.
        """
        raise NotImplementedError("Backends with scene assets must implement _collect_spawned_actors().")

    # ----- Property Retrieval Methods -----

    def get_simulator_type(self) -> SimulatorType:
        """Get the simulator type for this simulator instance.

        Returns:
            SimulatorType: The type of simulator (ISAACSIM, MUJOCO)
        """
        return get_simulator_type()

    def get_dof_limits_properties(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Retrieves the DOF (degrees of freedom) limits and properties.

        Returns:
            Tuple of tensors representing position limits, velocity limits, and torque limits for each DOF.
        """
        raise NotImplementedError("The 'get_dof_limits_properties' method must be implemented in subclasses.")

    def find_rigid_body_indice(self, body_name: str) -> int:
        """
        Finds the index of a specified rigid body.

        Args:
            body_name (str): Name of the rigid body to locate.

        Returns:
            int: Index of the rigid body.
        """
        raise NotImplementedError("The 'find_rigid_body_indice' method must be implemented in subclasses.")

    # ----- External forces (public, cross-backend) -----

    def apply_external_force(
        self,
        actor_name: str,
        *,
        forces: torch.Tensor | None = None,
        torques: torch.Tensor | None = None,
        body_names: list[str] | None = None,
        env_ids: EnvIds | None = None,
    ) -> None:
        """Add a world-frame external force and/or torque to a body for THIS substep.

        ``forces`` and ``torques`` are peers — pass either or both (at least one). Both ACCUMULATE,
        so multiple callers per substep compose, and last exactly ONE substep — re-apply every step
        (e.g. from a ``PRE_STEP`` hook) to sustain them. Applied at the body centre of mass in the
        WORLD frame on every backend.

        Args:
            actor_name: ``"robot"`` (the robot articulation) or an object/scene actor name (e.g.
                ``"obj0"``). Objects must be free bodies to respond; a wrench on a static/kinematic
                body is written but inert.
            forces: World-frame force (N). Shapes (``N`` = envs, ``B`` = bodies): ``[3]``, ``[N, 3]``
                (per-env), ``[B, 3]`` (per-body, when ``N != B``), or ``[N, B, 3]`` (required when
                ``N == B``). ``None`` => no force.
            torques: World-frame torque (N·m) at the CoM, same shape rules as ``forces``. ``None`` =>
                no torque.
            body_names: Actor bodies to target, by name; ``None`` => all (its single body, for an
                object).
            env_ids: Environments to target; ``None`` => all. Duplicated ids accumulate (consistent
                with the additive contract).

        Raises:
            ValueError: both ``forces`` and ``torques`` are ``None``; unknown ``actor_name`` /
                ``body_names``; an ``env_id`` outside ``[0, num_envs)``; or a component not
                broadcastable to ``[N, B, 3]``.

        Note:
            All external forces should go through this API. The flush writes a touched body across
            ALL envs (untargeted envs read the accumulator's zeros), so code applying forces through
            a backend's native API directly is only safe on bodies this API never touches.
        """
        self._external_wrench.apply(actor_name, forces=forces, torques=torques, body_names=body_names, env_ids=env_ids)

    def flush_external_wrench(self) -> None:
        """Apply this substep's accumulated external forces to native buffers, then reset them.

        Backends MUST call this at the top of :meth:`_advance_substep` (after ``PRE_STEP`` hooks
        accumulate, before the native step) via the :meth:`_write_external_wrench_native` hook.
        """
        self._external_wrench.flush()

    def _write_external_wrench_native(self, targets: list[WrenchTarget]) -> None:
        """Backend hook: write world-frame wrench accumulators to native force buffers.

        Each target carries a ``[num_envs, n_bodies, 6]`` world-frame ``wrench`` and ``write_cols``.
        Implementations must, for the columns in ``write_cols`` only (leaving other bodies untouched):
        SET (not add) the native buffer to the wrench, mapping columns to native body indices and
        converting frame if the native API needs it (only IsaacSim, which is body-local).
        """
        raise NotImplementedError(
            f"{type(self).__name__} must implement _write_external_wrench_native for apply_external_force()"
        )

    # ----- Simulation Preparation -----

    def prepare_sim(self) -> None:
        """
        Prepares the simulation environment and registers the robot state tensors.
        """
        raise NotImplementedError("The 'prepare_sim' method must be implemented in subclasses.")

    # ----- Control Application Methods -----

    def apply_torques_at_dof(self, torques: torch.Tensor, dof_indices: list[int] | None = None) -> None:
        """
        Applies the specified torques to the robot's degrees of freedom (DOF).

        Args:
            torques (tensor): Tensor containing torques to apply. When ``dof_indices`` is None it is
                the full per-DOF vector; otherwise it is aligned with ``dof_indices``.
            dof_indices (list[int] | None): When None (default), write every DOF (the historical
                full-width path). When a list, scatter ``torques`` into ONLY those DOFs' actuators,
                leaving the other slots as their owner wrote them this substep (so a co-controller
                driving the complementary DOFs is not clobbered).
        """
        raise NotImplementedError("The 'apply_torques_at_dof' method must be implemented in subclasses.")

    # ----- DOF access by joint name (public, cross-backend) -----
    #
    # ``dof_pos``/``dof_vel`` and torques are in ``robot_config.dof_names`` order on every backend;
    # these address the same tensors by joint name.

    def dof_indices(self, names: Sequence[str]) -> list[int]:
        """Return each named DOF's index in ``dof_names``.

        Raises:
            ValueError: a name is not one of the robot's DOFs.
        """
        return _dof_indices(names, self.dof_names, "the robot")

    def get_dof_state_by_names(
        self, names: Sequence[str] | None = None, env_ids: EnvIds | None = None
    ) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        """Return ``{joint_name: (position, velocity)}``, each a ``[len(env_ids)]`` tensor.

        Args:
            names: DOFs to read; ``None`` => all, in ``dof_names`` order.
            env_ids: Environments to read; ``None`` => all.
        """
        return _dof_state_by_names(names, self.dof_names, "the robot", self.dof_pos, self.dof_vel, env_ids)

    def set_dof_state_by_names(
        self,
        env_ids: EnvIds | None,
        positions: Mapping[str, float | torch.Tensor],
        velocities: Mapping[str, float | torch.Tensor] | None = None,
    ) -> None:
        """Write the named DOFs' positions (and optionally velocities); other DOFs keep their state.

        Args:
            env_ids: Environments to write; ``None`` => all.
            positions: ``{joint_name: value}``; each value a scalar or a ``[len(env_ids)]`` tensor.
            velocities: Same form as ``positions``; ``None`` leaves velocities unchanged.
        """
        self._set_dof_state_by_names(
            self.dof_names, "the robot", self.dof_pos, self.dof_vel, env_ids, positions, velocities
        )

    def get_object_dof_state_by_names(
        self, name: str, names: Sequence[str] | None = None, env_ids: EnvIds | None = None
    ) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        """Articulated object ``name``'s :meth:`get_dof_state_by_names`."""
        return _dof_state_by_names(
            names,
            self.object_dof_names[name],
            f"articulated object {name!r}",
            self.object_dof_pos(name),
            self.object_dof_vel(name),
            env_ids,
        )

    def set_object_dof_state_by_names(
        self,
        name: str,
        env_ids: EnvIds | None,
        positions: Mapping[str, float | torch.Tensor],
        velocities: Mapping[str, float | torch.Tensor] | None = None,
    ) -> None:
        """Articulated object ``name``'s :meth:`set_dof_state_by_names`."""
        self._set_dof_state_by_names(
            self.object_dof_names[name],
            f"articulated object {name!r}",
            self.object_dof_pos(name),
            self.object_dof_vel(name),
            env_ids,
            positions,
            velocities,
        )

    def articulation_config(self, target: str) -> ArticulationConfig:
        """Config of ``target``: ``"robot"`` or an articulated object's name."""
        if target == "robot":
            return self.robot_config
        objects = self.scene_config.articulated_objects
        if target not in objects:
            raise ValueError(f"Unknown articulation {target!r}; expected 'robot' or one of {list(objects)}")
        return objects[target]

    def articulation_dof_names(self, target: str) -> list[str]:
        """DOF names of ``target``: ``"robot"`` or an articulated object's name."""
        if target == "robot":
            return list(self.dof_names)
        return list(self.articulation_config(target).dof_names)

    def get_object_dof_limits_properties(self, name: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Articulated object ``name``'s :meth:`get_dof_limits_properties`, in its ``dof_names`` order."""
        raise NotImplementedError("The 'get_object_dof_limits_properties' method must be implemented in subclasses.")

    def get_object_dof_forces(self, name: str, env_id: int | None = 0) -> torch.Tensor:
        """Articulated object ``name``'s :meth:`get_dof_forces`: the torques :meth:`apply_object_torques` applies."""
        raise NotImplementedError("The 'get_object_dof_forces' method must be implemented in subclasses.")

    def _set_dof_state_by_names(
        self,
        dof_names: Sequence[str],
        owner: str,
        dof_pos: torch.Tensor,
        dof_vel: torch.Tensor,
        env_ids: EnvIds | None,
        positions: Mapping[str, float | torch.Tensor],
        velocities: Mapping[str, float | torch.Tensor] | None,
    ) -> None:
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.sim_device)
        for target, values in ((dof_pos, positions), (dof_vel, velocities or {})):
            for col, value in zip(_dof_indices(list(values), dof_names, owner), values.values(), strict=True):
                target[env_ids, col] = torch.as_tensor(value, dtype=target.dtype, device=target.device)
        self.forward_kinematics()

    def apply_torques_by_names(self, torques: Mapping[str, float | torch.Tensor]) -> None:
        """Apply torques to the named DOFs only (see :meth:`apply_torques_at_dof` with ``dof_indices``).

        Args:
            torques: ``{joint_name: value}``; each value a scalar or a ``[num_envs]`` tensor.
        """
        self.apply_torques_at_dof(self._torque_columns(torques), dof_indices=self.dof_indices(list(torques)))

    def apply_object_torques(self, name: str, torques: torch.Tensor, dof_indices: list[int] | None = None) -> None:
        """Apply joint torques to articulated object ``name``, as :meth:`apply_torques_at_dof` does to the robot.

        ``torques`` is ``[num_envs, n]`` in the object's ``dof_names`` order, or aligned with ``dof_indices`` for a
        subset. Torques persist until overwritten; the joints are passive at zero torque.
        """
        raise NotImplementedError("The 'apply_object_torques' method must be implemented in subclasses.")

    def apply_object_torques_by_names(self, name: str, torques: Mapping[str, float | torch.Tensor]) -> None:
        """Apply torques to the named joints of articulated object ``name`` (see :meth:`apply_object_torques`).

        Args:
            torques: ``{joint_name: value}``; each value a scalar or a ``[num_envs]`` tensor.
        """
        indices = _dof_indices(list(torques), self.object_dof_names[name], f"articulated object {name!r}")
        self.apply_object_torques(name, self._torque_columns(torques), dof_indices=indices)

    def _torque_columns(self, torques: Mapping[str, float | torch.Tensor]) -> torch.Tensor:
        """``torques``' values as a ``[num_envs, len(torques)]`` tensor, scalars broadcast over environments."""
        columns = [
            torch.as_tensor(value, dtype=torch.float32, device=self.sim_device).expand(self.num_envs)
            for value in torques.values()
        ]
        return torch.stack(columns, dim=-1)

    def apply_position_targets_at_dof(
        self, position_targets: torch.Tensor, dof_indices: list[int] | None = None
    ) -> None:
        """Send joint-position targets to the simulator's native PD drive (``FullSimConfig.joint_drive``).

        Parameters
        ----------
        position_targets : torch.Tensor
            Target joint positions ``[num_envs, num_dof]`` in the simulator's DOF order, or ``[num_envs, k]`` aligned
            with ``dof_indices``.
        dof_indices : list[int] | None
            Subset of DOFs to write; ``None`` writes every DOF.
        """
        raise NotImplementedError(f"{type(self).__name__} does not implement the native joint drive")

    def simulate_at_each_physics_step(self) -> None:
        """Advance the simulation by a single step, emitting ``PRE_STEP`` before it and ``POST_STEP`` after.

        One physics integration step, or — with ``sim.kinematic_playback`` — one
        forward-kinematics pass over externally written state.
        """
        self.hooks.emit(Phase.PRE_STEP)
        self._advance_substep()
        if self.kinematic_playback:
            self.kinematic_time += 1.0 / self.simulator_config.sim.fps
        self.hooks.emit(Phase.POST_STEP)

    def _publish_contact_sensors(self) -> None:
        """Publish solved contacts on POST_STEP; playback only updates poses."""
        if not self.kinematic_playback:
            self.sensor_manager.contact_step_completed()

    def _advance_substep(self) -> None:
        """Advance the simulation by one substep: one integration step, or one kinematics pass.

        With ``sim.kinematic_playback``, run :meth:`_forward_kinematics` in place of the native step.
        Otherwise implementations must call ``self.flush_external_wrench()`` before the native step
        (after ``PRE_STEP`` hooks) so :meth:`apply_external_force` takes effect this substep.
        """
        raise NotImplementedError("The '_advance_substep' method must be implemented in subclasses.")

    @property
    def base_quat(self) -> torch.Tensor:
        """Robot root orientation (xyzw), ``[num_envs, 4]``: a view of ``robot_root_states``."""
        return self.robot_root_states[:, 3:7]

    def forward_kinematics(self) -> None:
        """Write pending in-place state writes to the simulation and recompute body poses from them.

        In-place writes otherwise land at the next physics step. No dynamics, rendering or time advance.
        """
        with self.state.mutation(DERIVED):
            self._forward_kinematics()

    def _forward_kinematics(self) -> None:
        """Recompute body poses from the simulation's joint/root state."""
        raise NotImplementedError("The '_forward_kinematics' method must be implemented in subclasses.")

    # Divergence hooks for state the generic robot/object tensors don't cover; no-ops by default.
    def _find_diverged_envs(self, max_abs_qvel: float) -> torch.Tensor | None:
        """Return a ``[num_envs]`` bool mask of envs diverged outside the robot/object state tensors, or ``None``."""
        return None

    def _rest_envs(self, env_ids: torch.Tensor) -> None:
        """Clear solver state of ``env_ids`` and make state outside the robot/object tensors finite and at rest."""

    # ----- Viewer Setup and Rendering Methods -----

    def setup_viewer(self) -> None:
        """
        Sets up a viewer for visualizing the simulation, allowing keyboard interactions.
        """
        raise NotImplementedError("The 'setup_viewer' method must be implemented in subclasses.")

    def render(self, sync_frame_time: bool = True) -> None:
        """
        Renders the simulation frame-by-frame, syncing frame time if required.

        Args:
            sync_frame_time (bool): Whether to synchronize the frame time.
        """
        raise NotImplementedError("The 'render' method must be implemented in subclasses.")

    def native_env_origins(self) -> torch.Tensor | None:
        """Origins this backend always places environments at, or ``None`` if it honours the origins it is given."""
        return None

    def default_env_origins(self) -> torch.Tensor:
        """Return origins for a scene without terrain placement."""
        if hasattr(self, "env_origins"):
            return self.env_origins
        origins = self.native_env_origins()
        if origins is not None:
            return origins
        # Independent worlds can each start at their local origin.
        return torch.zeros((self.training_config.num_envs, 3), device=self.sim_device)

    def match_env_origins(self, origins: torch.Tensor) -> None:
        """Place render-only environments at ``origins`` ``[num_envs, 3]``, where a source simulated them.

        Backends that honour the origins they are built with keep them; check :attr:`env_origins` afterwards.
        """

    def render_applied_state(self) -> None:
        """Flush applied state and bring body poses and renderers up to date, without integrating physics."""
        self.forward_kinematics()

    def time(self) -> float:
        """Get current simulation time in seconds.

        This method is used for clock synchronization between the simulator and
        policy inference in sim2sim setups. The time value is published via ZMQ
        to allow policies (especially WBT policies) to advance motion timesteps
        in sync with the simulation.

        Under ``sim.kinematic_playback`` this is :attr:`kinematic_time` (one sim dt per step);
        the engine's own clock does not advance without integration.

        Returns
        -------
        float
            Current simulation time in seconds.

        See Also
        --------
        SimulatorBridge.transport_step : Publishes this time via ClockPub
        """
        if self.kinematic_playback:
            return self.kinematic_time
        return self._physics_time()

    def _physics_time(self) -> float:
        """The backend's native physics clock (seconds). Implemented per backend."""
        raise NotImplementedError("The '_physics_time' method must be implemented in subclasses.")

    def get_dof_forces(self, env_id: int | None = 0) -> torch.Tensor:
        """Get DOF forces for a specific environment (simulator-agnostic interface).

        This method provides a unified interface for accessing joint forces across
        all simulators. Used by the bridge system for sim2sim force feedback.

        Parameters
        ----------
        env_id : int | None, default=0
            Environment index to query forces for; ``None`` queries every environment.

        Returns
        -------
        torch.Tensor
            Tensor of shape [num_dof] (``[num_envs, num_dof]`` for ``env_id=None``) with measured joint forces, dtype
            torch.float32.

        Raises
        ------
        NotImplementedError
            If not implemented by subclass.
        RuntimeError
            If DOF force sensors are not enabled or forces not available.

        See Also
        --------
        BasicSdk2Bridge._get_actuator_forces : Uses this method for bridge force feedback
        """
        raise NotImplementedError("The 'get_dof_forces' method must be implemented in subclasses.")

    def draw_debug_viz(self) -> None:
        pass

    # ----- Camera Controller Helper Methods -----

    def _init_camera_controller(self) -> None:
        """Initialize shared camera controller for viewer tracking.

        Should be called by subclasses after robot assets are loaded and before
        viewer setup. Creates a CameraController instance configured for the
        interactive viewer.

        The camera controller provides unified camera positioning logic that:
        - Supports multiple camera modes (Fixed, Spherical, Cartesian)
        - Handles robot tracking with configurable body attachment
        - Applies camera smoothing for stable viewing

        Raises
        ------
        ValueError
            If viewer.enabled=True but viewer.camera is None
        Exception
            If camera controller initialization fails
        """
        if self.headless or not self.simulator_config.viewer.enable_tracking:
            logger.debug("Skipping camera controller (headless or tracking disabled)")
            return

        if self.simulator_config.viewer.camera is None:
            raise ValueError("viewer.camera must be provided when viewer.enable_tracking=True")

        try:
            # Conditional import to avoid circular dependencies
            from holosoma.simulator.shared.camera_controller import CameraController

            self.camera_controller = CameraController(
                config=self.simulator_config.viewer.camera,
                simulator=self,
            )
            logger.info("Viewer camera controller initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize viewer camera controller: {e}")
            raise

    # ----- Bridge System Helper Methods -----

    def _init_bridge(self) -> None:
        """Initialize bridge system if enabled.

        Should be called by subclasses after robot assets are loaded
        and before simulation starts. Uses conditional import to avoid
        SDK dependencies when bridge is disabled.

        Raises
        ------
        Exception
            If bridge initialization fails
        """
        if not self.simulator_config.bridge.enabled:
            logger.info("Robot bridge disabled")
            return
        if self.joint_drive is not None:
            raise ValueError(
                f"The SDK bridge writes joint torques, which {type(self).__name__}'s native joint drive rejects."
            )

        try:
            # Conditional import to avoid SDK dependencies
            from holosoma.simulator.shared.simulator_bridge import SimulatorBridge

            self.bridge = SimulatorBridge(self, self.simulator_config.bridge)
            logger.info("Bridge system initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize bridge system: {e}")
            raise

    def register_mount_poses(self) -> None:
        """Serve each sensor's mount offsets as writable state ``mount_pose/<sensor>``, ``[E, 7]`` XYZ + XYZW."""
        manager, state = self.sensor_manager, self.state

        def register(record: Any) -> None:
            def write(rows: torch.Tensor, poses: torch.Tensor) -> None:
                # Unchanged rows skip the backend writer, which is costly on some renderers.
                rows = rows[(poses[rows] != record.mount_poses[rows]).any(-1)]
                if not rows.numel():
                    return
                try:
                    manager.set_mount_pose(record.name, poses[rows], rows, notify=False)
                finally:
                    # The buffer holds what the sensor stores: normalised, or unchanged after a rejected write.
                    # Only differing rows are written, so a buffer served from elsewhere stays untouched.
                    stored = record.mount_poses[rows]
                    differs = (poses[rows] != stored).any(-1)
                    if differs.any():
                        poses[rows[differs]] = stored[differs]

            state.register(
                f"mount_pose/{record.name}",
                lambda: record.mount_poses,
                write=write,
                stale_with=(STATE,),
                stales=(),
            )

        for record in [*manager.cameras, *manager.lidars]:
            if record.mount_poses is not None:
                register(record)
        manager.on_mount_pose_set = lambda name: state.mark_stale(f"mount_pose/{name}")

    def request_shutdown(self, reason: str = "") -> None:
        """Ask the driving loop to end the run gracefully after the current frame.

        Cooperative: sets :attr:`shutdown_requested`; ``SimulationTask.run`` checks it once per
        control frame and exits its loop, running the normal CLOSE teardown. Lets a plugin end a
        finite run (e.g. motion playback reaching the end of its clip). Idempotent; the first
        reason is kept.
        """
        if not self.shutdown_requested:
            self.shutdown_requested = True
            self._shutdown_reason = reason
            logger.info(f"Simulator shutdown requested{f': {reason}' if reason else ''}")

    # ----- Actor/Object Access Interface -----
    # These methods provide unified access to objects registered with ObjectType enum

    def write_state_updates(self) -> None:
        """Write any pending state updates to the simulation.

        Synchronizes deferred state changes to the underlying simulation backend.
        Only needed when using set_actor_states() with write_updates=False for
        batching multiple updates together.

        Usage Patterns
        --------------
        **Automatic sync (current default behavior):**
        >>> sim.set_actor_states(["obj0"], env_ids, states)  # Auto-synced

        **Manual batching for performance:**
        >>> sim.set_actor_states(["obj0"], env_ids, states1, write_updates=False)
        >>> sim.set_actor_states(["obj1"], env_ids, states2, write_updates=False)
        >>> sim.write_state_updates()  # Batch sync

        **Direct access via all_root_states (any actor, incl. "robot"):**
        >>> sim.all_root_states[indices] = new_states  # Direct modification
        >>> sim.write_state_updates()  # Sync changes

        Implementation Notes
        --------------------
        - **IsaacSim**: Flushes deferred updates via scene.write_data_to_sim()

        See Also
        --------
        set_actor_states : Method that can defer updates for batching

        Raises
        ------
        NotImplementedError
            If not implemented by subclass
        """
        raise NotImplementedError("Must be implemented in subclasses.")

    # Default methods - delegate to by_names
    def get_actor_states(self, names: ActorNames, env_ids: EnvIds) -> ActorStates:
        """Get actor states by name (default interface).

        This is the standard interface that maintains backward compatibility.
        Delegates to get_actor_states_by_names().

        Parameters
        ----------
        names : ActorNames
            Actor names to query (see ActorNames type)
        env_ids : EnvIds | None, default=None
            Environment IDs to query (see EnvIds type). If None, returns indices for all environments.

        Returns
        -------
        ActorStates
            Actor states for the specified actors and environments

        Examples
        --------
        >>> # Standard usage (backward compatible)
        >>> actor_names = ["obj0", "table_pantene", "robot"]
        >>> env_ids = torch.tensor([0, 1, 2], device=device)
        >>> states = sim.get_actor_states(actor_names, env_ids)
        >>> # Shape: [9, 13] for 3 objects x 3 environments

        See Also
        --------
        get_actor_states_by_names : Explicit names-based method
        get_actor_states_by_index : Performance-optimized indices method
        """
        return self.get_actor_states_by_names(names, env_ids)

    def set_actor_states(
        self, names: ActorNames, env_ids: EnvIds, states: ActorStates, write_updates: bool = True
    ) -> None:
        """Set actor states by name (default interface).

        This is the standard interface that maintains backward compatibility.
        Delegates to set_actor_states_by_names().

        Parameters
        ----------
        names : ActorNames
            Actor names to update (see ActorNames type)
        env_ids : EnvIds
            Environment IDs to update (see EnvIds type)
        states : ActorStates
            New actor states (see ActorStates type)
        write_updates : bool
            Whether to sync changes immediately

        Examples
        --------
        >>> # Standard usage (backward compatible)
        >>> sim.set_actor_states(["obj0", "table"], env_ids, new_states)

        See Also
        --------
        set_actor_states_by_names : Explicit names-based method
        set_actor_states_by_index : Performance-optimized indices method
        """
        return self.set_actor_states_by_names(names, env_ids, states, write_updates)

    def set_static_body_pose(self, names: ActorNames, env_ids: EnvIds | None, poses: ActorPoses) -> None:
        """Kinematically relocate static (SCENE) scene bodies at runtime.

        Convenience over :meth:`set_actor_states` for the common "move a static obstacle" case:
        it zero-pads the 7-wide pose to a full 13-wide state and forwards. Static actors
        reject nonzero velocity commands. Works the same on every backend
        (MuJoCo via body_pos/body_quat + forward-kinematics; IsaacSim
        via the kinematic rigid-body write).

        Parameters
        ----------
        names : ActorNames
            SCENE (static) body names to relocate. (Free INDIVIDUAL bodies also accept this, but
            for those :meth:`set_actor_states` with a velocity is usually what you want.)
        env_ids : EnvIds or None
            Environments to update (``None`` = all envs, as in :meth:`get_actor_indices`).
        poses : ActorPoses
            ``[len(names) * len(env_ids), 7]`` = ``[x, y, z, qx, qy, qz, qw]`` (xyzw). FULL pose:
            position + orientation, in the **WORLD frame**, the single backend-independent
            convention shared by :meth:`set_actor_states`, :meth:`get_actor_states`, and
            :meth:`get_actor_initial_poses` on every backend.

        Notes
        -----
        A single large teleport imparts no momentum and can let a fast dynamic body tunnel
        through; increment the pose over several steps to sweep/push dynamics. Read the live
        moved pose back via :meth:`get_actor_states` (NOT ``get_actor_initial_poses``, which
        returns the spawn pose).
        """
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.sim_device)
        if not names or len(env_ids) == 0:
            return
        zeros = torch.zeros(poses.shape[0], 6, device=poses.device, dtype=poses.dtype)
        self.set_actor_states(list(names), env_ids, torch.cat([poses, zeros], dim=1))

    # ----- Sensor interface -----

    def _sensors_rendered(self) -> None:
        """Check that every due remote camera has been given a frame."""
        due = self.sensor_manager.last_due
        if unserved := {
            record.name: record.config.remote
            for record in self.sensor_manager.cameras
            if record.config.remote and record.name in due and not record.written
        }:
            raise RuntimeError(f"Remote cameras are due but their plugins did not fill them: {unserved}")

    @property
    def sensor_rerender_hook(self) -> Any:
        """Deprecated, removed after 2027-03-01: order against ``HookRef(TASK_SLOT, EpisodeStart.RERENDER_SENSORS)``.

        Resolves to the task's re-render step, which runs on ``EPISODE_START``, so ``before=`` it still orders a
        hook before the reset re-render; it is optional, so a simulator without a task orders nothing.
        """
        _warn_deprecated(
            "sim.sensor_rerender_hook",
            "order against HookRef(TASK_SLOT, EpisodeStart.RERENDER_SENSORS); removed after 2027-03-01",
        )
        return if_present(HookRef(TASK_SLOT, EpisodeStart.RERENDER_SENSORS))

    def raycast(
        self,
        origins: torch.Tensor,
        directions: torch.Tensor,
        *,
        max_distance: float,
        env_ids: EnvIds | None = None,
        targets: RaycastTargetsConfig | None = None,
    ) -> torch.Tensor:
        """Return distances to scene geometry in metres.

        Supply world-frame unit directions with shape ``[envs, rays, 3]`` and origins of
        the same shape or ``[envs, 1, 3]`` for a common origin per environment. Rows follow
        ``env_ids``, which contains unique environment IDs, or every environment in order
        when omitted. The result is float32 ``[envs, rays]`` on the simulator device.
        A miss or a hit beyond ``max_distance`` returns positive infinity.

        Use ``targets`` to select visible or collision geometry by name.
        When omitted, query all visible geometry.
        """
        raise NotImplementedError(f"{type(self).__name__} does not support on-demand ray queries.")

    def render_sensors(self, env_ids: torch.Tensor | None = None, num_renders: int | None = None) -> None:
        """Capture all due mounted sensors at control frequency into their cached buffers.

        Called once per control step from the task loop (after the physics substeps, before
        observations compute), honoring each sensor's ``update_decimation``. Consumers then do
        cheap cached reads through the camera/LiDAR accessors.

        Args:
            env_ids: Envs whose rows are written; ``None`` writes every env, and an empty tensor
                renders nothing.
            num_renders: Render every sensor now, drawing the scene this many times, without
                advancing update cadence; 0 renders nothing. ``None`` renders the sensors due
                this control step. Re-rendering envs whose state was written outside physics
                (resets, teleports) passes ``sim.num_rerenders_on_reset``; body poses must
                already reflect that state.
        """
        raise NotImplementedError("The 'render_sensors' method must be implemented in subclasses.")

    def get_camera_data(
        self,
        name: str,
        data_type: str = "rgb",
        env_ids: EnvIds | None = None,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        """Read a camera's most-recent output.

        Output format:

        - **Shape** ``[len(env_ids), H, W, C]``, environment axis FIRST.
        - **Layout** HWC, row-major: row 0 = TOP of the image, column 0 = LEFT.
        - **rgb**: ``torch.uint8`` in ``[0, 255]``, channel order **R, G, B** (C=3).
        - **depth**: ``torch.float32`` meters, distance-to-image-plane, C=1. No returns use the
          camera's ``depth_clipping_behavior``: ``+inf`` (``"none"``), ``far`` (``"max"``), or
          ``0.0`` (``"zero"``).
        - **device**: ``device`` if given, else ``self.sim_device``.
        - **Optical frame**: camera looks down its local ``-Z``, ``+Y`` up; the
          mount offset is applied in the mount-body frame.

        Parameters
        ----------
        name : str
            Sensor name (the ``CameraSensorConfig.name`` key).
        data_type : str, default="rgb"
            Modality to read: ``"rgb"`` or ``"depth"``. Must be in the camera's ``data_types``.
        env_ids : EnvIds | None, default=None
            Absolute environment indices into ``[0, num_envs)`` to return (every camera renders
            all envs, so these index the full buffer); ``None`` returns all environments.
        device : torch.device | str | None, default=None
            Where to return the tensor. ``None`` returns the camera's output itself (SimState
            ``camera/<name>/<data_type>``), rewritten in place every frame; clone a frame that must
            outlive the step. A device (even the sim device) returns a snapshot of the current frame
            there, cached per ``(data_type, device)`` until the next frame, so several consumers share
            one transfer and a snapshot never changes. Either is **read-only**.

        Raises
        ------
        NotImplementedError
            If no camera with this name has been created.
        """
        if not self.sensor_manager.has_camera(name):
            created = self.sensor_manager.camera_names
            raise NotImplementedError(f"{type(self).__name__} has no camera '{name}'. Created cameras: {created}.")
        record = self.sensor_manager.get(name)
        if data_type not in record.rendered:
            raise RuntimeError(
                f"Camera '{name}' has no '{data_type}' frame. Ensure '{data_type}' is in the camera's "
                f"data_types and render_sensors() has run. Rendered: {sorted(record.rendered)}."
            )
        buf = record.buffer_on(data_type, device)
        return buf if env_ids is None else buf[env_ids]

    def get_sensor_names(self) -> list[str]:
        """Names of all created sensors, or ``[]`` if none."""
        return self.sensor_manager.names

    def get_contact_data(
        self,
        name: str,
        data_type: str = "forces",
        env_ids: EnvIds | None = None,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        """Read a named contact sensor's latest force measurement.

        ``forces`` is float32 ``[N, S, 3]`` in world coordinates and Newtons.
        ``force_matrix`` is float32 ``[N, S, T, 3]``, with one column per counterpart group.
        An unfiltered sensor has one column named ``all``.
        S follows the configuration's source order. T follows its counterpart order.
        Forces act on the source bodies. Returned tensors are shared and read-only.
        Resets clear selected measurements until an update after a physics step.
        """
        if not self.sensor_manager.has_contact(name):
            raise NotImplementedError(
                f"{type(self).__name__} has no contact sensor '{name}'. "
                f"Created contact sensors: {self.sensor_manager.contact_names}."
            )
        record = self.sensor_manager.get_contact(name)
        if data_type not in record.buffers:
            raise ValueError(
                f"Contact sensor '{name}' has no '{data_type}' output. Available: {sorted(record.buffers)}."
            )
        buffer = record.buffer_on(data_type, device)
        return buffer if env_ids is None else buffer[env_ids]

    def get_lidar_data(
        self,
        name: str,
        data_type: str = "points",
        env_ids: EnvIds | None = None,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        """Read a LiDAR's latest ``points``, ``ranges``, or backend-provided auxiliary output.

        ``points`` is ``float32 [N, R, 3]`` in the sensor optical frame (``-Z`` forward,
        ``+Y`` up). ``ranges`` is ``float32 [N, R]`` in meters. No-return values follow the
        LiDAR's ``range_clipping_behavior``: the default ``"none"`` uses XYZ NaNs and ``+inf``;
        ``"max"`` uses the ray endpoint at ``far``; and ``"zero"`` uses the sensor origin. ``device``
        behaves as in :meth:`get_camera_data`: ``None`` returns the output itself (``lidar/<name>/<output>``),
        a device returns a per-frame snapshot.
        """
        if not self.sensor_manager.has_lidar(name):
            created = self.sensor_manager.lidar_names
            raise NotImplementedError(f"{type(self).__name__} has no LiDAR '{name}'. Created LiDARs: {created}.")
        record = self.sensor_manager.get_lidar(name)
        if data_type not in record.rendered:
            raise RuntimeError(
                f"LiDAR '{name}' has no '{data_type}' output. Ensure render_sensors() has run. "
                f"Rendered: {sorted(record.rendered)}."
            )
        buf = record.buffer_on(data_type, device)
        return buf if env_ids is None else buf[env_ids]

    # Explicit names-based methods
    def get_actor_states_by_names(self, names: ActorNames, env_ids: EnvIds) -> ActorStates:
        """Get actor states by actor names.

        Parameters
        ----------
        names : ActorNames
            Actor names to query (see ActorNames type)
        env_ids : EnvIds
            Environment IDs to query (see EnvIds type)

        Returns
        -------
        ActorStates
            Actor states for the specified actors and environments

        Examples
        --------
        >>> # Explicit names-based access
        >>> states = sim.get_actor_states_by_names(["obj0", "table"], env_ids)
        >>> positions = states[:, :3]      # Extract positions
        >>> quaternions = states[:, 3:7]   # Extract orientations (xyzw)
        >>> velocities = states[:, 7:]     # Extract velocities

        Notes
        -----
        - Returns current simulation states, not initial/default poses
        - State ordering matches ObjectRegistry index calculation
        - Environment origins are already applied in returned positions
        - Unified 13-vector layout ``[pos(3), quat_xyzw(4), lin_vel(3), ang_vel(3)]``. Both
          linear AND angular velocity are WORLD-frame and the quaternion is xyzw, for every
          backend. Backends whose native storage differs (e.g. MuJoCo's freejoint qvel keeps
          angular velocity body-local) convert at their own get/set boundary so callers see one
          consistent frame. ``set_actor_states`` accepts the same layout (inverse conversion).

        See Also
        --------
        get_actor_states_by_index : Performance-optimized version
        get_actor_initial_poses : Get default/initial poses for reset
        """
        indices: ActorIndices = self.get_actor_indices(names, env_ids)
        return self.get_actor_states_by_index(indices)

    def set_actor_states_by_names(
        self, names: ActorNames, env_ids: EnvIds, states: ActorStates, write_updates: bool = True
    ) -> None:
        """Set actor states by actor names.

        Parameters
        ----------
        names : ActorNames
            Actor names to update (see ActorNames type)
        env_ids : EnvIds
            Environment IDs to update (see EnvIds type)
        states : ActorStates
            New actor states (see ActorStates type)
        write_updates : bool
            Whether to sync changes immediately

        Examples
        --------
        >>> # Explicit names-based update
        >>> sim.set_actor_states_by_names(["obj0", "table"], env_ids, new_states)

        >>> # Reset objects to initial poses with zero velocity
        >>> objects = ["obj0", "table_pantene"]
        >>> env_ids = torch.tensor([0, 1, 2], device=device)
        >>> initial_poses = sim.get_actor_initial_poses(objects, env_ids)
        >>>
        >>> # Build full states: [num_objects * num_envs, 13]
        >>> new_states = torch.zeros(len(objects) * len(env_ids), 13, device=device)
        >>> new_states[:, :7] = initial_poses  # Position + quaternion
        >>> new_states[:, 7:] = 0.0           # Zero velocities
        >>>
        >>> sim.set_actor_states_by_names(objects, env_ids, new_states)

        Notes
        -----
        - Input poses are **WORLD-frame on every backend**: pass world coordinates directly, do
          NOT pre-add ``env_origins`` (and never branch on simulator type). A
          ``get_actor_initial_poses`` result feeds straight back in unchanged. Velocities are
          world-frame too (see :meth:`get_actor_states_by_names` for the 13-vector layout).
        - Need env-LOCAL coordinates? Convert at the call site (position columns only; quat and
          velocity are origin-invariant). For a name-major/env-minor tensor ``t`` over ``names`` x
          ``env_ids``: ``t[:, 0:3] -= self.env_origins[env_ids].repeat(len(names), 1)`` to go
          world->local, ``+=`` to go local->world. (No frame kwarg exists; poses are world-frame.)
        - IsaacSim: write_updates=False allows batching for performance
        - State ordering matches ObjectRegistry index calculation

        See Also
        --------
        set_actor_states_by_index : Performance-optimized version
        write_state_updates : Manual sync method for batched updates
        """
        indices: ActorIndices = self.get_actor_indices(names, env_ids)
        return self.set_actor_states_by_index(indices, states, write_updates)

    # Explicit indices-based methods (performance optimized)
    def get_actor_states_by_index(self, indices: ActorIndices) -> ActorStates:
        """Get actor states by pre-computed indices (performance optimized).

        Parameters
        ----------
        indices : ActorIndices
            Pre-computed actor indices (see ActorIndices type)

        Returns
        -------
        ActorStates
            Actor states matching the provided indices

        Examples
        --------
        >>> # Cache indices for repeated use
        >>> cached_indices = sim.get_actor_indices(["obj0", "table"], env_ids)
        >>>
        >>> # Fast repeated access
        >>> states = sim.get_actor_states_by_index(cached_indices)
        >>>
        >>> # Extract state components
        >>> positions = states[:, :3]      # Extract positions
        >>> quaternions = states[:, 3:7]   # Extract orientations (xyzw)
        >>> velocities = states[:, 7:]     # Extract velocities

        Notes
        -----
        - Performance-optimized method for hot paths
        - No name lookup overhead
        - Indices must be pre-computed using get_actor_indices()

        See Also
        --------
        get_actor_indices : Get indices from names
        get_actor_states_by_names : Names-based version

        Raises
        ------
        NotImplementedError
            If not implemented by subclass
        """
        raise NotImplementedError("Must be implemented in subclasses.")

    def set_actor_states_by_index(self, indices: ActorIndices, states: ActorStates, write_updates: bool = True) -> None:
        """Set actor states by pre-computed indices (performance optimized).

        Parameters
        ----------
        indices : ActorIndices
            Pre-computed actor indices (see ActorIndices type)
        states : ActorStates
            New actor states matching the provided indices
        write_updates : bool
            Whether to sync changes immediately

        Examples
        --------
        >>> # Cache indices for repeated use
        >>> cached_indices = sim.get_actor_indices(["obj0", "table"], env_ids)
        >>>
        >>> # Fast update using cached indices
        >>> sim.set_actor_states_by_index(cached_indices, new_states)

        >>> # Batch operations for performance
        >>> indices1 = sim.get_actor_indices(["obj0"], env_ids)
        >>> indices2 = sim.get_actor_indices(["table"], env_ids)
        >>>
        >>> sim.set_actor_states_by_index(indices1, states1, write_updates=False)
        >>> sim.set_actor_states_by_index(indices2, states2, write_updates=False)
        >>> sim.write_state_updates()  # Single batch sync

        Notes
        -----
        - Performance-optimized method for hot paths
        - No name lookup overhead
        - Indices must be pre-computed using get_actor_indices()
        - IsaacSim: write_updates=False allows batching for performance

        See Also
        --------
        get_actor_indices : Get indices from names
        set_actor_states_by_names : Names-based version
        write_state_updates : Manual sync method for batched updates

        Raises
        ------
        NotImplementedError
            If not implemented by subclass
        """
        raise NotImplementedError("Must be implemented in subclasses.")

    def get_actor_indices(self, names: str | list[str], env_ids: EnvIds | None = None) -> torch.Tensor:
        """Get actor indices by object name(s) for unified tensor access.

        Returns flat tensor indices that can be used to access object states in
        unified tensors like all_root_states. These indices account for the virtual
        address space layout and multi-environment setup.

        Parameters
        ----------
        names : Union[str, list[str]]
            Single object name or list of object names to get indices for.
            Examples: "obj0", ["obj0", "table_pantene", "robot"]
        env_ids : EnvIds | None, default=None
            Environment IDs to query (see EnvIds type). If None, returns poses for all environments.

        Returns
        -------
        torch.Tensor
            Flat tensor indices for accessing unified tensors, shape [num_objects * num_envs],
            dtype torch.long. Can be used directly with all_root_states[indices].

        Examples
        --------
        >>> # Always get indices dynamically - don't hardcode values
        >>> env_ids = torch.tensor([0, 1, 2], device=device)
        >>> indices = sim.get_actor_indices(["obj0", "table"], env_ids)
        >>> states = sim.all_root_states[indices]  # Direct tensor access

        >>> # Preferred: Use unified interface methods
        >>> states = sim.get_actor_states(["obj0", "table"], env_ids)

        Important Notes
        ---------------
        **Index Ordering**: All backends share one convention, **name-major, env-minor**:
        for ``get_actor_indices(names, env_ids)`` the result groups all of ``names[0]``'s
        envs first, then ``names[1]``'s, etc. (matches ``ObjectRegistry.get_initial_poses_batch``).
        ``get_actor_states`` / ``set_actor_states`` rely on this, so a caller pairing
        ``get_actor_initial_poses`` with ``set_actor_states`` must group both the same way.

        **Best Practices**:
        - **Always get indices dynamically** - never assume specific index values
        - Use unified interface methods (get_actor_states, set_actor_states) when possible
        - Don't hardcode index values in task/environment code
        - Cache indices if used repeatedly in performance-critical code

        **Virtual Address Space**:
        Objects are organized by environment rather than by type for performance:

        [robot_env0, obj0_env0, obj1_env0, # env 0 objects
         robot_env1, obj0_env1, obj1_env1, # env 1 objects
         robot_env2, obj0_env2, obj1_env2, # env 2 objects
         ...]

        See Also
        --------
        get_actor_states : Preferred method for getting object states
        set_actor_states : Preferred method for setting object states

        Raises
        ------
        NotImplementedError
            If not implemented by subclass
        """
        raise NotImplementedError("Must be implemented in subclasses.")

    def get_actor_initial_poses(self, names: list[str], env_ids: EnvIds | None = None) -> torch.Tensor:
        """Get the poses set during the initial scene setup and before play.

        Retrieves the default/starting poses for specified actors as configured
        in scene files or object configurations. These are the baseline poses used
        for resets and randomization, not the current simulation poses.

        Parameters
        ----------
        names : list[str]
            List of object names to get initial poses for.
            Examples: ["obj0", "table_pantene", "shelf"]
        env_ids : EnvIds | None, default=None
            Environment IDs to query (see EnvIds type). If None, applies to all environments.

        Returns
        -------
        torch.Tensor
            Initial poses with shape [len(names) * len(env_ids), 7], dtype torch.float32.
            Format: [x, y, z, qx, qy, qz, qw] where quaternion is in xyzw format.

        Examples
        --------
        >>> # Get initial poses for reset/randomization
        >>> env_ids = torch.tensor([0, 1], device=device)
        >>> initial_poses = sim.get_actor_initial_poses(["obj0", "table"], env_ids)
        >>> # Shape: [4, 7] for 2 objects x 2 environments

        >>> # Use for randomization
        >>> new_states = torch.zeros(len(env_ids) * len(objects), 13, device=device)
        >>> new_states[:, :7] = initial_poses  # Position + quaternion
        >>> new_states[:, 7:] = 0.0           # Zero velocities
        >>> # Apply random offsets...
        >>> sim.set_actor_states(objects, env_ids, new_states)

        >>> # Reset to exact initial configuration
        >>> objects = ["obj0", "table_pantene"]
        >>> env_ids = torch.tensor([0, 1, 2], device=device)
        >>> initial_poses = sim.get_actor_initial_poses(objects, env_ids)
        >>>
        >>> # Build full reset states
        >>> reset_states = torch.zeros(len(objects) * len(env_ids), 13, device=device)
        >>> reset_states[:, :7] = initial_poses  # Use exact initial poses
        >>> reset_states[:, 7:] = 0.0           # Zero velocities
        >>> sim.set_actor_states(objects, env_ids, reset_states)

        Notes
        -----
        Initial poses represent the "default" or "starting" configuration from:
        - Scene file object transforms
        - Individual object configuration positions
        - Robot initial state configuration

        These are NOT the current simulation poses - use get_actor_states() for current poses.

        Frame: the returned pose is **WORLD-frame (env_origins already applied) on every backend**,
        the same single convention as ``get_actor_states`` and ``set_actor_states``. Feed a
        ``get_actor_initial_poses`` result STRAIGHT into ``set_actor_states`` to reset (as the
        reset/jitter terms do); to place at a hand-built target, pass world coordinates directly.
        Never add ``env_origins`` yourself and never branch on simulator type.

        See Also
        --------
        get_actor_states : Get current simulation poses (always WORLD frame on every backend)
        set_actor_states : Set object states using these poses (same WORLD frame as here)

        Raises
        ------
        NotImplementedError
            If not implemented by subclass
        """
        raise NotImplementedError("Must be implemented in subclasses.")

    # ----- Deprecated: write state tensors in place and call forward_kinematics() instead -----

    _DOF_STATE_REMOVED = (
        "dof_state was removed: read and write sim.dof_pos and sim.dof_vel ([num_envs, num_dof]) in place, "
        "and call sim.forward_kinematics() where a write must apply before the next step"
    )

    @property
    def dof_state(self) -> torch.Tensor:
        raise AttributeError(self._DOF_STATE_REMOVED)

    @dof_state.setter
    def dof_state(self, value: torch.Tensor) -> None:
        raise AttributeError(self._DOF_STATE_REMOVED)

    def set_dof_state_tensor_robots(
        self, env_ids: torch.Tensor | None = None, dof_states: torch.Tensor | None = None
    ) -> None:
        """Deprecated: write ``dof_pos``/``dof_vel`` in place, then :meth:`forward_kinematics` if needed now.

        ``dof_states`` is ``[len(env_ids) or num_envs, num_dof, 2]`` or flattened ``[... * num_dof, 2]``.
        """
        _warn_deprecated("set_dof_state_tensor_robots", "write dof_pos/dof_vel in place")
        env_ids = self._deprecated_env_ids(env_ids)
        if dof_states is not None:
            rows = self._deprecated_rows(env_ids, dof_states.reshape(-1, self.num_dof, 2))
            self.dof_pos[env_ids] = rows[..., 0]
            self.dof_vel[env_ids] = rows[..., 1]
        self.forward_kinematics()

    def set_actor_root_state_tensor_robots(
        self, env_ids: torch.Tensor | None = None, root_states: torch.Tensor | None = None
    ) -> None:
        """Deprecated: write ``robot_root_states`` in place, then :meth:`forward_kinematics` if needed now."""
        _warn_deprecated("set_actor_root_state_tensor_robots", "write robot_root_states in place")
        env_ids = self._deprecated_env_ids(env_ids)
        if root_states is not None and root_states is not self.robot_root_states:
            self.robot_root_states[env_ids] = self._deprecated_rows(env_ids, root_states).clone()
        self.forward_kinematics()

    def set_dof_state_tensor(
        self, set_env_ids: torch.Tensor | None = None, dof_states: torch.Tensor | None = None
    ) -> None:
        """Deprecated alias of :meth:`set_dof_state_tensor_robots`."""
        self.set_dof_state_tensor_robots(set_env_ids, dof_states)

    def set_actor_root_state_tensor(self, set_env_ids: torch.Tensor | None, root_states: torch.Tensor | None) -> None:
        """Deprecated alias of :meth:`set_actor_root_state_tensor_robots` (robot rows only)."""
        if root_states is self.all_root_states:  # the unified view passed wholesale: robot rows only
            root_states = None
        self.set_actor_root_state_tensor_robots(set_env_ids, root_states)

    def refresh_sim_tensors(self) -> None:
        """Deprecated: state tensors are current at every read."""
        _warn_deprecated("refresh_sim_tensors", "drop the call; call forward_kinematics() to apply writes now")
        self.state.flush_writes()
        self.state.mark_stale((STATE, DERIVED))

    def _deprecated_env_ids(self, env_ids: torch.Tensor | None) -> torch.Tensor:
        if env_ids is None:
            return torch.arange(self.num_envs, device=self.sim_device)
        return torch.as_tensor(env_ids, device=self.sim_device, dtype=torch.long)

    def _deprecated_rows(self, env_ids: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
        """``states`` for ``env_ids``, given pre-sliced (one row per env id) or for every env."""
        if len(states) == len(env_ids):
            return states
        if len(states) == self.num_envs:
            return states[env_ids]
        raise ValueError(f"states has {len(states)} rows; expected {len(env_ids)} (pre-sliced) or {self.num_envs}")


def _warn_deprecated(name: str, instead: str) -> None:
    warnings.warn(f"{name} is deprecated and will be removed: {instead}.", FutureWarning, stacklevel=3)
