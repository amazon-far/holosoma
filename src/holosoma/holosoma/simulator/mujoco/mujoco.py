"""MuJoCo simulator implementation.

The simulator follows the BaseSimulator interface while providing MuJoCo-specific
implementations for terrain rendering, contact detection, and physics simulation, etc.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import cached_property, partial
from typing import Any, cast

import mujoco
import mujoco.viewer
import torch
from loguru import logger

from holosoma.config_types.full_sim import FullSimConfig
from holosoma.config_types.sensor import CameraSensorConfig, LidarSensorConfig
from holosoma.config_types.simulator import MujocoBackend
from holosoma.hooks import HookRegistry, Phase
from holosoma.managers.terrain.manager import TerrainManager
from holosoma.simulator.base_simulator.base_simulator import RIGID_BODY_STATE_FIELDS, BaseSimulator
from holosoma.simulator.base_simulator.state import DERIVED, STATE, Columns
from holosoma.simulator.mujoco import light_setup
from holosoma.simulator.mujoco.backends import WARP_AVAILABLE, ClassicBackend, IMujocoBackend, WarpBackend
from holosoma.simulator.mujoco.backends.base import apply_sensor_scene_flags, mj_to_holosoma_quat
from holosoma.simulator.mujoco.contact_setup import prepare_contact_targets
from holosoma.simulator.mujoco.fields import prepare_fields, prepare_manager_fields
from holosoma.simulator.mujoco.model_debug import print_mujoco_model_tree
from holosoma.simulator.mujoco.object_state_reader import ObjectReadPlan
from holosoma.simulator.mujoco.robot_addressing import (
    apply_dof_properties_from_config,
    apply_initial_joint_angles,
    build_joint_name_map,
    build_name_maps,
    convert_dof_motors_to_servos,
    dof_joint_ids,
    read_dof_limits,
    resolve_actor_addressing,
    resolve_dof_addresses,
    resolve_robot_body_ids,
    validate_dof_actuators,
    validate_dof_addressing,
)
from holosoma.simulator.mujoco.scene_manager import ActorSpecMeta, MujocoSceneManager
from holosoma.simulator.mujoco.sensor_setup import create_sensors, initialize_camera_mounts, render_sensors
from holosoma.simulator.mujoco.video_recorder import MuJoCoVideoRecorder
from holosoma.simulator.mujoco.viewer_input import ViewerInputController
from holosoma.simulator.shared.contact_substep import ContactSubstepRecorder
from holosoma.simulator.shared.external_wrench import WrenchTarget
from holosoma.simulator.shared.object_registry import ObjectType
from holosoma.simulator.shared.root_states import root_pose_changed
from holosoma.simulator.shared.root_states_view import UnifiedRootStatesView
from holosoma.simulator.shared.scene_types import EnvOriginsScene
from holosoma.simulator.shared.virtual_gantry import create_virtual_gantry
from holosoma.simulator.types import ActorIndices, ActorNames, ActorPoses, ActorStates, EnvIds
from holosoma.utils.adapters import mujoco_draw_adapter
from holosoma.utils.robot_names import configure_robot_names, validate_asset_names
from holosoma.utils.robot_properties import DofPropertySource, check_defaults_within_limits
from holosoma.utils.rotations import quat_rotate, quat_rotate_inverse


def _constant(value: Any) -> Any:
    return value


class MuJoCo(BaseSimulator):
    """MuJoCo physics simulator with terrain support.

    This class provides a MuJoCo-based physics simulator that provides compatibility with
    the holosoma simulator interface with unified state access and the shared terrain system.
    """

    def __init__(
        self, tyro_config: FullSimConfig, terrain_manager: TerrainManager, device: str, hooks: HookRegistry
    ) -> None:
        """Initialize MuJoCo simulator.

        Parameters
        ----------
        tyro_config : FullSimConfig
            Tyro configuration containing simulator, robot, and terrain settings.
        device : str
            Device type for simulation ('cpu' or 'cuda').

        Raises
        ------
        ValueError
            If robot configuration is missing from tyro_config.
        """
        simulator_config = tyro_config.simulator

        logger.info("=== MuJoCo Simulator Initialization Started ===")
        logger.info(f"Device: {device}")
        logger.info(f"Simulator config: {simulator_config}")

        super().__init__(tyro_config, terrain_manager, device, hooks)
        self.hooks.add(Phase.CLOSE, self._close_backend, name="mujoco.backend.close")
        self.hooks.add(Phase.CLOSE, self._close_viewer, name="mujoco.viewer.close")

        # Set robot config for consistency with Isaac simulators
        if not hasattr(tyro_config, "robot"):
            raise ValueError("Robot configuration is required but missing from tyro_config")

        # Store full config for backend access
        self.tyro_config = tyro_config
        self.device = device
        self.robot_config = tyro_config.robot

        # Save num_envs on init() rather than create_envs() so other modules can rely on it
        self.num_envs = self.training_config.num_envs

        # MuJoCo-specific attributes
        self.root_model: mujoco.MjModel | None = None
        self.root_data: mujoco.MjData | None = None

        # Physics backend (WarpBackend or ClassicBackend); assigned in load_assets.
        self.backend: IMujocoBackend

        # Name mapping for prefix handling, because the robot is placed at a named site within
        # Mujoco.
        self.clean_to_prefixed_names: dict[str, str] = {}  # "hip_joint" -> "robot_hip_joint"
        self.prefixed_to_clean_names: dict[str, str] = {}  # "robot_hip_joint" -> "hip_joint"

        # Minimal state tensors (placeholders)
        self.dof_pos = torch.zeros(0, device=device)
        self.dof_vel = torch.zeros(0, device=device)
        self.contact_forces = torch.zeros(0, device=device)

        # Viewer
        self.viewer: mujoco.viewer.Handle | None = None

        # World ID for multi-environment visualization (which environment to view).
        # Mutated by the viewer input controller; read by render() to pick which world to show.
        self.current_world_id: int = 0

        # Interactive-viewer keyboard/HUD handler; created in setup_viewer (headful only).
        self.viewer_input: ViewerInputController | None = None

        # Command system for keyboard/joystick controls
        # Initialize commands tensor using the flattened command format:
        #    [vx, vy, vz, yaw_rate, walk_stand, waist_yaw, ..., height, ...]
        # Shape: [num_envs, 9] for the canonical command structure
        self.commands: torch.Tensor | None = None  # Will be initialized in create_envs when num_envs is known

        logger.info("=== MuJoCo Simulator Initialization Completed ===")

    def _build_name_maps(self) -> None:
        """Build bidirectional name maps for clean <-> prefixed name translation.

        Creates mapping dictionaries to translate between clean names (used by holosoma)
        and prefixed names (used internally by MuJoCo) for the ROBOT's joints, bodies,
        and actuators.

        Robot elements are identified from the per-actor spec metadata captured at
        spawn (``scene_manager.robot_spec_meta``), NOT by ``name.startswith(prefix)``.
        """
        meta = self.scene_manager.robot_spec_meta
        assert meta is not None, "robot_spec_meta must be captured in scene_manager.add_robot"
        configure_robot_names(self, list(meta.dof_joint_names), list(meta.body_names), root_body=meta.root_body)
        self.joint_name_map = build_joint_name_map(meta, self.robot_config)
        self.body_name_map = {name: f"{meta.prefix}{name}" for name in self.body_names}
        self.clean_to_prefixed_names, self.prefixed_to_clean_names = build_name_maps(meta)

    def _get_clean_name(self, prefixed_name: str) -> str:
        """Get clean name from prefixed name using map lookup.

        Parameters
        ----------
        prefixed_name : str
            Prefixed name from MuJoCo.

        Returns
        -------
        str
            Clean name for holosoma use, or original name if not found.
        """
        return self.prefixed_to_clean_names.get(prefixed_name, prefixed_name)

    def set_headless(self, headless: bool) -> None:
        """Set headless mode for the simulator.

        Parameters
        ----------
        headless : bool
            Whether to run in headless mode (no visualization).
        """
        super().set_headless(headless)
        self.headless = headless

    def setup(self) -> None:
        """Initialize simulator parameters and environment."""
        self.sim_dt = 1.0 / self.simulator_config.sim.fps

    def setup_terrain(self) -> None:
        """Configure terrain - deferred until load_assets."""
        return

    def clear_lines(self) -> None:
        """Clear debug visualization lines."""
        mujoco_draw_adapter.clear_lines(self)

    def draw_sphere(
        self, pos: torch.Tensor, radius: float, color: torch.Tensor, env_id: int, pos_id: int | None = None
    ) -> None:
        """Draw a debug sphere at the specified position.

        Parameters
        ----------
        pos : torch.Tensor
            Position of the sphere.
        radius : float
            Radius of the sphere.
        color : torch.Tensor
            Color of the sphere.
        env_id : int
            Environment ID.
        pos_id : Optional[int]
            Position ID for the sphere.
        """
        mujoco_draw_adapter.draw_sphere(self, pos, radius, color, env_id, pos_id=pos_id)

    def draw_line(self, start_point: torch.Tensor, end_point: torch.Tensor, color: torch.Tensor, env_id: int) -> None:
        """Draw a debug line between two points.

        Parameters
        ----------
        start_point : torch.Tensor
            Starting point of the line.
        end_point : torch.Tensor
            Ending point of the line.
        color : torch.Tensor
            Color of the line.
        env_id : int
            Environment ID.
        """
        mujoco_draw_adapter.draw_line(self, start_point, end_point, color, env_id)

    def get_supported_scene_formats(self) -> list[str]:
        """See base class.

        MuJoCo-specific notes:
        - Supports XML / MCJF as the preferred format.
        - Also supports URDF, but MuJoCo parsing of URDF is less rich than the native xml/mcjf

        Returns
        -------
        List[str]
            ["xml", "urdf"]
        """
        return ["xml", "urdf"]

    def get_mujoco_backend_type(self) -> MujocoBackend:
        """Which MuJoCo physics backend this sim uses: ``MujocoBackend.WARP`` (GPU, multi-env)
        or ``MujocoBackend.CLASSIC`` (CPU, single-env).

        Parity with ``get_simulator_type()``, which returns ``MUJOCO`` for both backends and so
        can't make this distinction.
        """
        return self.simulator_config.mujoco_backend

    def load_assets(self) -> None:
        """Load assets using compositional MjSpec approach.

        Creates the scene manager, sets up the scene components (terrain, lighting,
        materials, robot), compiles the final model, and initializes robot properties
        and joint addressing for simulation.
        """
        logger.info("=== Loading assets ===")

        # Create scene manager
        self.scene_manager = MujocoSceneManager(self.simulator_config)
        self._setup_scene()

        # Compile once at the end
        self.root_model = self.scene_manager.compile()
        self.root_data = mujoco.MjData(self.root_model)

        self.root_model.opt.timestep = self.sim_dt

        # Resolve per-actor freejoint addressing (depends only on the compiled model + scene config).
        # Runs before backend creation so the WarpBackend's put_model sees the final model.
        self._set_object_addressing()

        # Apply configured position and effort limits, armature, and friction before backend creation.
        meta = self.scene_manager.robot_spec_meta
        assert meta is not None, "robot_spec_meta must be captured in scene_manager.add_robot"
        apply_dof_properties_from_config(self.root_model, meta, self.robot_config)
        self.dof_joint_ids = dof_joint_ids(
            self.root_model, self.dof_names, build_joint_name_map(meta, self.robot_config)
        )
        self._check_defaults_within_limits(self.robot_config, self.dof_joint_ids)
        self._set_articulated_object_joints()
        if self.robot_config.dof_armature is not None or any(
            obj.dof_armature is not None for obj in self.scene_config.articulated_objects.values()
        ):
            # Armature changes the reference inertia and constraint weights. Rebuild these
            # constants before either backend uses them or Warp copies the model to the GPU.
            mujoco.mj_setConst(self.root_model, self.root_data)
        # One pure torque motor per DOF, resolved by name; joint_drive then turns them into its servos.
        self.dof_actuator_ids = validate_dof_actuators(
            self.root_model, meta, self.dof_names, build_joint_name_map(meta, self.robot_config)
        )
        if self.joint_drive is not None:
            convert_dof_motors_to_servos(self.root_model, self.dof_names, self.dof_actuator_ids, self.joint_drive)

        # Avoid solving contacts at asset-default poses during startup.
        self._set_robot_initial_state()
        self._set_object_initial_states()

        # Backend selection based on configuration
        if self.simulator_config.mujoco_backend == MujocoBackend.WARP:
            if not WARP_AVAILABLE:
                raise RuntimeError(
                    "WarpBackend requested (mujoco_backend='warp') but dependencies not available.\n\n"
                    "To enable GPU acceleration, reinstall with warp support:\n"
                    "  bash scripts/setup_mujoco.sh\n\n"
                    "Or install dependencies manually:\n"
                    "  pip install warp-lang mujoco-warp\n\n"
                    "System requirements: CUDA-capable GPU required"
                )
            logger.info("Initializing WarpBackend (GPU multi-environment)")
            self.backend = WarpBackend(self.root_model, self.root_data, self.tyro_config, self.device)
            # Sync CPU initial state (set by _set_initial_joint_angles) to GPU
            self.backend.initialize_state(self.root_model, self.root_data)
        else:
            logger.info("Initializing ClassicBackend (CPU single-environment)")
            self.backend = ClassicBackend(self.root_model, self.root_data, self.tyro_config, self.device)

        # Setup robot indexes, etc
        self._set_robot_properties()
        self._set_robot_joint_addressing()
        self._set_initial_joint_angles()

        # Initialize virtual gantry after the robot using config
        gantry_cfg = self.simulator_config.virtual_gantry
        self.virtual_gantry = create_virtual_gantry(
            sim=self,
            enable=gantry_cfg.enabled,
            attachment_body_names=gantry_cfg.attachment_body_names,
            cfg=gantry_cfg,
        )
        self.virtual_gantry.register_hooks(self.hooks)

        # Initialize bridge system using base class helper
        self._init_bridge()

        # Register sensors after native body and geometry indices are available.
        self._create_sensors()

        if self.video_config.enabled:
            self.video_recorder = MuJoCoVideoRecorder(self.video_config, self)
            self.video_recorder.register_hooks(self.hooks)
            self.video_recorder.setup_recording()

        # For debugging
        self.print_mujoco_model_tree()

        logger.info(f"Assets loaded - num_dof: {self.num_dof}, num_bodies: {self.num_bodies}")
        logger.info(f"DOF names: {self.dof_names}")
        logger.info(f"Body names: {self.body_names}")

    def _setup_scene(self) -> None:
        """Setup scene by composing terrain, lighting, materials, and robot components.

        Follows a specific composition order: terrain first (if not 'none' or 'fake'),
        then lighting and materials, and finally the robot. This ensures proper
        collision configuration and scene element integration.
        """
        terrain_state = self.terrain_manager.get_state("locomotion_terrain")
        if terrain_state.mesh_type not in ["none", "fake"]:
            # For now, use mesh type to decide whether to programmatically
            # setup scene, terrain, etc. Cannot use "none" since env code relies on none
            # to literally mean none, so we use "fake"
            # This also means robot self_collisions are ignored because we're not in control
            # of the terrain/floor/ground, etc. In this case, the robot MJCF XML needs to handle
            # for collisions (or not).
            self.scene_manager.add_terrain(terrain_state, self.training_config.num_envs)
            self.scene_manager.apply_render()
            light_setup.build_lights(self.scene_manager.world_spec, self.scene_config.lights)
            self.scene_manager.add_materials()

        # Always add robot after terrain, in case it references ground/floor, etc for contacts
        self.scene_manager.add_robot(
            terrain_state, self.robot_config, xml_filter=self.simulator_config.robot_mjcf_filter
        )

        # Add standalone rigid and articulated objects from the scene config.
        supported_formats = self.get_supported_scene_formats()
        for name, obj in self.scene_config.standalone_objects.items():
            self.scene_manager.add_object(
                name,
                obj,
                supported_formats,
                xml_filter=self.simulator_config.robot_mjcf_filter,
                scene_asset_root=self.scene_config.asset_root,
            )

        # Add multi-body scene files (1->N): each file expands to N free/static bodies.
        for scene_file_name, scene_file in self.scene_config.scene_files.items():
            self.scene_manager.add_scene_file(
                scene_file_name,
                scene_file,
                supported_formats,
                xml_filter=self.simulator_config.robot_mjcf_filter,
                scene_asset_root=self.scene_config.asset_root,
            )

        # Add native camera/site elements after all mount bodies exist but before compile.
        cameras = {
            name: config for name, config in self.sensor_config.items() if isinstance(config, CameraSensorConfig)
        }
        lidars = {name: config for name, config in self.sensor_config.items() if isinstance(config, LidarSensorConfig)}
        self.scene_manager.add_cameras(cameras)
        self.scene_manager.add_lidar_sites(lidars)
        self.contact_target_map = prepare_contact_targets(self.scene_manager, self.sensor_config)

    def _set_robot_properties(self) -> None:
        """Set robot properties including DOF names, body names, and index mappings.

        Robot elements (DOF joints, bodies) are identified from the per-actor spec
        metadata captured at spawn (``scene_manager.robot_spec_meta``), which holds
        exactly the robot's own named elements.

        ``body_names`` is the holosoma-facing, 0-based robot-body list (world body and
        all non-robot bodies excluded). ``body_ids`` is the matching list of raw
        MuJoCo body ids, used to gather robot rows out of the full, ``model.nbody``-wide
        physics tensors (xpos/cfrc/...), so physics-tensor width stays independent of
        ``num_bodies``.
        """
        assert self.root_model
        meta = self.scene_manager.robot_spec_meta
        assert meta is not None, "robot_spec_meta must be captured in scene_manager.add_robot"

        # Build clean<->prefixed name maps from the recorded robot elements first.
        self._build_name_maps()

        # Map each robot body (by prefixed name) to its compiled MuJoCo body id,
        # in body_names order. This is the cross-backend ``body_ids`` mapping
        # (body_ids[holosoma_idx] -> backend body id; mirrors IsaacSim) used to
        # map a 0-based body_names index to the full-model xfrc/applied_forces layout
        # (e.g. virtual gantry). The tensor form gathers robot rows out of the
        # full-model physics tensors.
        self.body_ids = resolve_robot_body_ids(self.root_model, self.body_names, self.clean_to_prefixed_names)
        self._body_ids_t = torch.tensor(self.body_ids, dtype=torch.long, device=self.sim_device)
        # One extraction serves the robot's links and then each articulated object's, in that order.
        self.backend.configure_rigid_body_refresh(
            [*self.body_ids, *(i for ids in self.object_body_ids.values() for i in ids)]
        )

        logger.info(f"Total joints: {self.root_model.njnt}, Robot DOFs: {self.num_dof}")
        logger.info(f"DOF names: {self.dof_names}")
        logger.info(f"Body names: {self.body_names}")
        logger.info(f"Robot body ids (mujoco): {self.body_ids}")

    def _set_robot_joint_addressing(self) -> None:
        """Store qpos/qvel addresses for the robot's actuated DOF joints.

        Root (freejoint) addressing is handled uniformly for all actors in
        _set_object_addressing; this covers only the robot-specific DOF joints.

        Then enforces the distinct DOF qpos/qvel addresses the state views rely on. The DOF actuators,
        ``dof_actuator_ids`` (the ctrl columns ``apply_torques_at_dof`` and ``apply_position_targets_at_dof``
        write), were resolved in ``load_assets``; see ``robot_addressing``.
        """
        logger.info("=== Setting up robot DOF joint addressing ===")
        assert self.root_model
        self.dof_qpos_addrs, self.dof_qvel_addrs = resolve_dof_addresses(
            self.root_model, self.dof_names, self.joint_name_map
        )
        validate_dof_addressing(self.dof_qpos_addrs, self.dof_qvel_addrs)
        self._dof_actuator_ids = self.dof_actuator_ids
        self._dof_actuator_ids_t = torch.tensor(self._dof_actuator_ids, dtype=torch.long, device=self.sim_device)
        logger.info("=== Robot joint addressing setup completed ===")

    @property
    def scene_file_static_names(self) -> set[str]:
        """Names of scene-file (1->N) bodies the file marked static. Derived from
        ``scene_manager.scene_file_bodies``. This exposes just the static-classification
        view that every backend shares."""
        return {name for name, (_root, is_static) in self.scene_manager.scene_file_bodies.items() if is_static}

    def _set_object_addressing(self) -> None:
        """Build per-actor addressing for the unified get/set_actor_states path.

        Free actors (robot + free rigid bodies) get ``object_addrs[name] =
        {qpos_addr, qvel_addr}``, the freejoint's 7-dof pose / 6-dof velocity slices.
        Static (fixed, jointless) objects have no qpos slice, so they get
        ``static_object_body_ids[name] = body_id`` and their pose is read from xpos.

        Each actor is resolved by its exact root-body name (not prefix-startswith,
        which collides for prefixes like "a_" vs "a_b_").
        """
        assert self.root_model
        # Static (SCENE) actors: standalone ``fixed`` objects + scene-file bodies the file
        # marked static. Free/static must be decided the same way as in every backend.
        static_names = self.scene_config.static_object_names(self.scene_file_static_names)
        # A fixed-base robot is welded like a static object: no freejoint, pose read from xpos.
        # Config-side twin of the registry's is_static flag (addressing runs before registration).
        if self.robot_config.asset.fix_base_link:
            static_names |= {"robot"}
        self.object_addrs, self.static_object_body_ids = resolve_actor_addressing(
            self.root_model, self.scene_manager, static_names
        )

        # Raw MuJoCo body id of each OBJECT actor's root body, for external-force application
        # (xfrc_applied is full-model-width, indexed by raw body id; robot bodies are addressed
        # separately via self.body_ids).
        object_roots = {
            **self.scene_manager.rigid_object_root_bodies,
            **{name: root for name, (root, _is_static) in self.scene_manager.scene_file_bodies.items()},
        }
        self._object_root_body_ids: dict[str, int] = {}
        for name, root_body in object_roots.items():
            obj_body_id = mujoco.mj_name2id(self.root_model, mujoco.mjtObj.mjOBJ_BODY, root_body)
            if obj_body_id == -1:
                raise ValueError(f"Root body '{root_body}' for actor '{name}' not found in model.")
            self._object_root_body_ids[name] = obj_body_id

    def _set_articulated_object_joints(self) -> None:
        """Address and configure each articulated object's joints.

        Resolves their qpos/qvel addresses, applies the configured joint properties, checks the default positions
        against the joint limits and rests every spring at the default position.
        """
        assert self.root_model
        self.object_dof_addrs: dict[str, tuple[list[int], list[int]]] = {}
        self._object_actuator_ids: dict[str, tuple[list[int], torch.Tensor]] = {}
        self.object_body_ids: dict[str, list[int]] = {}
        self._object_model_joint_ids: dict[str, list[int]] = {}
        self._object_dof_limit_properties: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        for name, obj in self.scene_config.articulated_objects.items():
            meta = self.scene_manager.articulated_object_meta[name]
            joint_map = build_joint_name_map(meta, obj)
            labels = {"label": f"articulated_objects[{name!r}]", "defaults_field": "default_joint_positions"}
            qpos_addrs, qvel_addrs = resolve_dof_addresses(self.root_model, obj.dof_names, joint_map)
            validate_dof_addressing(qpos_addrs, qvel_addrs)
            apply_dof_properties_from_config(self.root_model, meta, obj, **labels)
            joint_ids = dof_joint_ids(self.root_model, obj.dof_names, joint_map)
            self._check_defaults_within_limits(obj, joint_ids, **labels)
            # Every joint's spring, configured or authored, rests at the default position, as Isaac Sim's drives do.
            self.root_model.qpos_spring[qpos_addrs] = list(obj.default_dof_positions().values())
            self._object_model_joint_ids[name] = joint_ids
            self.object_dof_addrs[name] = (qpos_addrs, qvel_addrs)
            validate_asset_names(obj.body_names, meta.body_names, kind="body")
            self.object_body_ids[name] = resolve_robot_body_ids(
                self.root_model, obj.body_names, build_name_maps(meta)[0]
            )
            actuator_ids = validate_dof_actuators(self.root_model, meta, obj.dof_names, joint_map)
            self._object_actuator_ids[name] = (
                actuator_ids,
                torch.tensor(actuator_ids, dtype=torch.long, device=self.sim_device),
            )

    def _check_defaults_within_limits(
        self,
        config: DofPropertySource,
        joint_ids: list[int],
        *,
        label: str = "RobotConfig",
        defaults_field: str = "init_state.default_joint_positions",
    ) -> None:
        """Reject ``config``'s default positions outside the compiled joint limits of ``joint_ids`` (its DOF order)."""
        assert self.root_model
        model = self.root_model
        limits = {
            dof: (float(model.jnt_range[j, 0]), float(model.jnt_range[j, 1]))
            for dof, j in zip(config.dof_names, joint_ids, strict=True)
            if model.jnt_limited[j]
        }
        check_defaults_within_limits(config.default_dof_positions(), limits, label=label, defaults_field=defaults_field)

    def _collect_spawned_actors(
        self,
    ) -> tuple[torch.Tensor, list[tuple[str, bool, torch.Tensor, torch.Tensor | None]]]:
        """MuJoCo stores WORLD poses. Every actor, the robot included, is described at its
        per-env world pose with env_origins added (the uniform get_actor_initial_poses frame);
        prepare_sim places each scene object from that pose via its own mechanism (free:
        freejoint qpos; static: model body_pos, since a welded body has no qpos), while the
        robot is placed by the task layer at reset. A scene-file body's composed in-file pose
        already lives in the compiled model. Velocity is None for fixed/scene-file bodies.
        """
        robot_pose = self._object_pose(
            self.robot_config.init_state.position, self.robot_config.init_state.orientation, add_origins=True, wxyz=True
        )

        items = [
            (
                name,
                obj.fixed,
                self._object_pose(obj.position, obj.orientation, add_origins=True, wxyz=True),
                self._object_velocity(obj.linear_velocity, obj.angular_velocity),
            )
            for name, obj in self.scene_config.standalone_objects.items()
        ]
        for actor_name, (_root, is_static) in self.scene_manager.scene_file_bodies.items():
            pos, quat_wxyz = self._scene_file_body_world_pose(actor_name, is_static)
            items.append((actor_name, is_static, self._object_pose(pos, quat_wxyz, add_origins=True, wxyz=True), None))

        return robot_pose, items

    def _scene_file_body_world_pose(self, actor_name: str, is_static: bool) -> tuple[list[float], list[float]]:
        """Composed world pose (pos[3], quat wxyz[4]) of a scene-file body from the model.

        The file was attached at its configured world pose, so MjSpec already composed
        that with the body's authored relative pose. A free body's composed pose is its
        freejoint qpos0 (wxyz); a static body's is its post-forward xpos/xquat (wxyz).
        """
        assert self.root_model and self.root_data
        if is_static:
            if isinstance(self.backend, ClassicBackend):
                self.backend.invalidate_contact_forces()
            mujoco.mj_forward(self.root_model, self.root_data)
            body_id = self.static_object_body_ids[actor_name]
            return list(self.root_data.xpos[body_id]), list(self.root_data.xquat[body_id])
        qpos_addr = self.object_addrs[actor_name]["qpos_addr"]
        qpos0 = self.root_model.qpos0
        return list(qpos0[qpos_addr : qpos_addr + 3]), list(qpos0[qpos_addr + 3 : qpos_addr + 7])

    def _object_pose(
        self,
        position: Sequence[float],
        orientation: Sequence[float],
        add_origins: bool,
        wxyz: bool = False,
    ) -> torch.Tensor:
        """Build a [num_envs, 7] world pose (xyzw quat) from a config position/orientation."""
        poses = torch.zeros(self.num_envs, 7, device=self.sim_device)
        poses[:, :3] = torch.tensor(position, device=self.sim_device)
        if add_origins:
            poses[:, :3] += self.env_origins
        if wxyz:
            w, x, y, z = orientation
            poses[:, 3:7] = torch.tensor([x, y, z, w], device=self.sim_device)  # wxyz -> xyzw
        else:
            poses[:, 3:7] = torch.tensor(orientation, device=self.sim_device)  # already xyzw
        return poses

    def _object_velocity(self, linear_velocity: Sequence[float], angular_velocity: Sequence[float]) -> torch.Tensor:
        """Build a [num_envs, 6] world-frame initial velocity [vx,vy,vz,wx,wy,wz] from config."""
        vel = torch.tensor([*linear_velocity, *angular_velocity], device=self.sim_device, dtype=torch.float32)
        return vel.unsqueeze(0).expand(self.num_envs, 6)

    def _set_object_initial_states(self) -> None:
        """Write each standalone object's initial state into qpos.

        A free object's root pose goes into its freejoint qpos, and an articulated object's default joint
        positions into its joint qpos.

        Mirrors _set_robot_initial_state: the freejoint qpos is the absolute world pose,
        written here after compile + addressing. Initial velocities are applied in prepare_sim.
        Requires object_addrs and object_dof_addrs (call after _set_object_addressing).
        """
        assert self.root_data
        for name, obj in self.scene_config.standalone_objects.items():
            if obj.fixed:
                continue  # static body: no freejoint qpos slice; pose fixed at spawn frame
            qpos_addr = self.object_addrs[name]["qpos_addr"]
            w, x, y, z = obj.orientation  # config is wxyz; MuJoCo qpos quat is wxyz too
            self.root_data.qpos[qpos_addr : qpos_addr + 3] = obj.position
            self.root_data.qpos[qpos_addr + 3 : qpos_addr + 7] = [w, x, y, z]
        for name, articulated in self.scene_config.articulated_objects.items():
            qpos_addrs, _qvel_addrs = self.object_dof_addrs[name]
            self.root_data.qpos[qpos_addrs] = list(articulated.default_dof_positions().values())

    def _set_initial_joint_angles(self) -> None:
        """Set initial joint angles from robot configuration.

        Applies the default joint positions specified in the robot configuration
        to the MuJoCo model's initial state, then performs forward kinematics
        to update body positions.
        """
        assert self.root_model
        assert self.root_data
        apply_initial_joint_angles(
            self.root_model,
            self.root_data,
            self.robot_config.default_dof_positions(),
            self.joint_name_map,
        )

    def create_envs(  # type: ignore[override]
        self, num_envs: int, env_origins: torch.Tensor, base_init_state: torch.Tensor
    ) -> None:
        """Create environments - enhanced implementation with robot support.

        Parameters
        ----------
        num_envs : int
            Number of environments to create (currently limited to 1).
        env_origins : torch.Tensor
            Environment origin positions.
        base_init_state : dict[str, Any]
            Initial state configuration for the base.

        Raises
        ------
        ValueError
            If num_envs > 1 (multiple environments not yet supported).
        """
        if num_envs > 1 and self.simulator_config.mujoco_backend != MujocoBackend.WARP:
            raise ValueError(
                f"MuJoCo ClassicBackend only supports single environment, got {num_envs}. "
                f"Use --simulator.config.mujoco-backend=warp for multi-environment support."
            )

        self.num_envs = num_envs
        self.env_origins = env_origins
        self.base_init_state = base_init_state

        # Create Scene following SceneInterface protocol
        self.scene = EnvOriginsScene(self.env_origins, self.sim_device)

        # Use the same mount frame at setup and runtime, including fused parents and world mounts
        # in a single environment with a nonzero origin.
        initialize_camera_mounts(self)

        # Initialize contact forces tensor with correct shape [num_envs, num_bodies, 3]
        # This matches the interface expected by holosoma (IsaacSim pattern)
        self.contact_forces = torch.zeros(self.num_envs, self.num_bodies, 3, device=self.sim_device)

        self.contact_recorder = ContactSubstepRecorder(
            self.hooks,
            lambda: self.contact_forces,
            self.num_envs,
            self.simulator_config.sim.control_decimation_steps,
            self.num_bodies,
            self.sim_device,
        )

        # Initialize command system (Phase 1)
        # Command tensor format: [vx, vy, vz, yaw_rate, walk_stand, waist_yaw, ..., height, ...]
        self.commands = torch.zeros(self.num_envs, 9, device=self.sim_device, dtype=torch.float32)
        logger.info(f"Initialized command system with shape: {self.commands.shape}")

    def match_env_origins(self, origins: torch.Tensor) -> None:
        """Adopt the source's environment ``origins``, so world-mounted sensors render where it simulated them."""
        if origins.shape != self.env_origins.shape or torch.equal(origins.to(self.env_origins), self.env_origins):
            return
        self.env_origins = origins.to(self.env_origins).clone()
        self.scene = EnvOriginsScene(self.env_origins, self.sim_device)
        initialize_camera_mounts(self)

    def _set_robot_initial_state(self) -> None:
        """Set complete initial robot state (position, orientation, velocities).

        Applies the robot's initial state configuration to the MuJoCo model,
        including root body position, orientation, and velocities.
        """
        assert self.root_data
        assert self.robot_config  # type: ignore[truthy-bool]

        if self.robot_config.asset.fix_base_link:
            # Fixed base: no freejoint qpos/qvel. The pose is baked into the attach frame and the
            # per-env spread in prepare_sim places it via set_static_body_world_pose.
            return

        # Set complete initial robot state (position, orientation, velocities)
        init_state = self.robot_config.init_state
        initial_pos = init_state.position
        initial_lin_vel = init_state.lin_vel
        initial_ang_vel = init_state.ang_vel
        # RobotInitState.orientation is [w,x,y,z], MuJoCo's qpos quaternion convention.
        initial_rot_mj = list(init_state.orientation)

        # Robot freejoint qpos/qvel slice (single source of truth: object_addrs)
        qpos_addr = self.object_addrs["robot"]["qpos_addr"]
        qvel_addr = self.object_addrs["robot"]["qvel_addr"]

        # Set position: [x, y, z, qw, qx, qy, qz] (7 elements)
        self.root_data.qpos[qpos_addr : qpos_addr + 3] = initial_pos
        self.root_data.qpos[qpos_addr + 3 : qpos_addr + 7] = initial_rot_mj

        # Set velocity: [vx, vy, vz, wx, wy, wz] (6 elements)
        self.root_data.qvel[qvel_addr : qvel_addr + 3] = initial_lin_vel
        self.root_data.qvel[qvel_addr + 3 : qvel_addr + 6] = initial_ang_vel

    def prepare_sim(self) -> None:
        """Prepare simulation - enhanced implementation with ObjectRegistry integration.

        Resets simulation data, sets initial robot state, configures the object registry,
        and creates tensor views for efficient state access during simulation.
        """
        if isinstance(self.backend, ClassicBackend):
            self.backend.invalidate_contact_forces()
        # Reset simulation data
        assert self.root_data
        mujoco.mj_resetData(self.root_model, self.root_data)

        self._set_robot_initial_state()
        self._set_object_initial_states()

        # Robot + individual free bodies (objects already attached in load_assets, so the
        # spawn hook is a no-op; this only does the registry bookkeeping + poses).
        self._register_scene_assets()

        # Unified all-actors view; indexing routes through get/set_actor_states_by_index,
        # which resolve each actor's freejoint slice (or static-body kinematics). MuJoCo has
        # no contiguous all-actors root tensor.
        self.all_root_states = UnifiedRootStatesView(self)

        # Create unified applied forces accessor for external force application (e.g., virtual gantry)
        self.applied_forces = self.backend.get_applied_forces_view()

        # The mj_resetData above zeroed the derived fields (xpos/xquat/cvel), and the
        # initial state was written only into qpos. Run a forward so get_actor_states
        # and the rigid-body views reflect the initial qpos before the first step.
        assert self.root_data
        mujoco.mj_forward(self.root_model, self.root_data)

        # WarpBackend.initialize_state (the only CPU->GPU sync) runs in load_assets,
        # before the initial pose / joint-angle qpos writes that happen here. Re-sync
        # the CPU state to the GPU so every env starts from the configured initial
        # state rather than the MJCF qpos0 defaults still on the GPU.
        if isinstance(self.backend, WarpBackend):
            self.backend.initialize_state(self.root_model, self.root_data)

        # initialize_state tiles one CPU qpos/model across all envs, so every env's objects sit
        # at the SAME world point. Spread each object to its env origin per its registered
        # per-env pose: free bodies via their freejoint qpos (set_actor_state), static (welded,
        # no qpos) bodies via their model body_pos (set_static_body_world_pose): the two
        # complementary placement paths, both keyed off get_actor_initial_poses.
        env_ids = torch.arange(self.num_envs, device=self.sim_device)

        free_names = self.object_registry.get_names_by_type(ObjectType.INDIVIDUAL)
        if free_names:
            poses = self.get_actor_initial_poses(free_names, env_ids)  # [n*num_envs, 7]
            vels = self.get_actor_initial_velocities(free_names, env_ids)  # [n*num_envs, 6]
            self.set_actor_states(free_names, env_ids, torch.cat([poses, vels], dim=1))

        static_names = [
            n for n in self.object_registry.get_names_by_type(ObjectType.SCENE) if n in self.static_object_body_ids
        ]
        if static_names:
            body_ids = [self.static_object_body_ids[n] for n in static_names]
            # [num_envs, n_static, 3] world positions (env origins already applied at registration).
            positions = (
                self.get_actor_initial_poses(static_names, env_ids)[:, :3]
                .view(len(static_names), self.num_envs, 3)
                .transpose(0, 1)
            )
            self.backend.set_static_body_world_pose(body_ids, positions)  # position-only at spawn

        if self.robot_config.asset.fix_base_link:
            poses = self.get_actor_initial_poses(["robot"], env_ids).view(self.num_envs, 1, 7)
            self.backend.set_static_body_world_pose(
                [self.static_object_body_ids["robot"]], poses[..., :3], poses[..., 3:7]
            )
        self._register_state()

    def prepare_randomization_fields(self, field_names: list[str]) -> None:
        """Prepare model fields for per-environment randomization.

        Delegates to field_preparation.prepare_fields().

        Parameters
        ----------
        field_names : list[str]
            List of MuJoCo field names to expand for per-environment use.
        """
        prepare_fields(self, field_names)

    def prepare_manager_fields(self, **managers: Any) -> None:
        """Scan managers for field requirements and prepare them.

        Delegates to field_preparation.prepare_manager_fields().

        Parameters
        ----------
        **managers : Any
            Manager instances to scan for field requirements.
        """
        prepare_manager_fields(self, **managers)

    def _mj_arrays(self) -> tuple[Any, Any, Any]:
        """``(qpos, qvel, qacc)`` as ``[num_envs, n]`` tensors: Warp's live GPU views, or classic's CPU data."""
        if isinstance(self.backend, WarpBackend):
            return self.backend.qpos_t, self.backend.qvel_t, self.backend.qacc_t
        assert self.root_data
        data = self.root_data
        return (
            lambda: torch.from_numpy(data.qpos)[None],
            lambda: torch.from_numpy(data.qvel)[None],
            lambda: torch.from_numpy(data.qacc)[None],
        )

    def _register_state(self) -> None:
        """Register the robot state tensors as lazy reads of the MuJoCo data."""
        n, b, device = self.num_envs, self.num_bodies, self.sim_device
        qpos, qvel, qacc = self._mj_arrays()
        state = self.state
        state.device = device

        def current(source: Any) -> torch.Tensor:
            return source if isinstance(source, torch.Tensor) else source()

        def write_columns(source: Any, ids: list[int]) -> Any:
            ids_t = torch.as_tensor(ids, dtype=torch.long, device=current(source).device)

            def write(rows: torch.Tensor, out: torch.Tensor) -> None:
                target = current(source)  # classic: a view of the MjData array
                target_rows = rows.to(target.device)
                target[target_rows.unsqueeze(1), ids_t.unsqueeze(0)] = out[rows].to(target)

            return write

        joint_fields = [("dof_pos", qpos, self.dof_qpos_addrs), ("dof_vel", qvel, self.dof_qvel_addrs)]
        for obj_name, (obj_qpos_addrs, obj_qvel_addrs) in self.object_dof_addrs.items():
            joint_fields += [
                (f"object_dof_pos/{obj_name}", qpos, obj_qpos_addrs),
                (f"object_dof_vel/{obj_name}", qvel, obj_qvel_addrs),
            ]
        for name, source, ids in joint_fields:
            state.register(
                name,
                Columns(source, ids),
                write=write_columns(source, ids),
                stale_with=(STATE,),
                stales=(DERIVED,),
            )
        state.register("dof_acc", Columns(qacc, self.dof_qvel_addrs), stale_with=(DERIVED,), stales=())

        if self.robot_config.asset.fix_base_link:
            state.register(
                "base_linear_acc", lambda: torch.zeros(n, 3, device=device), stale_with=(DERIVED,), stales=()
            )
        else:
            qvel_addr = self.object_addrs["robot"]["qvel_addr"]
            linear_acc_ids = range(qvel_addr, qvel_addr + 3)
            state.register("base_linear_acc", Columns(qacc, linear_acc_ids), stale_with=(DERIVED,), stales=())
        if b > 0:
            state.register("contact_forces", self._robot_contact_forces, stale_with=(DERIVED,), stales=())

        env_ids = torch.arange(n, device=device)
        if self.robot_config.asset.fix_base_link:

            def root_reader() -> torch.Tensor:
                return self._static_body_state("robot", env_ids)
        else:
            robot_addrs = self._actor_freejoint_addrs("robot")

            def root_reader() -> torch.Tensor:
                return self._actor_world_state(env_ids, *robot_addrs)

        state.register(
            "robot_root_states",
            root_reader,
            write=lambda rows, root: self._write_root_states(rows, root[rows]),
            stale_with=(STATE,),
            stales=(DERIVED,),
        )
        if isinstance(self.backend, WarpBackend):
            self._object_read_plan = ObjectReadPlan.build(
                self.object_state_names,
                self.object_addrs,
                self.static_object_body_ids,
                self.backend.qpos_t,
                self.backend.qvel_t,
                self.backend.xpos_t,
                self.backend.xquat_t,
            )
        state.register(
            "object_root_states",
            self._read_object_root_states,
            write=lambda rows, out: self._write_object_root_states(rows, out[rows]),
            stale_with=(STATE,),
            stales=(DERIVED,),
        )

        link_groups: list[tuple[tuple[str, ...], int, int]] = [(RIGID_BODY_STATE_FIELDS, 0, b)]
        offset = b
        for obj_name, obj_body_ids in self.object_body_ids.items():
            link_groups.append(
                (tuple(f"{field}/{obj_name}" for field in RIGID_BODY_STATE_FIELDS), offset, len(obj_body_ids))
            )
            offset += len(obj_body_ids)
        for names, start, count in link_groups:
            if count == 0:
                empty = tuple(torch.zeros(n, 0, width, device=device) for width in (3, 4, 3, 3))
                state.register(names, partial(_constant, empty), stale_with=(DERIVED,), stales=())
                continue

            def read_links(start: int = start, count: int = count) -> tuple[torch.Tensor, ...]:
                return tuple(tensor[:, start : start + count] for tensor in self.backend.refresh_rigid_body_states())

            state.register(names, read_links, stale_with=(DERIVED,), stales=())

    def apply_torques_at_dof(self, torques: torch.Tensor, dof_indices: list[int] | None = None) -> None:
        """Write efforts in canonical DOF order, or in ``dof_indices`` order for a subset.

        Unselected actuator controls are preserved, including actuators outside the robot.
        ClassicBackend raises ``ValueError`` if the effort count differs from the selected DOF count.
        Raises ``RuntimeError`` with ``joint_drive`` set, where the DOF actuators are position servos.
        """
        if self.joint_drive is not None:
            raise RuntimeError("The DOF actuators are joint_drive position servos; use apply_position_targets_at_dof")
        self._write_dof_ctrl(torques, dof_indices, "Torque")

    def apply_object_torques(self, name: str, torques: torch.Tensor, dof_indices: list[int] | None = None) -> None:
        """See base class. Writes the object's joint motors, added at load as for robot DOFs."""
        actuator_ids, actuator_ids_t = self._object_actuator_ids[name]
        self._write_ctrl(actuator_ids, actuator_ids_t, torques, dof_indices, f"{name} torque")

    def apply_position_targets_at_dof(
        self, position_targets: torch.Tensor, dof_indices: list[int] | None = None
    ) -> None:
        """Write the joint drive's position targets, in canonical DOF order or ``dof_indices`` order."""
        if self.joint_drive is None:
            raise RuntimeError("apply_position_targets_at_dof needs FullSimConfig.joint_drive")
        self._write_dof_ctrl(position_targets, dof_indices, "Target")

    def _write_dof_ctrl(self, values: torch.Tensor, dof_indices: list[int] | None, label: str) -> None:
        """Write the robot DOF actuators' ctrl columns; unselected actuator controls are preserved."""
        self._write_ctrl(self._dof_actuator_ids, self._dof_actuator_ids_t, values, dof_indices, label)

    def _write_ctrl(
        self,
        actuator_ids: list[int],
        actuator_ids_t: torch.Tensor,
        values: torch.Tensor,
        dof_indices: list[int] | None,
        label: str,
    ) -> None:
        """Write the ctrl columns of ``actuator_ids`` (one per DOF), or of the ``dof_indices`` subset.

        Unselected actuator controls are preserved.
        """
        assert self.root_model
        assert self.root_data

        if self.root_model.nu == 0:
            logger.warning("No actuators found in MuJoCo model")
            return

        # Canonical DOFs may have different native actuator columns on either backend.
        ctrl_tensor = self.backend.get_ctrl_tensor()

        if ctrl_tensor is not None:
            # Fast path: Direct zero-copy write (WarpBackend). ctrl is [num_envs, nu].
            if dof_indices is None:
                ctrl_tensor[:, actuator_ids_t] = values.to(ctrl_tensor.dtype)
            else:
                idx_t = actuator_ids_t[torch.as_tensor(dof_indices, device=ctrl_tensor.device, dtype=torch.long)]
                ctrl_tensor[:, idx_t] = values.reshape(-1, len(dof_indices)).to(ctrl_tensor.dtype)
        else:
            # Slow path: addressed NumPy write (ClassicBackend)
            values_np = values.detach().cpu().numpy().flatten()
            target_dofs = list(range(len(actuator_ids))) if dof_indices is None else dof_indices

            if len(values_np) != len(target_dofs):
                raise ValueError(f"{label} count mismatch: got {len(values_np)}, expected {len(target_dofs)}")

            self.root_data.ctrl[[actuator_ids[i] for i in target_dofs]] = values_np

    def draw_debug_viz(self) -> None:
        if self.virtual_gantry:
            self.virtual_gantry.draw_debug()

    def _advance_substep(self) -> None:
        """Advance simulation by one physics step."""
        with self.state.mutation(STATE):
            if self.kinematic_playback:
                self._forward_kinematics()
            else:
                # Must run before backend.step() consumes xfrc_applied.
                self.flush_external_wrench()
                self.backend.step()

    def _robot_contact_forces(self) -> torch.Tensor:
        """Preserve the native total-force convention for the existing robot API."""
        if isinstance(self.backend, ClassicBackend):
            # Select on the owned CPU snapshot before transfer; the native GPU tensor is reusable.
            forces = self.backend.contact_pairs().body_forces[:, self.body_ids]
            return forces.to(self.sim_device)
        return self.backend.compute_contact_forces()[:, self._body_ids_t]

    def _forward_kinematics(self) -> None:
        """Kinematics, COM position, camera/light and COM velocity stages; no collision or dynamics."""
        self.backend.forward_kinematics()

    def _find_diverged_envs(self, max_abs_qvel: float) -> torch.Tensor:
        qpos, qvel = (array if isinstance(array, torch.Tensor) else array() for array in self._mj_arrays()[:2])
        diverged = ~(torch.isfinite(qpos).all(dim=1) & (qvel.abs() < max_abs_qvel).all(dim=1))
        return diverged.to(self.sim_device)

    def _rest_envs(self, env_ids: torch.Tensor) -> None:
        with self.state.mutation(STATE):
            self.backend.rest_worlds(env_ids)

    def _write_external_wrench_native(self, targets: list[WrenchTarget]) -> None:
        """Set world-frame wrenches into xfrc_applied (world frame at CoM).

        xfrc_applied is full-model-width, indexed by raw mujoco body id (robot: self.body_ids;
        objects: self._object_root_body_ids). The view is a WarpBackend torch tensor
        [num_envs, nbody, 6] or a ClassicBackend numpy [nbody, 6] (single env).
        """
        forces_view = self.applied_forces
        # Runs every physics substep with a stable body set: cache the column -> mujoco-body-id
        # mapping and write all of a target's columns in one indexed assignment.
        if not hasattr(self, "_wrench_id_cache"):
            self._wrench_id_cache: dict[tuple[str, tuple[int, ...]], tuple[list[int], torch.Tensor]] = {}
        for target in targets:
            cols = target.write_cols
            key = (target.actor_name, tuple(cols))
            if key not in self._wrench_id_cache:
                if target.is_robot:
                    ids = [self.body_ids[col] for col in cols]
                else:
                    ids = [self._object_root_body_ids[target.actor_name]]  # objects are single-body
                # Index tensor must live on the buffer's device (warp backend; unused for classic).
                dev = forces_view.device if isinstance(forces_view, torch.Tensor) else "cpu"
                self._wrench_id_cache[key] = (ids, torch.tensor(ids, dtype=torch.long, device=dev))
            ids, ids_t = self._wrench_id_cache[key]
            wrench = target.wrench[:, cols, :]  # [num_envs, n_cols, 6], world frame
            if isinstance(forces_view, torch.Tensor):
                # In-place indexed assignment keeps the warp buffer graph-capture-safe (never rebound).
                forces_view[:, ids_t, :] = wrench.to(forces_view.device, forces_view.dtype)
            else:
                # Env 0 only: ClassicBackend rejects num_envs > 1 at construction, so the
                # accumulator's single env row is exactly row 0.
                forces_view[ids, :] = wrench[0].detach().cpu().numpy()

    def _actor_freejoint_addrs(self, obj_name: str) -> tuple[int, int]:
        """Return (qpos_addr, qvel_addr) for an actor's freejoint, or raise if unknown."""
        if obj_name not in self.object_addrs:
            raise KeyError(f"No body addressing for actor '{obj_name}' (known: {list(self.object_addrs)}).")
        addrs = self.object_addrs[obj_name]
        return addrs["qpos_addr"], addrs["qvel_addr"]

    def _actor_world_state(self, env_ids: torch.Tensor, qpos_addr: int, qvel_addr: int) -> torch.Tensor:
        """An actor's live freejoint state, with its angular velocity in the world frame."""
        if isinstance(self.backend, ClassicBackend):
            return self.backend.get_actor_world_state(env_ids, qpos_addr, qvel_addr)
        return self._freejoint_angvel_to_world(self.backend.get_actor_state(env_ids, qpos_addr, qvel_addr))

    @staticmethod
    def _freejoint_angvel_to_world(states: torch.Tensor) -> torch.Tensor:
        """Rotate a state tensor's angular-velocity (cols 10:13) from body-local to world frame.

        MuJoCo's freejoint qvel stores LINEAR velocity in world frame but ANGULAR velocity in the
        body's LOCAL frame. The unified actor-state representation (base_simulator) is world-frame for
        BOTH (matching IsaacSim), so convert at this backend boundary using the actor's
        world orientation (xyzw quat in cols 3:7). In-place on a copy; returns it.
        """
        if states.shape[0] == 0:
            return states
        out = states.clone()
        out[:, 10:13] = quat_rotate(states[:, 3:7], states[:, 10:13], w_last=True)
        return out

    @staticmethod
    def _freejoint_angvel_to_local(states: torch.Tensor) -> torch.Tensor:
        """Inverse of :meth:`_freejoint_angvel_to_world`: world ang-vel (cols 10:13) -> body-local.

        Used on the SET path so a world-frame angular velocity from the unified representation lands
        correctly in MuJoCo's body-local freejoint qvel slot (the get/set pair stays symmetric)."""
        if states.shape[0] == 0:
            return states
        out = states.clone()
        out[:, 10:13] = quat_rotate_inverse(states[:, 3:7], states[:, 10:13], w_last=True)
        return out

    def get_actor_states_by_index(self, indices: ActorIndices) -> ActorStates:
        """Get actor states for any registered actor (robot or rigid object).

        Parameters
        ----------
        indices : ActorIndices
            Actor indices to get states for.

        Returns
        -------
        ActorStates
            Actor states tensor with shape [num_actors, 13] containing
            [x,y,z,qx,qy,qz,qw,vx,vy,vz,wx,wy,wz] for each actor.

        Raises
        ------
        KeyError
            If an actor has no resolved body addressing.
        """
        assert self.root_model
        assert self.root_data

        if len(indices) == 0:
            # Empty input is a uniform no-op across backends (matches IsaacSim).
            return torch.empty(0, 13, device=self.sim_device)

        resolved_objects = self.object_registry.resolve_indices(indices)
        return self._read_actor_states_resolved(resolved_objects)

    def _read_actor_states_resolved(self, resolved_objects: Sequence[tuple[str, torch.Tensor]]) -> ActorStates:
        """Unified ``[sum(len(env_ids)), 13]`` states for resolved ``(name, env_ids)`` pairs."""
        all_states: list[torch.Tensor] = []
        for obj_name, env_ids in resolved_objects:
            if obj_name == "robot":
                # The served root state, so in-place writes to it show without a flush.
                states_for_envs = self.robot_root_states[env_ids]
            elif obj_name in self.static_object_body_ids:
                # Static body: no qpos slice, read its constant world pose from xpos.
                states_for_envs = self._static_body_state(obj_name, env_ids)
            else:
                # Free body: the live freejoint state, per-env (GPU for WarpBackend), with its
                # body-local angular velocity rotated to the world frame.
                qpos_addr, qvel_addr = self._actor_freejoint_addrs(obj_name)
                states_for_envs = self._actor_world_state(env_ids, qpos_addr, qvel_addr)
            all_states.append(states_for_envs)

        if not all_states:
            return torch.empty(0, 13, device=self.sim_device)
        return torch.cat(all_states, dim=0)

    def _read_object_root_states(self) -> torch.Tensor:
        """Full object roots in ``object_state_names`` order, ``[num_envs, num_objects, 13]``."""
        if isinstance(self.backend, WarpBackend):
            return self._object_read_plan.read()
        if not self._object_state_pairs:
            return torch.empty(self.num_envs, 0, 13, device=self.sim_device, dtype=torch.float32)
        states = self._read_actor_states_resolved(self._object_state_pairs)
        return states.reshape(len(self._object_state_pairs), self.num_envs, 13).transpose(0, 1)

    def _static_body_state(self, obj_name: str, env_ids: torch.Tensor) -> torch.Tensor:
        """Read a static (jointless) body's world pose into a [len(env_ids), 13] state.

        Static bodies have no qpos slice; their world pose lives in the model kinematics
        (xpos/xquat). On the WarpBackend those are per-world tensors, so each env's own row
        is read: a static scene-file body placed at per-env origins reports its true per-env
        position. On the ClassicBackend (single env) the CPU xpos is broadcast. Velocity is
        zero (welded body).
        """
        assert self.root_data
        body_id = self.static_object_body_ids[obj_name]
        xpos_t = getattr(self.backend, "xpos_t", None)
        if xpos_t is not None:
            # WarpBackend: per-world kinematics [num_envs, nbody, 3/4]; index this body per env.
            pos = xpos_t[env_ids, body_id]  # [N, 3]
            quat = mj_to_holosoma_quat(cast("WarpBackend", self.backend).xquat_t[env_ids, body_id])  # [N, 4] wxyz->xyzw
            vel = torch.zeros(len(env_ids), 6, device=self.sim_device)
            return torch.cat([pos, quat, vel], dim=1)  # [N, 13]
        # ClassicBackend (single env): broadcast the CPU model pose.
        pos = torch.from_numpy(self.root_data.xpos[body_id]).float().to(self.sim_device)  # [3]
        quat_holo = mj_to_holosoma_quat(self.root_data.xquat[body_id])  # [w,x,y,z] -> [x,y,z,w]
        quat = torch.tensor(quat_holo, dtype=torch.float32, device=self.sim_device)
        state = torch.cat([pos, quat, torch.zeros(6, device=self.sim_device)])  # [13], zero vel
        return state.unsqueeze(0).expand(len(env_ids), 13).clone()

    def set_actor_states_by_index(self, indices: ActorIndices, states: ActorStates, write_updates: bool = True) -> None:
        """Set actor states for any registered actor (robot or rigid object).

        Writes each actor's pose/velocity into its own freejoint qpos/qvel slice,
        resolved via object_addrs (no longer hardcoded to the robot's qpos[0:3]).

        Parameters
        ----------
        indices : ActorIndices
            Actor indices to set states for.
        states : ActorStates
            Actor states to set with shape [num_actors, 13].
        write_updates : bool
            Whether to apply forward kinematics after setting states.

        Raises
        ------
        KeyError
            If an actor has no resolved body addressing.
        ValueError
            If a static actor receives nonzero velocity.
        """
        assert self.root_data is not None

        if len(indices) == 0:
            # Empty input is a uniform no-op across backends (matches IsaacSim);
            # short-circuit before resolve/convert so we skip the stray write_state_updates
            # (forward kinematics on ClassicBackend) at the tail.
            return

        resolved_objects = self.object_registry.resolve_indices(indices)
        with self.state.mutation(STATE):
            self._write_actor_rows(resolved_objects, states)

        if write_updates:
            self.write_state_updates()

    def _write_actor_rows(self, resolved_objects: Sequence[tuple[str, torch.Tensor]], states: torch.Tensor) -> None:
        """Write unified world-frame states to the backend, consumed row-for-row in ``resolved_objects`` order."""
        # Incoming angular velocity is world-frame (unified representation); MuJoCo's freejoint qvel
        # wants it body-local. Convert up front using each row's world quat (cols 3:7) so the
        # per-actor slices below write the correct local ang-vel, symmetric with the read path.
        local_states = self._freejoint_angvel_to_local(states)

        state_offset = 0
        for obj_name, env_ids in resolved_objects:
            num_states = len(env_ids)
            rows = slice(state_offset, state_offset + num_states)
            obj_states = states[rows]  # [num_envs, 13], world-frame velocity
            state_offset += num_states

            if obj_name in self.static_object_body_ids:
                if torch.any(obj_states[:, 7:13] != 0):
                    raise ValueError(f"Cannot set nonzero root velocity for static actor '{obj_name}'.")
                # Static (welded, jointless) body: no qpos slice, so it moves via the model
                # body_pos/body_quat + forward-kinematics path rather than set_actor_state. This
                # is a kinematic teleport. A welded body carries no qvel.
                # Pose is [pos(0:3), quat(3:7) xyzw]; shape to [len(env_ids), 1, 3/4].
                body_id = self.static_object_body_ids[obj_name]
                self.backend.set_static_body_world_pose(
                    [body_id],
                    obj_states[:, :3].unsqueeze(1),  # [N, 1, 3]
                    obj_states[:, 3:7].unsqueeze(1),  # [N, 1, 4] xyzw
                    env_ids=env_ids,
                )
                continue

            # Write each requested env's state into this actor's freejoint slice on the
            # live backend storage (GPU for WarpBackend), per-env. The CPU render
            # snapshot does not sync back to the GPU, so writes must go to the backend.
            qpos_addr, qvel_addr = self._actor_freejoint_addrs(obj_name)
            self.backend.set_actor_state(env_ids, local_states[rows], qpos_addr, qvel_addr)

    def _write_object_root_states(self, env_ids: torch.Tensor, states: torch.Tensor) -> None:
        """Write ``[len(env_ids), num_objects, 13]`` object roots, in ``object_state_names`` order.

        Static objects are placed in one backend call, so kinematics refreshes once per write.
        """
        names = list(self.object_state_names)
        static = [column for column, name in enumerate(names) if name in self.static_object_body_ids]
        free = [column for column, name in enumerate(names) if name not in self.static_object_body_ids]
        if static and torch.any(states[:, static, 7:13] != 0):
            raise ValueError("Cannot set nonzero root velocity for static actors.")
        if free:
            resolved = [(names[column], env_ids) for column in free]
            self._write_actor_rows(resolved, states[:, free].transpose(0, 1).reshape(-1, 13))
        if static:
            self.backend.set_static_body_world_pose(
                [self.static_object_body_ids[names[column]] for column in static],
                states[:, static, :3],
                states[:, static, 3:7],
                env_ids=env_ids,
            )

    def get_actor_indices(self, names: str | ActorNames, env_ids: EnvIds | None = None) -> ActorIndices:
        """Get actor indices using ObjectRegistry (robot or rigid object).

        Parameters
        ----------
        names : Union[str, ActorNames]
            Actor name(s) to get indices for.
        env_ids : Optional[EnvIds]
            Environment IDs to get indices for (None = all environments).

        Returns
        -------
        ActorIndices
            Actor indices for the specified names and environments.
        """
        if isinstance(names, str):
            names = [names]

        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.sim_device)

        return self.object_registry.get_object_indices(names, env_ids)

    def get_actor_initial_poses(self, names: list[str], env_ids: EnvIds | None = None) -> ActorPoses:
        """Get initial poses for any registered actor (robot or rigid object).

        Parameters
        ----------
        names : list[str]
            Actor names to get initial poses for.
        env_ids : Optional[EnvIds]
            Environment IDs to get poses for (None = all environments).

        Returns
        -------
        ActorPoses
            Initial poses for the specified actors and environments.
        """
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.sim_device)

        return self.object_registry.get_initial_poses_batch(names, env_ids)

    def get_actor_initial_velocities(self, names: list[str], env_ids: EnvIds | None = None) -> torch.Tensor:
        """Get initial velocities for any registered actor (sibling of get_actor_initial_poses).

        Returns [len(names) * len(env_ids), 6] world-frame [vx,vy,vz,wx,wy,wz], same row order as
        get_actor_initial_poses (so the two concatenate into the 13-vector set_actor_states wants).
        """
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.sim_device)

        return self.object_registry.get_initial_velocities_batch(names, env_ids)

    def write_state_updates(self) -> None:
        """Flush pending state writes so derived quantities reflect them.

        Mirrors the cross-backend batch flush (IsaacSim:
        ``scene.write_data_to_sim()``). For MuJoCo:
          - ClassicBackend: run the backend's forward kinematics so xpos/xquat/cvel
            reflect the qpos/qvel just written.
          - WarpBackend: a no-op. The next ``step()`` (a captured CUDA graph that
            begins with forward kinematics) consumes the updated GPU qpos/qvel; no
            out-of-graph GPU forward runs here.
        """
        with self.state.mutation(STATE):
            if isinstance(self.backend, WarpBackend):
                return
            self.backend.forward_kinematics()

    def _write_root_states(self, env_ids: EnvIds, root_states: torch.Tensor) -> None:
        """Write world-frame robot root states, one row per entry of ``env_ids``."""
        if self.robot_config.asset.fix_base_link:
            if torch.any(root_states[:, 7:13] != 0):
                raise ValueError(
                    "Cannot set nonzero root velocity for a fixed-base robot (robot.asset.fix_base_link=True)."
                )
            current = self._static_body_state("robot", env_ids)
            if root_pose_changed(root_states[:, :7], current[:, :7]):
                self.backend.set_static_body_world_pose(
                    [self.static_object_body_ids["robot"]],
                    root_states[:, :3].unsqueeze(1),
                    root_states[:, 3:7].unsqueeze(1),
                    env_ids=env_ids,
                )
            return
        # Incoming angular velocity is world-frame (the robot_root_states / all_root_states
        # convention); MuJoCo's freejoint qvel wants it body-local. Convert before the backend
        # write (which scatters cols 10:13 raw into qvel), symmetric with the get_actor_states
        # read path and with set_actor_states_by_index.
        root_states = self._freejoint_angvel_to_local(root_states)

        # Delegate to backend
        root_addrs = {
            "robot_qpos_addr": self.object_addrs["robot"]["qpos_addr"],
            "robot_qvel_addr": self.object_addrs["robot"]["qvel_addr"],
        }
        self.backend.set_root_state(env_ids, root_states, root_addrs)

    def get_dof_limits_properties(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return cached setup limits; repeated reads do not allocate or write simulator state."""
        return self._dof_limit_properties

    @cached_property
    def _dof_limit_properties(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Hard DOF limits as the compiled model enforces them (config lists where given, MJCF otherwise).

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            ``(dof_pos_limits [num_dof, 2], dof_vel_limits [num_dof], torque_limits [num_dof])``.
        """
        meta = self.scene_manager.robot_spec_meta
        assert meta is not None, "robot_spec_meta must be captured in scene_manager.add_robot"
        self.dof_pos_limits, self.dof_vel_limits, self.torque_limits = self._read_dof_limits(meta, self.robot_config)
        return self.dof_pos_limits, self.dof_vel_limits, self.torque_limits

    def get_object_dof_limits_properties(self, name: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """See base class; cached like the robot's."""
        if name not in self._object_dof_limit_properties:
            self._object_dof_limit_properties[name] = self._read_dof_limits(
                self.scene_manager.articulated_object_meta[name],
                self.scene_config.articulated_objects[name],
                label=f"articulated_objects[{name!r}]",
                defaults_field="default_joint_positions",
            )
        return self._object_dof_limit_properties[name]

    def _read_dof_limits(
        self, meta: ActorSpecMeta, config: DofPropertySource, **labels: str
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``config``'s ``(pos_limits [n, 2], vel_limits [n], effort_limits [n])`` as the compiled model has them."""
        assert self.root_model
        position, velocity, effort = read_dof_limits(self.root_model, meta, config, **labels)
        return (
            torch.tensor(position, dtype=torch.float, device=self.sim_device).reshape(-1, 2),
            torch.tensor(velocity, dtype=torch.float, device=self.sim_device),
            torch.tensor(effort, dtype=torch.float, device=self.sim_device),
        )

    def find_rigid_body_indice(self, body_name: str) -> int:
        """Return the canonical body-observation index; raise ``RuntimeError`` for an unknown name."""
        try:
            return self.body_names.index(body_name)
        except ValueError:
            raise RuntimeError(f"Body '{body_name}' not found in body_names: {self.body_names}")

    # ----- Camera sensors (mounted, follow-by-spec-hierarchy) -----

    def _create_sensors(self) -> None:
        """Create one shared manager for mounted cameras and LiDARs after model compilation."""
        create_sensors(self)

    def render_sensors(self, env_ids: torch.Tensor | None = None, num_renders: int | None = None) -> None:
        """Capture all due mounted sensors into their cached buffers; see :meth:`BaseSimulator.render_sensors`."""
        render_sensors(self, env_ids, num_renders)

    def setup_viewer(self) -> None:
        """Set up MuJoCo viewer using official mujoco.viewer API with keyboard callback."""
        logger.info("=== Setting up MuJoCo viewer ===")

        if self.headless:
            logger.info("Headless mode enabled - skipping viewer setup")
            self.viewer = None
            return

        self.viewer_input = ViewerInputController(self)
        self.viewer = mujoco.viewer.launch_passive(
            self.root_model, self.root_data, key_callback=self.viewer_input.on_key
        )
        # Native camera-frustum gizmo (mjVIS_CAMERA) on the live viewer's own MjvOption; a viewer-only
        # decoration drawn from each <camera>'s intrinsics, separate from the sensor renders.
        apply_sensor_scene_flags(self.debug_viz_enabled, self.viewer.opt)
        logger.info("=== Viewer setup completed with keyboard callback ===")

    def render(self, sync_frame_time: bool = True) -> None:
        """Render simulation to the viewer

        Parameters
        ----------
        sync_frame_time : bool
            Whether to synchronize frame time (currently unused).
        """
        if self.viewer is None:
            logger.warning("Cannot render, no viewer")
            return

        # Sync GPU -> CPU for WarpBackend with current world_id
        # (no-op for ClassicBackend which returns same data)
        self.root_data = self.backend.get_render_data(world_id=self.current_world_id)

        if self.simulator_config.viewer.enable_tracking:
            if "robot" in self.object_addrs:
                qpos_addr = self.object_addrs["robot"]["qpos_addr"]
                self.viewer.cam.lookat[:] = self.root_data.qpos[qpos_addr : qpos_addr + 3]
            else:
                self.viewer.cam.lookat[:] = self.root_data.xpos[self.static_object_body_ids["robot"]]

        self.viewer.sync()
        if self.debug_viz_enabled:
            self.clear_lines()
            self.draw_debug_viz()

    def _physics_time(self) -> float:
        """Return the active MuJoCo backend's simulation clock in seconds."""
        return self.backend.physics_time()

    def _close_viewer(self) -> None:
        """Close the viewer handle once."""
        viewer = self.viewer
        self.viewer = None
        if viewer is not None:
            viewer.close()

    def _close_backend(self) -> None:
        """Close the backend if asset loading acquired one."""
        backend = getattr(self, "backend", None)
        if backend is not None:
            backend.close()

    def get_dof_forces(self, env_id: int | None = 0) -> torch.Tensor:
        """Return the selected DOF actuators' efforts as float32 ``[num_dof]`` in canonical DOF order.

        Values exclude other authored actuators and precede the joint's combined-force clamp. With
        ``joint_drive`` they are the position servos' forces, whose range already includes the joint's
        actuator force range.
        ``env_id=None`` returns every environment, ``[num_envs, num_dof]``.
        Classic supports only ``env_id=0`` and raises ``RuntimeError`` otherwise.
        Warp raises ``IndexError`` for an environment outside ``[0, num_envs)``.
        """
        return self._actuator_forces(self._dof_actuator_ids, self._dof_actuator_ids_t, env_id)

    def joint_model_ids(self, target: str) -> tuple[list[int], list[int]]:
        """``(joint ids, dof addresses)`` of ``target``'s DOFs in the compiled model, in its DOF order.

        ``target`` is ``"robot"`` or an articulated object's name; each DOF is a one-address hinge or slide.
        """
        if target == "robot":
            return self.dof_joint_ids, list(self.dof_qvel_addrs)
        self.articulation_dof_names(target)  # validates the name
        return self._object_model_joint_ids[target], self.object_dof_addrs[target][1]

    def get_object_dof_forces(self, name: str, env_id: int | None = 0) -> torch.Tensor:
        """See base class. The object's joint motors' efforts, as :meth:`get_dof_forces` reads the robot's."""
        return self._actuator_forces(*self._object_actuator_ids[name], env_id)

    def _actuator_forces(
        self, actuator_ids: list[int], actuator_ids_t: torch.Tensor, env_id: int | None
    ) -> torch.Tensor:
        """float32 ``actuator_force`` of ``actuator_ids``, ``[n]`` for ``env_id`` or ``[num_envs, n]`` for ``None``."""
        if env_id is None:
            if isinstance(self.backend, WarpBackend):
                return self.backend.actuator_force_t[:, actuator_ids_t].float()
            return self._actuator_forces(actuator_ids, actuator_ids_t, 0)[None, :]
        if isinstance(self.backend, WarpBackend):
            if not 0 <= env_id < self.num_envs:
                raise IndexError(f"Environment {env_id} is outside [0, {self.num_envs}).")
            return self.backend.actuator_force_t[env_id, actuator_ids_t].float()

        if env_id != 0:
            raise RuntimeError(f"MuJoCo classic currently only supports single environment (env_id=0), got {env_id}")

        assert self.root_data is not None
        return torch.from_numpy(self.root_data.actuator_force[actuator_ids]).float().to(self.sim_device)

    def print_mujoco_model_tree(self) -> None:
        """Print comprehensive MuJoCo model structure for debugging."""
        assert self.root_model
        assert self.root_data
        print_mujoco_model_tree(self.root_model, self.root_data, self.scene_manager.robot_model_path)
