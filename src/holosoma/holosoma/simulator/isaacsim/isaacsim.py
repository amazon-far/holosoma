from __future__ import annotations

import builtins
import copy
import dataclasses
import math
import xml.etree.ElementTree as ET
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import pathlib
import trimesh

from holosoma.utils.articulation_names import asset_indices, configure_robot_names
from holosoma.config_types.articulation import ArticulationConfig
from holosoma.utils.dof_properties import check_defaults_within_limits, resolve_dof_properties
from holosoma.config_types.full_sim import FullSimConfig
import isaaclab.sim as sim_utils
import isaaclab.terrains as terrain_gen
import torch
from pxr import Usd, UsdPhysics
from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs import ViewerCfg, mdp
from isaaclab.managers import EventManager, SceneEntityCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sensors import ContactSensor, RayCaster, TiledCamera
from isaaclab.sim import SimulationContext
from isaaclab.sim.utils import bind_physics_material
from isaaclab.terrains import TerrainGeneratorCfg
from isaaclab.utils.timer import Timer
from loguru import logger
from omegaconf import DictConfig

from holosoma.config_types.scene import PhysicsConfig, SceneConfig, object_label
from holosoma.config_types.simulator import SimulatorInitConfig
from holosoma.managers.terrain import TerrainManager
from holosoma.simulator.shared.root_states import robot_rows
from holosoma.simulator.base_simulator.base_simulator import RIGID_BODY_STATE_FIELDS, BaseSimulator
from holosoma.hooks import HookRegistry, Phase
from holosoma.simulator.isaacsim.event_cfg import EventCfg
from holosoma.simulator.isaacsim.backends import get_backend_for_config
from holosoma.simulator.isaacsim.events import randomize_body_com, randomize_rigid_body_inertia
from holosoma.simulator.isaacsim import light_setup, sensor_setup
from holosoma.simulator.isaacsim.contact_setup import IsaacContactReader
from holosoma.simulator.isaacsim.viewer_input import ViewerInputController
from holosoma.simulator.isaacsim.isaacsim_articulation_cfg import (
    build_contact_sensor_cfg,
    build_object_articulation_cfg,
    build_robot_articulation_cfg,
)
from holosoma.simulator.isaacsim.object_spawner import (
    build_standalone_rigid_object,
    expand_scene_file,
    physics_material_cfg,
)
from holosoma.simulator.isaacsim.scene_fixtures import build_terrain_fixtures
from holosoma.simulator.base_simulator.state import DERIVED, STATE, Columns
from holosoma.simulator.shared.external_wrench import WrenchTarget
from holosoma.simulator.shared.root_states_view import UnifiedRootStatesView
from holosoma.simulator.shared.contact_substep import ContactSubstepRecorder
from holosoma.simulator.shared.object_registry import ObjectType
from holosoma.simulator.shared.raycast_depth_camera import RayCastDepthCamera
from holosoma.simulator.isaacsim.render_capture import RenderCapture
from holosoma.simulator.isaacsim.state_adapter import IsaacSimStateAdapter
from holosoma.simulator.isaacsim.state_utils import fullstate_xyzw_to_wxyz
from holosoma.simulator.isaacsim.prim_utils import log_robot_properties, print_prim_tree, set_instanceable
from holosoma.simulator.isaacsim.video_recorder import IsaacSimVideoRecorder, build_video_camera
from holosoma.simulator.shared.virtual_gantry import (
    VirtualGantry,
    create_virtual_gantry,
    GantryCommand,
    GantryCommandData,
)

from holosoma.simulator.types import ActorNames, ActorIndices, EnvIds, ActorStates, ActorPoses

if TYPE_CHECKING:
    from holosoma.simulator.isaacsim.backends.base import IsaacLabBackendAdapter
    from holosoma.simulator.isaacsim.isaaclab_viewpoint_camera_controller import ViewportCameraController


def _joint_limits(
    backend: IsaacLabBackendAdapter, articulation: Articulation, joint_ids: list[int], device: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(pos_limits [n, 2], vel_limits [n], effort_limits [n])`` of ``articulation``'s ``joint_ids``.

    Position limits are as PhysX enforces them. Velocity and effort limits are its actuators'; explicit actuators
    clip at their own effort_limit, independently of effort_limit_sim. Joints no actuator covers are unlimited.
    """
    data = articulation.data
    pos_limits = backend.tensor(data.joint_pos_limits)[0, joint_ids].clone()
    if backend.is_isaaclab3:
        vel_limits = backend.tensor(data.joint_vel_limits)[0, joint_ids]
        effort_limits = backend.tensor(data.joint_effort_limits)[0, joint_ids]
    else:
        vel_by_joint = torch.full((articulation.num_joints,), float("inf"), device=pos_limits.device)
        effort_by_joint = torch.full_like(vel_by_joint, float("inf"))
        for actuator in articulation.actuators.values():
            vel_by_joint[actuator.joint_indices] = actuator.velocity_limit[0]
            effort_by_joint[actuator.joint_indices] = actuator.effort_limit[0]
        vel_limits = vel_by_joint[joint_ids]
        effort_limits = effort_by_joint[joint_ids]
    return (
        pos_limits.to(device=device, dtype=torch.float),
        vel_limits.to(device=device, dtype=torch.float),
        effort_limits.to(device=device, dtype=torch.float),
    )


def _joint_columns(values: torch.Tensor, joint_ids: list[int], env_id: int | None) -> torch.Tensor:
    """``values``' ``joint_ids`` columns, ``[n]`` for ``env_id`` or ``[num_envs, n]`` for ``None``."""
    return values[:, joint_ids] if env_id is None else values[env_id, joint_ids]


def _link_state_sources(backend: IsaacLabBackendAdapter, asset: Articulation) -> tuple[Callable[[], torch.Tensor], ...]:
    """Read link poses and velocities in world coordinates, in RIGID_BODY_STATE_FIELDS order."""
    return (
        lambda: backend.body_positions(asset),
        lambda: backend.body_quat(asset),
        lambda: backend.body_linear_velocity(asset),
        lambda: backend.body_angular_velocity(asset),
    )


def _set_effort_targets(
    backend: IsaacLabBackendAdapter,
    articulation: Articulation,
    joint_ids: list[int],
    torques: torch.Tensor,
    dof_indices: list[int] | None,
) -> None:
    """Set effort targets on ``articulation``'s ``joint_ids`` (canonical DOF order), or on the ``dof_indices`` subset.

    ``set_joint_effort_target`` writes only the given joints, so a subset composes with a co-controller on the others.
    """
    selected = joint_ids if dof_indices is None else [joint_ids[i] for i in dof_indices]
    backend.set_joint_effort(articulation, torques, selected)


def _articulation_root_link(stage: Usd.Stage, prim_path: str) -> str:
    """The root link of the articulation spawned at ``prim_path``, as a path relative to it.

    That is its one rigid body that no joint from another link moves. A joint anchored to the world (a welded base)
    has no first body and does not count.
    """
    prims = list(Usd.PrimRange(stage.GetPrimAtPath(prim_path)))
    joints = [UsdPhysics.Joint(prim) for prim in prims if prim.IsA(UsdPhysics.Joint)]
    jointed = {
        str(target)
        for joint in joints
        if joint.GetBody0Rel().GetTargets()
        for target in joint.GetBody1Rel().GetTargets()
    }
    roots = [
        str(prim.GetPath())
        for prim in prims
        if prim.HasAPI(UsdPhysics.RigidBodyAPI) and str(prim.GetPath()) not in jointed
    ]
    if len(roots) != 1:
        raise ValueError(f"Articulation at '{prim_path}' needs exactly one root link, found {roots}.")
    return roots[0][len(prim_path) + 1 :]


def _author_joint_limits(stage: Usd.Stage, prim_path: str, config: ArticulationConfig, *, label: str) -> None:
    """Author ``config``'s configured position limits on the joint prims under ``prim_path`` and check its defaults.

    The defaults are checked against the resulting limits.

    Runs before the articulation initializes, which checks defaults against the authored limits. Revolute limits are
    authored in degrees, as USD stores them.
    """
    overrides = resolve_dof_properties(config, label=label)
    joints = {
        prim.GetName(): prim
        for prim in Usd.PrimRange(stage.GetPrimAtPath(prim_path))
        if prim.IsA(UsdPhysics.RevoluteJoint) or prim.IsA(UsdPhysics.PrismaticJoint)
    }
    if missing := sorted(set(overrides.position) - set(joints)):
        raise ValueError(f"{label}.dof_pos_limits: no hinge or slide joint prim under {prim_path} for {missing}.")
    limits: dict[str, tuple[float, float]] = {}
    for dof in config.dof_names:
        if dof not in joints:
            continue  # load_assets reports joints the asset lacks
        revolute = joints[dof].IsA(UsdPhysics.RevoluteJoint)
        joint = UsdPhysics.RevoluteJoint(joints[dof]) if revolute else UsdPhysics.PrismaticJoint(joints[dof])
        scale = math.degrees(1.0) if revolute else 1.0
        if dof in overrides.position:
            lower, upper = overrides.position[dof]
            joint.CreateLowerLimitAttr().Set(lower * scale)
            joint.CreateUpperLimitAttr().Set(upper * scale)
        authored: tuple[float | None, float | None] = (joint.GetLowerLimitAttr().Get(), joint.GetUpperLimitAttr().Get())
        if authored[0] is not None and authored[1] is not None:
            limits[dof] = (authored[0] / scale, authored[1] / scale)
    check_defaults_within_limits(config, limits, label=label)


class IsaacSim(BaseSimulator):
    def __init__(self, tyro_config: FullSimConfig, terrain_manager: TerrainManager, device: str, hooks: HookRegistry):
        super().__init__(tyro_config, terrain_manager, device, hooks)
        self._render_capture: RenderCapture | None = None
        self.backend = get_backend_for_config(tyro_config)

        # Public interface attribute read across backends (video_recorder, virtual_gantry,
        # simulator_bridge). For IsaacSim it always equals self.sim_device; internal tensor
        # allocations below use self.sim_device directly.
        self.device = device

        # Names (prefixed {file}_{body}) of scene-file bodies spawned static (kinematic),
        # populated by _load_scene_files; read in _collect_spawned_actors to classify.
        self.scene_file_static_names: set[str] = set()
        # Articulated objects by actor name, and each one's root-link prim relative to its actor prim,
        # populated by _load_articulated_objects.
        self.articulated_objects: dict[str, Articulation] = {}
        self.object_root_links: dict[str, str] = {}
        self.contact_readers: dict[str, IsaacContactReader] = {}
        self.contact_views: dict[str, ContactSensor] = {}

        sim_config = self.backend.simulation_config(self.simulator_config.sim, self.sim_device)

        # The context applies Isaac Lab's rendering-mode preset over the Kit command line.
        kit_settings = {}
        if self.backend.uses_kit and (setting_paths := self.simulator_config.isaacsim.kit_setting_paths()):
            import carb

            carb_settings = carb.settings.get_settings()
            kit_settings = {path: carb_settings.get(path) for path in setting_paths}
        # create a simulation context to control the simulator
        if SimulationContext.instance() is None:
            self.sim: SimulationContext = SimulationContext(sim_config)
        else:
            raise RuntimeError("Simulation context already exists. Cannot create a new one.")
        for path, value in kit_settings.items():
            if value is not None:
                self.sim.set_setting(path, value)

        self.backend.configure_physics_scene(self.sim, self.simulator_config.sim)
        self.sim.set_camera_view([2.0, 0.0, 2.5], [-0.5, 0.0, 0.5])

        logger.info("IsaacSim initialized.")
        # Log useful information
        logger.info("[INFO]: Base environment:")
        logger.info(f"\tEnvironment device    : {self.sim_device}")
        logger.info(f"\tPhysics step-size     : {1.0 / self.simulator_config.sim.fps}")
        logger.info(
            "\tRendering step-size   : "
            f"{self.simulator_config.sim.control_decimation_steps / self.simulator_config.sim.fps}"
        )

        scene_config: InteractiveSceneCfg = InteractiveSceneCfg(
            num_envs=self.training_config.num_envs,
            env_spacing=self.scene_config.env_spacing,
            replicate_physics=self.scene_config.replicate_physics,
        )
        self.backend.configure_scene_cameras(scene_config)
        # generate scene
        with Timer("[INFO]: Time taken for scene creation", "scene_creation"), self.backend.stage_context(self.sim):
            # Narrow the type from the base class's SceneInterface (which declares only
            # env_origins) to IsaacLab's InteractiveScene, what self.scene actually is on this
            # backend, so the rich .rigid_objects/.articulations/.sensors/... accesses below
            # type-check. The base protocol stays correct for MuJoCo, whose scenes
            # implement only env_origins.
            self.scene: InteractiveScene = InteractiveScene(scene_config)
            # Per-camera TiledCamera map, keyed by sensor name; populated by
            # sensor_setup.build_cameras (called from _setup_scene, pre-clone), read at render.
            self.tiled_cameras: dict[str, TiledCamera] = {}
            # Ray-cast cameras (isaacsim.renderer="raycast"), keyed by sensor name; populated by
            # sensor_setup.register_cameras, read at render.
            self.raycast_cameras: dict[str, RayCastDepthCamera] = {}
            self._setup_scene()
            self.backend.register_scene(self.sim, self.scene)
        print("[INFO]: Scene manager: ", self.scene)

        viewer_config: ViewerCfg
        if self.simulator_config.viewer.enable_tracking:
            viewer_config = ViewerCfg(origin_type="asset_root", asset_name="robot", eye=(0.0, -1.5, 1.5))
        else:
            viewer_config = ViewerCfg()

        self.viewport_camera_controller: ViewportCameraController | None = self.backend.create_viewport_controller(
            self, viewer_config
        )

        # play the simulator to activate physics handles
        # note: this activates the physics simulation view that exposes TensorAPIs
        # note: when started in extension mode, first call sim.reset_async() and then initialize the managers
        if getattr(builtins, "ISAAC_LAUNCHED_FROM_TERMINAL", False) is False:
            logger.info("Starting the simulation. This may take a few seconds. Please wait...")
            with (
                Timer("[INFO]: Time taken for simulation start", "simulation_start"),
                self.backend.stage_context(self.sim),
            ):
                self.sim.reset()
                for articulation in self.scene.articulations.values():
                    self.backend.restore_initial_articulation_state(articulation, self.scene.env_origins)
            sensor_setup.sync_camera_fabric_transforms(self)

        self.default_coms: torch.Tensor = self.backend.physics_property(self._robot, "coms").clone()
        self.base_com_bias: torch.Tensor = torch.zeros(
            (self.training_config.num_envs, 3), dtype=torch.float, device="cpu"
        )

        self.events_cfg = EventCfg()

        self.event_manager = EventManager(self.events_cfg, self)
        print("[INFO] Event Manager: ", self.event_manager)

        if "startup" in self.event_manager.available_modes:
            self.event_manager.apply(mode="startup")

        # -- event manager used for randomization
        # if self.cfg.events:
        #     self.event_manager = EventManager(self.cfg.events, self)
        #     print("[INFO] Event Manager: ", self.event_manager)

        if "cuda" in self.sim_device:
            torch.cuda.set_device(self.sim_device)

        # # extend UI elements
        # # we need to do this here after all the managers are initialized
        # # this is because they dictate the sensors and commands right now
        # if self.sim.has_gui() and self.cfg.ui_window_class_type is not None:
        #     self._window = self.cfg.ui_window_class_type(self, window_name="IsaacLab")
        # else:
        #     # if no window, then we don't need to store the window
        #     self._window = None

        # perform events at the start of the simulation
        # if self.cfg.events:
        #     if "startup" in self.event_manager.available_modes:
        #         self.event_manager.apply(mode="startup")

        # # -- set the framerate of the gym video recorder wrapper so that the playback speed of
        # the produced video matches the simulation
        # self.metadata["render_fps"] = 1. / self.config.sim.fps * self.config.sim.control_decimation

        self._sim_step_counter: int = 0
        self._viewer_render_step: int | None = None

        # Set True by the keyboard controller's push-robots key; polled by external tooling.
        self.push_requested: bool = False

        if self.video_config.enabled:
            self.video_recorder = IsaacSimVideoRecorder(self.video_config, self)

        # print the environment information

        logger.info("Completed setting up the environment...")

    def _bind_link_material(self, prim_path: str, physics: PhysicsConfig | None, label: str) -> None:
        """Bind ``physics.isaacsim`` as a ``RigidBodyMaterialCfg`` on every link of the articulation at ``prim_path``.

        Same mechanism as a scene object's material bind (``object_spawner.physics_material_cfg``
        with ``bind_physics_material``), applied to an articulation: spawn one material prim
        under its env_0 prim and bind it there. ``bind_physics_material`` is
        ``@apply_nested``, so the single bind reaches every link's collider. Run before
        ``clone_environments`` (the clone copies the authored env_0 prim, material binding included),
        so all envs inherit it.

        A material prim is used rather than the per-shape ``root_physx_view.set_material_properties``
        tensor because the friction/restitution combine modes live on the PhysX material prim
        (``physxMaterial:frictionCombineMode``), which the per-shape float table cannot carry. Binding
        the material authors the combine modes too, so the links honor ``friction_combine_mode`` and
        ``restitution_combine_mode`` as a rigid object does. No-op when ``physics.isaacsim`` is unset
        (the links keep the asset's authored or global-default material).
        """
        mat_cfg = physics_material_cfg(physics) if physics is not None else None
        if mat_cfg is None:
            return
        material_path = f"{prim_path}/linkPhysicsMaterial"

        # A URDF-converted articulation authors its colliders as instanceable prims; bind_physics_material
        # (and its @apply_nested walk) no-ops on instance proxies, so the material never reaches the
        # real collider and PhysX keeps the default per-shape material (the failure objects avoid via
        # CustomUsdFileCfg.disable_instanceable). Clear instanceable across the subtree first so
        # the bind reaches the actual collider prims.
        stage = self.backend.stage_utils.get_current_stage()
        set_instanceable(stage, prim_path, False)
        mat_cfg.func(material_path, mat_cfg)
        bind_physics_material(prim_path, material_path)
        logger.info(
            f"Bound {label} link material: static_friction={mat_cfg.static_friction} "
            f"dynamic_friction={mat_cfg.dynamic_friction} restitution={mat_cfg.restitution} "
            f"friction_combine={mat_cfg.friction_combine_mode} restitution_combine={mat_cfg.restitution_combine_mode}"
        )

    def _setup_scene(self) -> None:
        self.backend.prepare_scene(self.scene)
        self._load_scene_config()

        robot_articulation_config = build_robot_articulation_cfg(
            self.robot_config, self.joint_drive, backend=self.backend
        )
        contact_sensor_config = build_contact_sensor_cfg(self.debug_viz_enabled, backend=self.backend)

        self._robot = Articulation(robot_articulation_config)
        stage = self.backend.stage_utils.get_current_stage()
        _author_joint_limits(
            stage,
            "/World/envs/env_0/Robot",
            self.robot_config,
            label="RobotConfig",
        )

        # The robot must be spawned before fixtures and mounted sensors resolve imported link prims.
        # URDF conversion may preserve a dummy root link between /Robot and the configured bodies.
        global_collision_prims, height_scanner_config, self.terrain = build_terrain_fixtures(
            self.terrain_manager,
            self.scene,
            backend=self.backend,
        )

        # Before clone, so every environment inherits the binding.
        self._bind_link_material("/World/envs/env_0/Robot", self.robot_config.asset.link_physics, "robot")

        if self.backend.requires_robot_physics:
            self.backend.author_robot_physics(
                "/World/envs/env_0/Robot",
                self.robot_config.asset,
                stage=stage,
                material_defaults=physics_material_cfg(self.robot_config.asset.link_physics),
            )
        print_prim_tree("/World/envs/env_0/Robot", stage=stage)
        log_robot_properties("/World/envs/env_0/Robot", "*", stage=stage)

        self.scene.articulations["robot"] = self._robot

        self.contact_sensor = ContactSensor(contact_sensor_config)
        self.scene.sensors["contact_sensor"] = self.contact_sensor

        if height_scanner_config:
            self._height_scanner = RayCaster(height_scanner_config)
            self.scene.sensors["height_scanner"] = self._height_scanner

        # Perception cameras: one TiledCamera per configured camera, as a child prim of its
        # mount body so it follows that body, created before clone so it replicates per env.
        sensor_setup.build_sensors(self)
        if self.video_config.enabled:
            self.video_camera: Any = build_video_camera(self)

        # Author the light rig under env_0 before cloning so each environment gets its own lights; an
        # empty rig authors nothing, leaving only the scene asset's baked lights.
        light_setup.build_lights(self)

        self.backend.register_terrain_mesh_cache(self.terrain_manager, self.scene)

        # clone, filter, and replicate
        self.backend.clone_environments(self.scene)

        self.scene.filter_collisions(global_prim_paths=global_collision_prims)

        # Register the TiledCameras (built pre-clone above) into the shared SensorManager. Done
        # here at the end of scene build (IsaacSim builds its scene in __init__, not load_assets).
        sensor_setup.create_sensors(self)

    # ----- Camera sensors (TiledCamera; child prim of the mount body, auto-follow) -----

    def render_sensors(self, env_ids: torch.Tensor | None = None, num_renders: int | None = None) -> None:
        """Capture all due mounted sensors into their cached buffers; see :meth:`BaseSimulator.render_sensors`."""
        sensor_setup.render_sensors(self, env_ids, num_renders)

    def native_env_origins(self) -> torch.Tensor:
        """The clone grid ``InteractiveScene`` builds the environments at."""
        return self.scene.env_origins

    def _render_only(self) -> RenderCapture:
        """The render-only capture, created on first use: physics playback stops and cameras initialize."""
        if self.backend.is_isaaclab3:
            raise NotImplementedError("Isaac Lab 3 is not supported as the co-simulation render worker.")
        if self._render_capture is None:
            self._render_capture = RenderCapture(self)
            self._render_capture.initialize_cameras()
        return self._render_capture

    def match_env_origins(self, origins: torch.Tensor) -> None:
        """Move the cloned environment prims to ``origins``, so world-frame state renders in place.

        Switches the simulator to render-only first: physics playback stops for good.
        """
        if origins.shape != self.scene.env_origins.shape or torch.equal(origins, self.scene.env_origins):
            return
        self._render_only()
        from pxr import Gf

        stage = self.backend.stage_utils.get_current_stage()
        prims = [stage.GetPrimAtPath(f"/World/envs/env_{env}") for env in range(len(origins))]
        for prim, origin in zip(prims, origins.tolist(), strict=True):
            prim.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*origin))
        # The renderer reads Fabric, which would pick up these USD edits only frames later.
        sensor_setup.copy_local_transforms_to_fabric(self, prims)
        # InteractiveScene has no setter for its clone-grid origins.
        self.scene._default_env_origins = origins.to(self.scene.env_origins).clone()
        self.env_origins = self.scene.env_origins

    def render_applied_state(self) -> None:
        """Flush applied state and render through Isaac Lab (which runs FK) with physics held stopped."""
        self._render_only().render()

    def get_supported_scene_formats(self) -> list[str]:
        """See base class.

        IsaacSim-specific notes:
        - Supports USD as the preferred format.
        - Also supports URDF, which isaacsim will internally translate to USD.

        Returns
        -------
        List[str]
            ["usd", "urdf"]
        """
        return ["usd", "urdf"]

    def set_headless(self, headless: bool) -> None:
        super().set_headless(headless)
        if not headless and self.backend.uses_kit:
            from isaacsim.util.debug_draw import _debug_draw

            self.draw = _debug_draw.acquire_debug_draw_interface()
        else:
            self.draw = None

    def _load_scene_config(self) -> None:
        """Load scene configuration with proper separation of concerns.

        Handles both scene files (collections) and individual rigid objects.
        Replaces the previous _load_scene_usd method with a more flexible approach
        that supports multiple scene file formats and individual object loading.
        """
        if self.scene_config is None:
            return  # type: ignore[unreachable]

        # Load scene files (USD/URDF scene files as collections)
        self._load_scene_files(self.scene_config)

        # Load individual rigid objects
        self._load_rigid_objects(self.scene_config)

        self._load_articulated_objects(self.scene_config)

    def _load_scene_files(self, scene_config: SceneConfig) -> None:
        """Load multi-body scene files (1->N) by expanding each into per-body RigidObjects.

        Parameters
        ----------
        scene_config : SceneConfig
            Scene configuration containing scene files and asset root path
        """
        for scene_file_name, scene_file in scene_config.scene_files.items():
            objects, static_names = expand_scene_file(
                scene_file_name,
                scene_file,
                self.get_supported_scene_formats(),
                scene_config.asset_root,
                backend=self.backend,
            )
            self.scene.rigid_objects.update(objects)
            self.scene_file_static_names |= static_names

    def _load_rigid_objects(self, scene_config: SceneConfig) -> None:
        """Load standalone rigid objects (1->1), USD or URDF, through the unified spawner.

        Format is chosen per object by ``select_asset_format`` (USD preferred, URDF fallback;
        an object providing neither fails loud); both formats build the identical RigidObject
        via object_spawner; the only difference is the spawn cfg.
        """
        for obj_name, obj in scene_config.single_body_objects.items():
            self.scene.rigid_objects[obj_name] = build_standalone_rigid_object(
                obj_name, obj, self.get_supported_scene_formats(), scene_config.asset_root, backend=self.backend
            )

    def _load_articulated_objects(self, scene_config: SceneConfig) -> None:
        """Spawn each articulated object as its own Isaac Lab ``Articulation``."""
        for name, obj in scene_config.articulated_objects.items():
            cfg = build_object_articulation_cfg(
                name, obj, self.get_supported_scene_formats(), scene_config.asset_root, backend=self.backend
            )
            self.articulated_objects[name] = self.scene.articulations[name] = Articulation(cfg)
            # A converted URDF authors instanceable geometry, whose instance proxies physics edits and ray-cast
            # mesh discovery cannot address; rigid objects spawn with instancing disabled for the same reason.
            # Before clone, so every environment inherits the change and the material binding.
            prim_path = f"/World/envs/env_0/{name}"
            stage = self.backend.stage_utils.get_current_stage()
            set_instanceable(stage, prim_path, False)
            self._bind_link_material(prim_path, obj.physics, name)
            if self.backend.uses_newton:
                from .backends.native_properties import author_properties, physics_settings

                author_properties(
                    prim_path,
                    physics_settings(obj.physics, self.backend),
                    stage=stage,
                    material_defaults=physics_material_cfg(obj.physics),
                )
            self.object_root_links[name] = _articulation_root_link(stage, prim_path)
            _author_joint_limits(stage, prim_path, obj, label=object_label(name))

    def object_body_prim(self, name: str, namespace: str) -> str:
        """The prim of object ``name``'s moving body under ``namespace``: its own, or an articulated object's root link."""
        root_link = self.object_root_links.get(name)
        return f"{namespace}/{name}" if root_link is None else f"{namespace}/{name}/{root_link}"

    @property
    def object_handles(self) -> dict[str, RigidObject | Articulation]:
        """Every non-robot actor's Isaac Lab handle by name: rigid objects, scene-file bodies, articulated objects."""
        return {**self.scene.rigid_objects, **self.articulated_objects}

    def setup(self) -> None:
        self.sim_dt = 1.0 / self.simulator_config.sim.fps

    def setup_terrain(self) -> None:
        pass

    def load_assets(self) -> None:
        """Resolve canonical robot names and map contact-sensor bodies into that order."""

        configure_robot_names(self, list(self._robot.joint_names), list(self._robot.body_names))
        self._object_joint_ids: dict[str, list[int]] = {}
        self._object_body_ids: dict[str, list[int]] = {}
        self._object_dof_limit_properties: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        for name, obj in self.scene_config.articulated_objects.items():
            articulation = self.articulated_objects[name]
            self._object_joint_ids[name] = asset_indices(
                obj.dof_names, articulation.joint_names, kind="joint", require_all=True
            )
            self._object_body_ids[name] = asset_indices(obj.body_names, articulation.body_names, kind="body")

        self._contact_to_robot_body_ids = torch.tensor(
            [self.contact_sensor.body_names.index(self.body_name_map[body_name]) for body_name in self.body_names],
            dtype=torch.long,
            device=self.sim_device,
        )

    def create_envs(  # type: ignore[override]
        self, num_envs: int, env_origins: torch.Tensor, base_init_state: torch.Tensor
    ) -> tuple[InteractiveScene, Articulation]:
        self.num_envs = num_envs
        self._initialize_dof_limit_properties()
        self._initialize_object_joints()
        # IsaacSim does NOT honor the passed env_origins: InteractiveScene clones the envs on its own
        # env_spacing grid (built in __init__), and every internal placement (robot/object poses,
        # terrain) uses self.scene.env_origins, not the argument. Storing the passed value here left
        # self.env_origins disagreeing with where envs actually are (unlike mujoco, where the
        # passed origins ARE the placement) — so callers reading sim.env_origins (e.g. a multi-env
        # camera harness pinning a robot relative to its env) landed off from the grid-placed scene.
        # Reconcile to the real grid so sim.env_origins means the same thing on every backend.
        self.env_origins = self.scene.env_origins
        self.base_init_state = base_init_state

        return self.scene, self._robot

    def get_dof_limits_properties(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return cached setup limits; repeated reads do not allocate or write simulator state."""
        return self._dof_limit_properties

    def _initialize_dof_limit_properties(self) -> None:
        """Cache the robot's joint limits in canonical DOF order.

        Shapes are ``[num_dof, 2]``, ``[num_dof]`` and ``[num_dof]``. Configured position limits were authored at
        spawn (``_author_joint_limits``); config maps override asset values for the joints they cover.
        """
        device = self.sim_device
        if self.num_dof == 0:
            self.dof_pos_limits = torch.zeros(0, 2, device=device)
            self.dof_vel_limits = torch.zeros(0, device=device)
            self.torque_limits = torch.zeros(0, device=device)
            self._dof_limit_properties = self.dof_pos_limits, self.dof_vel_limits, self.torque_limits
            return

        limits = _joint_limits(self.backend, self._robot, self.dof_ids, device)
        if self.backend.is_isaaclab3:
            overrides = resolve_dof_properties(self.robot_config)
            for values, configured in ((limits[1], overrides.velocity), (limits[2], overrides.effort)):
                for name, value in configured.items():
                    values[self.robot_config.dof_names.index(name)] = value
        self._dof_limit_properties = limits
        self.dof_pos_limits, self.dof_vel_limits, self.torque_limits = self._dof_limit_properties

    def _initialize_object_joints(self) -> None:
        """Cache each articulated object's joint limits and start its joints and drive targets at the defaults."""
        for name in self.scene_config.articulated_objects:
            articulation, joint_ids = self.articulated_objects[name], self._object_joint_ids[name]
            self._object_dof_limit_properties[name] = _joint_limits(
                self.backend, articulation, joint_ids, self.sim_device
            )
            if self.backend.uses_newton:
                obj = self.scene_config.articulated_objects[name]
                damping = resolve_dof_properties(obj, label=object_label(name)).damping
                if damping:
                    ids = [joint_ids[obj.dof_names.index(dof)] for dof in damping]
                    values = torch.tensor(list(damping.values()), device=self.sim_device, dtype=torch.float32)
                    articulation.write_joint_viscous_friction_coefficient_to_sim_index(
                        joint_viscous_friction_coeff=values.expand(self.num_envs, -1).contiguous(), joint_ids=ids
                    )
            defaults = self.object_default_dof_pos(name).expand(self.num_envs, -1).contiguous()
            self.backend.write_joint_position(articulation, defaults, joint_ids, None)
            self.backend.write_joint_velocity(articulation, torch.zeros_like(defaults), joint_ids, None)
            if self.backend.is_isaaclab3:
                articulation.actuators.target_command.set_position_index(value=defaults, joint_ids=joint_ids)
            else:
                articulation.set_joint_position_target(defaults, joint_ids=joint_ids)

    def get_object_dof_limits_properties(self, name: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """See base class; cached at environment creation like the robot's."""
        return self._object_dof_limit_properties[name]

    def find_rigid_body_indice(self, body_name: str) -> int:
        """Return the canonical body-observation index; raise ``ValueError`` for an unknown name."""
        return self.body_names.index(body_name)

    def _collect_spawned_actors(
        self,
    ) -> tuple[torch.Tensor, list[tuple[str, bool, torch.Tensor, torch.Tensor | None]]]:
        """IsaacSim describes WORLD poses (env_origins added). Every spawned actor has its own
        handle in :attr:`object_handles`: standalone rigid and articulated objects AND multi-body
        scene-file bodies (1->N, named ``{file}_{body}``). An actor is static if its standalone ``fixed`` flag
        is set or it is in ``scene_file_static_names`` (the file marked it kinematic); otherwise
        free.
        """
        # Robot: config base pose [position, orientation_xyzw] with env_origins added (world coordinates).
        init_pose = self.robot_config.init_state.root_state_list()[:7]
        robot_pose = torch.tensor(init_pose, device=self.sim_device, dtype=torch.float32).repeat(self.num_envs, 1)
        robot_pose[:, :3] += self.scene.env_origins

        static_names = self.scene_config.static_object_names(self.scene_file_static_names)
        # The handles also hold scene-file (1->N) bodies, which have no standalone config. Map name ->
        # config so each spawned body can look up its configured velocity (None for scene-file bodies;
        # zero for fixed bodies, enforced by ObjectConfig).
        cfg_by_name = self.scene_config.objects
        names = list(self.object_handles)
        items = []
        if names:
            # Per-env world poses for every object, reshaped to [n, num_envs, 7] (rows are
            # obj-major then env, matching get_actor_initial_poses' ordering). Registering the full
            # per-env block (not env 0 repeated) keeps a static body's registry pose at its true
            # per-env world position, so its read-back matches where the clone actually sits.
            per_env = self.get_actor_initial_poses(names).view(len(names), self.num_envs, 7)
            for name, poses in zip(names, per_env):
                obj = cfg_by_name.get(name)
                velocity = (
                    torch.tensor(
                        [*obj.linear_velocity, *obj.angular_velocity], device=self.sim_device, dtype=torch.float32
                    )
                    .unsqueeze(0)
                    .repeat(self.num_envs, 1)
                    if obj is not None
                    else None
                )
                items.append((name, name in static_names, poses, velocity))
        return robot_pose, items

    def prepare_sim(self) -> None:
        # Wait until play so rigid object collections are initialized
        self._register_scene_assets()
        sensor_setup.initialize_sensors(self)

        self._register_state()

        # Create state adapter after object registry and robot state are set
        self._state_adapter = IsaacSimStateAdapter(
            device=self.sim_device,
            object_registry=self.object_registry,
            objects=self.object_handles,
            robot=self._robot,
            state=self.state,
            backend=self.backend,
        )

        # Unified all-actors view: routes [indices] reads/writes through
        # get/set_actor_states_by_index, which delegate to the state adapter.
        self.all_root_states = UnifiedRootStatesView(self)

        self.contact_recorder = ContactSubstepRecorder(
            self.hooks,
            lambda: self.contact_forces,
            self.num_envs,
            self.simulator_config.sim.control_decimation_steps,
            self.num_bodies,
            self.sim_device,
            enabled=self.simulator_config.record_contact_history,
        )

        # Initialize virtual gantry system after object registry setup
        # Initialize virtual gantry using config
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

        # Setup video recording after scene is ready
        if self.video_recorder:
            self.video_recorder.register_hooks(self.hooks)
            self.video_recorder.setup_recording()

        # Initialize acceleration tensors ONLY if bridge is enabled
        if self.simulator_config.bridge.enabled:
            logger.info("Bridge enabled: initializing acceleration computation tensors")
            # Differentiated by each physics step; served read-only.
            self._dof_acc = torch.zeros(self.num_envs, self.num_dof, device=self.sim_device)
            self.prev_dof_vel = torch.zeros(self.num_envs, self.num_dof, device=self.sim_device)
            self._base_linear_acc = torch.zeros(self.num_envs, 3, device=self.sim_device)
            self.prev_base_lin_vel = torch.zeros(self.num_envs, 3, device=self.sim_device)
            self.state.register("dof_acc", lambda: self._dof_acc, stale_with=(DERIVED,), stales=())
            self.state.register("base_linear_acc", lambda: self._base_linear_acc, stale_with=(DERIVED,), stales=())
            self.hooks.add(Phase.POST_STEP, self._update_bridge_accelerations, name="isaacsim.bridge_accelerations")
        else:
            logger.debug("Bridge disabled: skipping acceleration computation tensors")

        # Apply each free object's configured initial velocity now that the scene is played and
        # the state adapter is live. Pose is already set at spawn (InitialStateCfg), so re-writing
        # it (merged with the velocity) is a cheap round-trip; set_actor_states wants the full 13-vector.
        free_names = self.object_registry.get_names_by_type(ObjectType.INDIVIDUAL)
        if free_names and self.num_envs > 0:
            env_ids = torch.arange(self.num_envs, device=self.sim_device)
            poses = self.get_actor_initial_poses(free_names, env_ids)  # [n*num_envs, 7]
            vels = self.get_actor_initial_velocities(free_names, env_ids)  # [n*num_envs, 6]
            self.set_actor_states(free_names, env_ids, torch.cat([poses, vels], dim=1))

    def _register_state(self) -> None:
        """Register the robot and object state tensors as lazy reads of the Isaac Lab buffers.

        Isaac Lab replaces these buffers on update. Body quantities are separate reads because reading
        body link velocity makes PhysX copy body COMs to the host.
        """
        data = self._robot.data
        static_names = set(self.object_registry.static_names())
        self.state.device = self.sim_device
        # The robot and joint writers call the Isaac Lab handles, which write to PhysX immediately.
        joint_ids = torch.tensor(self.dof_ids, dtype=torch.long, device=self.sim_device)

        def env_ids_for(rows: torch.Tensor) -> torch.Tensor | None:
            """``None``, Isaac Lab's all-environments path, when every row is written."""
            return None if rows.numel() == self.num_envs else rows

        def write_robot_root_states(rows: torch.Tensor, root: torch.Tensor) -> None:
            if "robot" in static_names:
                self._state_adapter.write_robot_root_states(root[rows], rows)
                return
            env_ids = env_ids_for(rows)
            source = root if env_ids is None else root[rows]
            if self.backend.is_isaaclab3:
                self.backend.write_root_state(self._robot, source, env_ids)
            else:
                self._robot.write_root_state_to_sim(fullstate_xyzw_to_wxyz(source), env_ids=env_ids)

        def joint_writer(
            asset: Articulation, write: Callable[..., None], ids: torch.Tensor
        ) -> Callable[[torch.Tensor, torch.Tensor], None]:
            def flush(rows: torch.Tensor, values: torch.Tensor) -> None:
                env_ids = env_ids_for(rows)
                write(asset, values if env_ids is None else values[rows], ids, env_ids)

            return flush

        self.state.register(
            "robot_root_states",
            lambda: self.backend.root_state(self._robot),
            write=write_robot_root_states,
            stale_with=(STATE,),
            stales=(DERIVED,),
        )
        self.state.register(
            "dof_pos",
            Columns(lambda: self.backend.tensor(data.joint_pos), self.dof_ids),
            write=joint_writer(self._robot, self.backend.write_joint_position, joint_ids),
            stale_with=(STATE,),
            stales=(DERIVED,),
        )
        self.state.register(
            "dof_vel",
            Columns(lambda: self.backend.tensor(data.joint_vel), self.dof_ids),
            write=joint_writer(self._robot, self.backend.write_joint_velocity, joint_ids),
            stale_with=(STATE,),
            stales=(DERIVED,),
        )
        object_names = self.object_state_names
        handles_by_name = self.object_handles
        object_handles = [handles_by_name[name] for name in object_names]
        rigid_columns = [column for column, name in enumerate(object_names) if name in self.scene.rigid_objects]
        rigid_handles = [object_handles[column] for column in rigid_columns]
        articulated_columns = [
            (column, name) for column, name in enumerate(object_names) if name in self.articulated_objects
        ]
        static_columns = [column for column, name in enumerate(object_names) if name in static_names]
        rigid_names = [object_names[column] for column in rigid_columns]
        free_columns = torch.tensor(
            [column for column, name in enumerate(rigid_names) if name not in static_names],
            device=self.sim_device,
            dtype=torch.long,
        )

        def read_object_root_states() -> torch.Tensor:
            if not object_handles:
                return torch.empty(self.num_envs, 0, 13, device=self.sim_device)
            return torch.stack([self.backend.root_state(handle) for handle in object_handles], 1)

        batched: list[Any] = []  # [view, cached buffers], built on the first write

        def batched_object_view() -> list[Any]:
            """One PhysX view over every rigid object, object-major, and every cached buffer of their Isaac Lab data."""
            if batched:
                return batched
            from isaaclab.utils.buffers import TimestampedBuffer
            from isaacsim.core.simulation_manager import SimulationManager

            paths = [path for handle in rigid_handles for path in handle.root_physx_view.prim_paths]
            view = SimulationManager.get_physics_sim_view().create_rigid_body_view(paths)
            one_body_each = all(handle.root_physx_view.count == self.num_envs for handle in rigid_handles)
            if not one_body_each or list(view.prim_paths) != paths:
                raise RuntimeError("Batched object writes need one body per object per environment, in view order")
            buffers = []
            for handle in rigid_handles:
                cached = [value for value in vars(handle.data).values() if isinstance(value, TimestampedBuffer)]
                if not cached:
                    raise RuntimeError(f"Isaac Lab data of {type(handle).__name__} has no cached buffers to refresh")
                buffers.extend(cached)
            batched.extend((view, buffers))
            return batched

        def write_object_root_states(rows: torch.Tensor, states: torch.Tensor) -> None:
            if not object_handles:
                return
            if static_columns and torch.any(states[rows][:, static_columns, 7:13] != 0):
                raise ValueError("Cannot set nonzero root velocity for static actors.")
            if self.backend.is_isaaclab3:
                for column, name in enumerate(object_names):
                    self._state_adapter.write_object_states(name, states[rows, column], rows)
                return
            for column, name in articulated_columns:
                self._state_adapter.write_object_states(name, states[rows, column], rows)
            if not rigid_handles:
                return
            view, buffers = batched_object_view()
            rigid_states = states[:, rigid_columns]
            flat = rigid_states.transpose(0, 1).reshape(-1, 13)  # PhysX applies only the rows in indices
            indices = (torch.arange(len(rigid_handles), device=rows.device)[:, None] * self.num_envs + rows).flatten()
            view.set_transforms(flat[:, :7].contiguous(), indices=indices)
            if free_columns.numel():
                velocity_indices = (free_columns[:, None] * self.num_envs + rows).flatten()
                view.set_velocities(flat[:, 7:].contiguous(), indices=velocity_indices)
            # Written behind Isaac Lab's back, so its cached reads must come from PhysX again.
            for buffer in buffers:
                buffer.timestamp = -1.0

        self.state.register(
            "object_root_states",
            read_object_root_states,
            write=write_object_root_states,
            stale_with=(STATE,),
            stales=(DERIVED,),
        )
        for name, joint_ids_list in self._object_joint_ids.items():
            articulation = self.articulated_objects[name]
            object_joint_ids = torch.tensor(joint_ids_list, dtype=torch.long, device=self.sim_device)
            for field, read_joints, write_joints in (
                (
                    "object_dof_pos",
                    lambda a=articulation: self.backend.tensor(a.data.joint_pos),
                    self.backend.write_joint_position,
                ),
                (
                    "object_dof_vel",
                    lambda a=articulation: self.backend.tensor(a.data.joint_vel),
                    self.backend.write_joint_velocity,
                ),
            ):
                self.state.register(
                    f"{field}/{name}",
                    Columns(read_joints, joint_ids_list),
                    write=joint_writer(articulation, write_joints, object_joint_ids),
                    stale_with=(STATE,),
                    stales=(DERIVED,),
                )
        self.state.register("contact_forces", self._robot_contact_forces, stale_with=(DERIVED,), stales=())
        link_groups = [("", self._robot, self.body_ids)]
        link_groups += [
            (f"/{name}", self.articulated_objects[name], ids) for name, ids in self._object_body_ids.items()
        ]
        for suffix, asset, ids in link_groups:
            for field, source in zip(RIGID_BODY_STATE_FIELDS, _link_state_sources(self.backend, asset), strict=True):
                self.state.register(f"{field}{suffix}", Columns(source, ids), stale_with=(DERIVED,), stales=())

    def _robot_contact_forces(self) -> torch.Tensor:
        """Sensor forces in robot body order, (num_envs, num_bodies, 3). The contact sensor's body
        ordering differs from the robot's, so every reader must go through this gather."""
        return self.backend.contact_forces(self.contact_sensor, self.simulator_config.sim)[
            :, self._contact_to_robot_body_ids
        ]

    def apply_position_targets_at_dof(
        self, position_targets: torch.Tensor, dof_indices: list[int] | None = None
    ) -> None:
        # Like apply_torques_at_dof: a subset (dof_indices) leaves the other joints' targets to their owner.
        joint_ids = self.dof_ids if dof_indices is None else [self.dof_ids[i] for i in dof_indices]
        if self.backend.is_isaaclab3:
            self._robot.actuators.target_command.set_position_index(value=position_targets, joint_ids=joint_ids)
        else:
            self._robot.set_joint_position_target(position_targets, joint_ids=joint_ids)

    def apply_torques_at_dof(self, torques: torch.Tensor, dof_indices: list[int] | None = None) -> None:
        _set_effort_targets(self.backend, self._robot, self.dof_ids, torques, dof_indices)

    def apply_object_torques(self, name: str, torques: torch.Tensor, dof_indices: list[int] | None = None) -> None:
        """See base class. The object's implicit drives take the torques as feed-forward efforts."""
        _set_effort_targets(
            self.backend, self.articulated_objects[name], self._object_joint_ids[name], torques, dof_indices
        )

    def draw_debug_viz(self) -> None:
        if self.virtual_gantry:
            self.virtual_gantry.draw_debug()

    def _advance_substep(self) -> None:
        self._sim_step_counter += 1
        with self.state.mutation(STATE):
            if self.kinematic_playback:
                # sim.current_time does not advance.
                self._forward_kinematics()
            else:
                # Buffers external forces onto the articulation / object handles; write_data_to_sim()
                # below flushes them into PhysX before sim.step().
                self.flush_external_wrench()
                self.scene.write_data_to_sim()
                # Physics: exactly one step, never through the renderer. sim.step(render=True) falls
                # through to a bare app.update() in isaacsim.core, which also runs the physics engine
                # on the app clock — sim time ran ~3x too fast whenever a camera/GUI was active.
                self.sim.step(render=False)

            # update buffers at sim
            self.scene.update(dt=1.0 / self.simulator_config.sim.fps)

    def _update_bridge_accelerations(self) -> None:
        """Finite-difference joint and base linear accelerations for the bridge, once per physics step."""
        self._dof_acc.copy_((self.dof_vel - self.prev_dof_vel) / self.sim_dt)
        self.prev_dof_vel = self.dof_vel.clone()
        current_base_vel = self.robot_root_states[:, 7:10]
        self._base_linear_acc.copy_((current_base_vel - self.prev_base_lin_vel) / self.sim_dt)
        self.prev_base_lin_vel = current_base_vel.clone()

    def _forward_kinematics(self) -> None:
        self.scene.write_data_to_sim()
        # Body and camera poses match the written state without advancing physics.
        self.backend.forward_kinematics(self.sim, self._robot)

    def _write_external_wrench_native(self, targets: list[WrenchTarget]) -> None:
        """Set world-frame wrenches on the robot articulation and object RigidObjects.

        The backend converts Lab 2's body-local buffers or submits world-frame inputs to Lab 3's
        instantaneous composer. Only write_cols participates, preserving other writers' bodies.
        scene.write_data_to_sim() flushes these inputs before the physics step.
        """
        dev = self.sim_device
        # Runs every physics substep with a stable body set: cache the resolved id lists/tensors.
        if not hasattr(self, "_wrench_id_cache"):
            self._wrench_env_ids_all = torch.arange(self.num_envs, device=dev)
            self._wrench_id_cache: dict[tuple[str, tuple[int, ...]], tuple[list[int], torch.Tensor]] = {}
        for target in targets:
            # Robot: the articulation, holosoma body columns mapped to raw isaaclab ids.
            # Object: its RigidObject or articulated-object handle, body 0 (the root link).
            handle = self._robot if target.is_robot else self.object_handles[target.actor_name]
            cols = target.write_cols
            key = (target.actor_name, tuple(cols))
            if key not in self._wrench_id_cache:
                ids = [self.body_ids[col] for col in cols] if target.is_robot else [0]
                self._wrench_id_cache[key] = (ids, torch.tensor(ids, device=dev))
            ids, ids_t = self._wrench_id_cache[key]
            wrench = target.wrench.to(device=dev, dtype=torch.float32)[:, cols, :]  # [num_envs, n_cols, 6]
            self.backend.write_external_wrench(handle, wrench, ids_t, self._wrench_env_ids_all)

    def setup_viewer(self) -> None:
        self.viewer = self.viewport_camera_controller

        # Initialize commands tensor if not already done
        if not hasattr(self, "commands"):
            self.commands = torch.zeros((self.training_config.num_envs, 12), device=self.sim_device)

        # Set up viewer input (owns the carb.input subscription for its lifetime)
        if self.viewport_camera_controller is not None:
            self.viewer_input = ViewerInputController(self)

    def render(self, sync_frame_time: bool = True) -> None:
        self._render_frame()
        self._viewer_render_step = self._sim_step_counter

    def render_for_sensors(self) -> None:
        """Render Isaac Sim 5 sensors unless the viewer already rendered this physics step.

        The skip keys on the physics step only: state written after that render without a physics
        step (pose writes, ``forward_kinematics``) does not show until the next render.
        Isaac Sim 6 prepares SDK camera batches separately from the viewer.
        """
        if self.backend.requires_viewer_scene_update and self._viewer_render_step != self._sim_step_counter:
            self._render_frame()

    def _render_frame(self) -> None:
        self.backend.render(self.sim)
        if self.debug_viz_enabled:
            self.clear_lines()
            self.draw_debug_viz()

    # debug visualization - delegate to draw adapter
    def clear_lines(self) -> None:
        """Delegate to draw adapter."""
        from holosoma.utils.draw import clear_lines

        clear_lines(self)

    def draw_sphere(
        self, pos: torch.Tensor, radius: float, color: torch.Tensor, env_id: int, pos_id: int | None
    ) -> None:
        """Delegate to draw adapter."""
        from holosoma.utils.draw import draw_sphere

        draw_sphere(self, pos, radius, color, env_id, pos_id)

    def draw_line(self, start_point: torch.Tensor, end_point: torch.Tensor, color: torch.Tensor, env_id: int) -> None:
        """Delegate to draw adapter."""
        from holosoma.utils.draw import draw_line

        draw_line(self, start_point, end_point, color, env_id)

    def get_actor_indices(self, names: str | ActorNames, env_ids: EnvIds | None = None) -> ActorIndices:
        """See base class."""
        return self.object_registry.get_object_indices(names, env_ids)

    def get_actor_states_by_index(self, indices: ActorIndices) -> ActorStates:
        """See base class.

        Delegates to the state adapter (resolve indices -> per-object read -> wxyz->xyzw ->
        concatenated [N, 13]). Does not index ``all_root_states``, which would recurse.
        """
        return self._state_adapter.get_states_by_index(indices)

    def set_actor_states_by_index(self, indices: ActorIndices, states: ActorStates, write_updates: bool = True) -> None:
        """See base class.

        Delegates to the state adapter (xyzw->wxyz, per-object pose/velocity write, sets the dirty
        flag). ``write_updates=True`` (default) flushes via :meth:`write_state_updates`
        (``scene.write_data_to_sim``); ``False`` defers for batching.
        """
        with self.state.mutation(STATE):
            self._state_adapter.write_states_by_index(indices, states)
        if write_updates:
            self.write_state_updates()

    def get_actor_states(self, names: ActorNames, env_ids: EnvIds) -> ActorStates:
        """See base class."""
        if not names or (env_ids is not None and len(env_ids) == 0):
            return torch.empty(0, 13, device=self.sim_device)
        return self.get_actor_states_by_index(self.get_actor_indices(names, env_ids))

    def set_actor_states(
        self, names: ActorNames, env_ids: EnvIds, states: ActorStates, write_updates: bool = True
    ) -> None:
        """See base class.

        ``write_updates=True`` (default) syncs immediately; pass ``False`` to batch several writes
        and flush once with :meth:`write_state_updates`.
        """
        if not names or (env_ids is not None and len(env_ids) == 0):
            return  # uniform no-op on empty input, matching get_actor_states / MuJoCo
        self.set_actor_states_by_index(self.get_actor_indices(names, env_ids), states, write_updates)

    def get_actor_initial_poses(self, names: ActorNames, env_ids: EnvIds | None = None) -> ActorPoses:
        """See base class."""
        if not names:
            return torch.empty(0, 7, device=self.sim_device, dtype=torch.float32)

        # Determine which environments to use
        if env_ids is None:
            num_envs = getattr(self, "num_envs", self.scene.num_envs)
            env_ids = torch.arange(num_envs, device=self.sim_device)

        # Get base poses for each object (one per object)
        handles = self.object_handles
        base_poses = []
        for obj_name in names:
            if obj_name == "robot":
                # Config base pose [x,y,z,qx,qy,qz,qw]
                init_pose = self.robot_config.init_state.root_state_list()[:7]
                base_poses.append(torch.tensor(init_pose, device=self.sim_device, dtype=torch.float32))

            elif obj_name in handles:
                pose = self.backend.default_root_pose(handles[obj_name])[0]
                base_poses.append(pose)

            else:
                available_objects = ["robot", *handles]
                raise KeyError(f"Object '{obj_name}' not found. Available: {available_objects}")

        base_poses_tensor = torch.stack(base_poses)  # [n, 7], env-independent config pose

        # Expand to per-env world poses, adding each env's origin to the position so the rows are
        # true world coordinates the registry stores. IsaacLab's default_root_state carries
        # the config pose without env origins; the spread comes from scene.env_origins (the
        # terrain/cloner grid every other placement path uses). Row order matches the registry:
        # [obj0_env0, obj0_env1, ..., obj1_env0, ...].
        env_origins = self.scene.env_origins[env_ids]  # [len(env_ids), 3]
        poses = base_poses_tensor.repeat_interleave(len(env_ids), dim=0)  # [n*len(env_ids), 7]
        poses[:, :3] += env_origins.repeat(len(names), 1)
        return poses

    def get_actor_initial_velocities(self, names: ActorNames, env_ids: EnvIds | None = None) -> torch.Tensor:
        """Get initial velocities for actors (the sibling of get_actor_initial_poses).

        Returns [len(names) * len(env_ids), 6] world-frame [vx,vy,vz,wx,wy,wz], same row order as
        get_actor_initial_poses (so the two concatenate into the 13-vector set_actor_states wants).
        """
        if not names:
            return torch.empty(0, 6, device=self.sim_device, dtype=torch.float32)

        if env_ids is None:
            num_envs = getattr(self, "num_envs", self.scene.num_envs)
            env_ids = torch.arange(num_envs, device=self.sim_device)

        return self.object_registry.get_initial_velocities_batch(names, env_ids)

    def _get_object_states(self, object_name: str, env_ids: torch.Tensor) -> torch.Tensor:
        """Get object states for any object type - delegates to state adapter.

        Parameters
        ----------
        object_name : str
            Name of the object to query
        env_ids : torch.Tensor
            Environment IDs to query, shape [num_envs], dtype torch.long

        Returns
        -------
        torch.Tensor
            Object states [len(env_ids), 13] containing position, quaternion, and velocities
            in xyzw format (converted by state adapter)
        """
        return self._state_adapter.get_object_states(object_name, env_ids)

    def _write_object_state_unified(self, object_name: str, states: torch.Tensor, env_ids: torch.Tensor) -> None:
        """Write object states for any object type - delegates to state adapter."""
        self._state_adapter.write_object_states(object_name, states, env_ids)

    def _physics_time(self) -> float:
        """The IsaacSim simulation clock in seconds (used by ``time()`` outside kinematic mode)."""
        return self.backend.physics_time(self.sim)

    def get_dof_forces(self, env_id: int | None = 0) -> torch.Tensor:
        """Get DOF forces for a specific environment.

        This method provides access to measured joint forces. For IsaacSim,
        joint forces are computed from applied torques since direct force
        sensing is not available.

        Args:
            env_id: Environment index (default: 0); ``None`` for every environment

        Returns:
            torch.Tensor: Tensor of shape [num_dof] (``[num_envs, num_dof]`` for ``env_id=None``) with computed
            joint forces

        Note:
            IsaacSim has no DOF force sensor infrastructure.
            This implementation returns the applied torques as an approximation.
            For actual force sensing, consider using contact sensors or force/torque sensors.
        """
        # IsaacSim has no direct DOF force sensors
        # Return the applied torques (which are the commanded forces)
        # This matches the bridge's usage pattern where forces are used for feedback
        if not hasattr(self._robot, "data"):
            logger.warning(
                "DOF forces not directly available in IsaacSim. "
                "Returning zeros. For force feedback, the bridge will use commanded torques."
            )
            shape = (self.num_dof,) if env_id is not None else (self.num_envs, self.num_dof)
            return torch.zeros(shape, device=self.sim_device)

        # Get applied torques which represent the forces being applied to joints
        return _joint_columns(self.backend.applied_effort(self._robot), self.dof_ids, env_id)

    def joint_handle(self, target: str) -> tuple[Articulation, list[int]]:
        """``(articulation, joint ids)`` of ``target``'s DOFs, in its DOF order.

        ``target`` is ``"robot"`` or an articulated object's name.
        """
        if target == "robot":
            return self._robot, list(self.dof_ids)
        self.articulation_dof_names(target)  # validates the name
        return self.articulated_objects[target], self._object_joint_ids[target]

    def get_object_dof_forces(self, name: str, env_id: int | None = 0) -> torch.Tensor:
        """See base class; reads the effort targets.

        An object's applied torque would also hold its drives' spring and damping, which MuJoCo's motor forces exclude.
        """
        asset = self.articulated_objects[name]
        targets = (
            asset.actuators.target_command.effort.torch if self.backend.is_isaaclab3 else asset.data.joint_effort_target
        )
        return _joint_columns(targets, self._object_joint_ids[name], env_id)

    def write_state_updates(self) -> None:
        """See base class.

        IsaacSim-specific notes:
        - Uses IsaacLab's scene.write_data_to_sim() for efficient batch synchronization
        - Only performs sync if state adapter indicates dirty state (performance optimization)
        """
        self.state.flush_writes()
        if not self._state_adapter.is_dirty():
            logger.debug("No object state changes to sync")
            return

        logger.debug("Syncing object state changes to simulation")

        # Single call to sync all object state changes
        self.backend.write_scene_data(self.sim, self.scene)

        # Clear dirty flag via state adapter
        self._state_adapter.clear_dirty()

        logger.debug("All object state changes synced to simulation")
