"""Isaac Sim 6.3 native API through Isaac Lab 3.1.

See Isaac Lab's migrating.rst, how-to/cloning.rst and how-to/proxy_array.rst.
Lab 3 already uses Holosoma's XYZW convention and cached zero-copy Torch views.
"""

from __future__ import annotations

from contextlib import ExitStack
from collections.abc import Callable
from dataclasses import asdict
from argparse import Namespace
from typing import Any

from holosoma.config_types.simulator import IsaacLab3Config

from .base import IsaacLabBackendAdapter
from .physics_engines import NewtonEngine, OvPhysxEngine, PhysxEngine


_RUNTIME = ExitStack()
"""Keep launched runtimes alive for the process, even when callers discard the app."""

# The launcher and simulator construct separate adapters in the same process.
_LAUNCH_CONFIG: Namespace | None = None


def _clear_launch_config() -> None:
    global _LAUNCH_CONFIG
    _LAUNCH_CONFIG = None


# Lab 3 removed --rendering_mode. Preserve explicit Holosoma presets using the
# RTX settings from Lab 2's apps/rendering_modes/{performance,balanced,quality}.kit.
# These are native Kit settings, also exposed by IsaacRtxRendererGlobalSettingsCfg.
_RTX_PRESETS = {
    "/rtx/translucency/enabled": (False, False, True),
    "/rtx/reflections/enabled": (False, False, True),
    "/rtx/reflections/denoiser/enabled": (False, True, True),
    "/rtx/directLighting/sampledLighting/enabled": (False, True, True),
    "/rtx/sceneDb/ambientLightIntensity": (1.0, 1.0, 1.0),
    "/rtx/shadows/enabled": (True, True, True),
    "/rtx/indirectDiffuse/enabled": (False, False, True),
    "/rtx/indirectDiffuse/denoiser/enabled": (False, True, True),
    "/rtx/ambientOcclusion/enabled": (False, False, True),
    "/rtx/ambientOcclusion/denoiserMode": (1, 1, 0),
    "/rtx/raytracing/subpixel/mode": (0, 0, 1),
    "/rtx/raytracing/cached/enabled": (False, True, True),
    "/rtx-transient/dlssg/enabled": (False, False, False),
    "/rtx-transient/dldenoiser/enabled": (False, True, True),
    "/rtx/post/dlss/execMode": (0, 1, 2),
    "/rtx/pathtracing/maxSamplesPerLaunch": (1000000, 1000000, 1000000),
    "/rtx/viewTile/limit": (1000000, 1000000, 1000000),
}


class IsaacLab3Runtime:
    """Close the retained SDK launch context with the requested exit status."""

    def __init__(self, app: Any = None, *, backend: IsaacLab3Backend | None = None):
        self._holosoma_backend = backend if backend is not None else IsaacLab3Backend()
        self._app = app
        self._closed = False

    def close(self, *, exit_code: int = 0, **kwargs: Any) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._app is None:
                from isaaclab.sim import SimulationContext

                SimulationContext.clear_instance()
        except BaseException as error:
            # Preserve the failure status and release the launchers even when
            # native resource teardown fails before their context exits.
            _RUNTIME.__exit__(type(error), error, error.__traceback__)
            raise
        _RUNTIME.__exit__(SystemExit, SystemExit(exit_code), None)

    def is_running(self) -> bool:
        if self._closed:
            return False
        if self._app is not None:
            return bool(self._app.is_running())
        from isaaclab.sim import SimulationContext

        sim = SimulationContext.instance()
        return sim is None or bool(sim.is_running())

    def __getattr__(self, name: str) -> Any:
        return getattr(self._app, name)


class IsaacLab3Backend(IsaacLabBackendAdapter):
    isaaclab_major = 3
    env_regex_ns = "/World/envs/env_[^/]+"

    def __init__(
        self,
        native: IsaacLab3Config | None = None,
        *,
        rendering: bool = True,
        camera_rendering: bool | None = None,
        video_enabled: bool = False,
    ):
        super().__init__(rendering=rendering, camera_rendering=camera_rendering, video_enabled=video_enabled)
        self.options = native if native is not None else IsaacLab3Config()
        self.physics = {"physx": PhysxEngine, "ovphysx": OvPhysxEngine, "newton": NewtonEngine}[
            self.options.physics_backend
        ]()
        if rendering and self.options.physics_backend == "ovphysx" and self.options.renderer == "isaac_rtx":
            raise ValueError("Isaac RTX requires Kit. Use renderer='ovrtx' or 'newton_warp' with OVPhysX.")
        if rendering and self.physics.uses_kit_physx and self.options.renderer == "ovrtx":
            raise ValueError("OVRTX runs without Kit. Use renderer='isaac_rtx' or 'newton_warp' with Kit PhysX.")

    @property
    def uses_kit(self) -> bool:
        return self.physics.uses_kit_physx or (self._rendering and self.options.renderer == "isaac_rtx")

    @property
    def uses_kit_physx(self) -> bool:
        return self.physics.uses_kit_physx

    @property
    def uses_newton(self) -> bool:
        return self.physics.uses_newton

    def mutable_ray_caster_class(self) -> type[Any]:
        return self.physics.ray_caster_class()

    def world_lidar_mount(self, name: str, position: Any, orientation: Any) -> tuple[str, Any]:
        if not self.physics.lidar_uses_env_root:
            return super().world_lidar_mount(name, position, orientation)
        from isaaclab.sensors import MultiMeshRayCasterCfg

        # Newton represents an environment-root mount as a bodyless site.
        return self.env_regex_ns, MultiMeshRayCasterCfg.OffsetCfg(
            pos=tuple(position), rot=self.config_quat_to_native(orientation)
        )

    @staticmethod
    def tensor(value: Any) -> Any:
        return value.torch

    @staticmethod
    def config_quat_to_native(quat: Any) -> tuple[float, float, float, float]:
        """Config sensor/scene quaternions are WXYZ; Lab 3 takes XYZW."""
        import numpy as np
        from isaaclab.utils.math import convert_quat

        # NumPy scalars make downstream torch.tensor infer float64, while
        # native ray patterns use float32. Config values must be Python floats.
        return tuple(convert_quat(np.asarray(quat), to="xyzw").tolist())

    @staticmethod
    def config_quat_from_native(quat: Any) -> tuple[float, float, float, float]:
        """Convert Lab 3's XYZW scene quaternions to USD's WXYZ convention."""
        import numpy as np
        from isaaclab.utils.math import convert_quat

        return tuple(convert_quat(np.asarray(quat), to="wxyz").tolist())

    @staticmethod
    def quat_from_native(quat: Any) -> Any:
        return quat

    @property
    def stage_utils(self) -> Any:
        from isaaclab.sim.utils import stage as stage_utils

        return stage_utils

    def add_launcher_args(self, parser: Any) -> None:
        if self.uses_kit:
            from .runtime import activate_kit

            # The SDK's argument definitions import KitLauncher, which imports
            # isaacsim. Select its ordinary package before that first import.
            activate_kit()
        from isaaclab.app import add_launcher_args

        add_launcher_args(parser)

    def launch_app(self, args: dict[str, Any] | Namespace, *, sim_config: Any = None) -> Any:
        global _LAUNCH_CONFIG
        if self.uses_kit:
            from .runtime import activate_kit

            # Also cover callers that do not register CLI arguments first.
            activate_kit()
        from isaaclab.app import launch_simulation

        args = vars(args) if isinstance(args, Namespace) else args
        args["require_kit"] = self.uses_kit
        # SDK arguments must select the configured physics engine.
        requested_physics = args.pop("physics", None)
        expected_physics = self.physics.launch_name
        if requested_physics not in (None, expected_physics):
            raise ValueError(
                f"SDK --physics {requested_physics!r} conflicts with configured {expected_physics!r}; "
                "select --simulator.config.sim.isaaclab3.physics-backend instead."
            )
        # Interactive runs use the selected renderer's visualizer.
        if not args.get("headless", False) and args.get("visualizer") is None:
            args["visualizer"] = {"isaac_rtx": "kit", "ovrtx": "newton_rtx", "newton_warp": "newton_gl"}[
                self.options.renderer
            ]
        # Only cameras/movies need a camera renderer. A physics-only run must
        # not initialize OVRTX (or any other unused renderer) at launch.
        renderer = self.renderer_config() if args.get("enable_cameras") or args.get("video") else None
        if not self.uses_kit and (args.get("rendering_mode") is not None or args.get("kit_args")):
            raise ValueError(
                "This run is Kit-less; rendering_mode and kit_args configure the Kit renderer. "
                "Leave them unset, or select Kit PhysX or Isaac RTX rendering with Newton."
            )
        from isaaclab.scene import InteractiveSceneCfg
        from isaaclab.sim import SimulationCfg

        launch_cfg = Namespace(
            sim=SimulationCfg(physics=self.physics_config(sim_config), device=args.get("device") or "cuda:0"),
            scene=InteractiveSceneCfg(num_envs=args.get("num_envs", 1), env_spacing=args.get("env_spacing", 20)),
            renderer=renderer,
        )
        if not self.uses_kit:
            # Movie capture uses native Camera sensors, avoiding the SDK's
            # video-only hook which would automatically start Kit.
            args["video"] = False
            from isaaclab.app import validate_launch

            from .runtime import register_standalone_schemas

            _scan, kit_sources = validate_launch(launch_cfg, args)
            if kit_sources:
                raise ValueError(
                    f"This run is Kit-less; remove Kit launch requirements: {', '.join(kit_sources)}. "
                    "Use renderer='isaac_rtx' with cameras, movies or a viewer when Kit is needed."
                )
            register_standalone_schemas()
        else:
            self._configure_kit_args(args)
        _RUNTIME.enter_context(launch_simulation(launch_cfg, args))
        _LAUNCH_CONFIG = launch_cfg
        _RUNTIME.callback(_clear_launch_config)
        if not self.uses_kit:
            return IsaacLab3Runtime(backend=self)
        import omni.kit.app

        return IsaacLab3Runtime(omni.kit.app.get_app(), backend=self)

    @staticmethod
    def _configure_kit_args(args: dict[str, Any]) -> None:
        # Kit's deferred telemetry CPU-info startup can race native
        # interface initialization. Use Kit's supported serial startup mode.
        telemetry_setting = "/exts/omni.kit.telemetry/skipDeferredStartup"
        kit_args = args.get("kit_args", "")
        rendering_mode = args.pop("rendering_mode", None)
        if rendering_mode is not None:
            mode_index = ("performance", "balanced", "quality").index(rendering_mode)
            preset_args = [f"--{path}={str(values[mode_index]).lower()}" for path, values in _RTX_PRESETS.items()]
            if rendering_mode == "performance":
                preset_args.extend(
                    (
                        "--/rtx/directLighting/sampledLighting/denoisingTechnique=0",
                        "--/rtx/domeLight/upperLowerStrategy=3",
                    )
                )
            # Later caller arguments take precedence over preset defaults.
            kit_args = " ".join((*preset_args, kit_args)).strip()
        if telemetry_setting not in kit_args:
            kit_args = f"{kit_args} --{telemetry_setting}=true".strip()
        args["kit_args"] = kit_args

    def physics_config(self, config: Any = None) -> Any:
        """Build the selected engine's SDK configuration."""
        return self.physics.config(config, self.options)

    def configure_physics_scene(self, sim: Any, config: Any) -> None:
        self.physics.configure_scene(sim, config)

    @staticmethod
    def root_view(asset: Any) -> Any:
        return asset.root_view

    def physics_property(self, asset: Any, name: str) -> Any:
        return self.physics.read_property(asset, name)

    def write_physics_property(self, asset: Any, name: str, value: Any, env_ids: Any) -> None:
        self.physics.write_property(asset, name, value, env_ids)

    @staticmethod
    def restore_initial_articulation_state(asset: Any, env_origins: Any) -> None:
        """Restore configured state after the SDK's startup integration.

        Native PhysX warmup integrates without advancing the public step counter.
        """
        root_pose = asset.data.default_root_pose.torch.clone()
        root_pose[:, :3] += env_origins
        asset.write_root_pose_to_sim_index(root_pose=root_pose)
        if not asset.is_fixed_base:
            asset.write_root_velocity_to_sim_index(root_velocity=asset.data.default_root_vel.torch.clone())
        asset.write_joint_position_to_sim_index(position=asset.data.default_joint_pos.torch.clone())
        asset.write_joint_velocity_to_sim_index(velocity=asset.data.default_joint_vel.torch.clone())
        asset.reset()

    @staticmethod
    def root_state(asset: Any) -> Any:
        import torch

        return torch.cat((asset.data.root_link_pose_w.torch, asset.data.root_com_vel_w.torch), dim=-1)

    @staticmethod
    def default_root_pose(asset: Any) -> Any:
        return asset.data.default_root_pose.torch

    @staticmethod
    def body_quat(asset: Any) -> Any:
        return asset.data.body_link_quat_w.torch

    @staticmethod
    def write_root_pose(asset: Any, pose: Any, env_ids: Any) -> None:
        asset.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=env_ids)

    @staticmethod
    def write_root_velocity(asset: Any, velocity: Any, env_ids: Any) -> None:
        asset.write_root_com_velocity_to_sim_index(root_velocity=velocity, env_ids=env_ids)

    @staticmethod
    def write_joint_position(asset: Any, value: Any, joint_ids: Any, env_ids: Any) -> None:
        asset.write_joint_position_to_sim_index(position=value, joint_ids=joint_ids, env_ids=env_ids)

    @staticmethod
    def write_joint_velocity(asset: Any, value: Any, joint_ids: Any, env_ids: Any) -> None:
        asset.write_joint_velocity_to_sim_index(velocity=value, joint_ids=joint_ids, env_ids=env_ids)

    @staticmethod
    def set_joint_effort(asset: Any, value: Any, joint_ids: Any) -> None:
        shape = (asset.num_instances, len(joint_ids))
        if value.shape != shape:
            # The SDK needs one row per environment, including for a shared command.
            value = value.expand(shape).contiguous()
        asset.actuators.target_command.set_effort_index(value=value, joint_ids=joint_ids)

    @staticmethod
    def applied_effort(asset: Any) -> Any:
        return asset.actuators.applied_effort.torch

    @staticmethod
    def contact_forces(sensor: Any, config: Any) -> Any:
        # The total force includes tangential friction, while the default uses only normal force.
        if config.isaaclab3.contact_force_mode == "total":
            return sensor.data.net_forces_w.torch
        return sensor.data.net_normal_forces_w.torch

    def simulation_config(self, config: Any, device: str) -> Any:
        from isaaclab.sim import SimulationCfg
        from isaaclab.sim.spawners.materials import RigidBodyMaterialBaseCfg

        native = config.isaaclab3
        return SimulationCfg(
            dt=1.0 / config.fps,
            render_interval=config.control_decimation_steps,
            device=device,
            use_fabric=native.use_fabric,
            create_stage_in_memory=native.create_stage_in_memory,
            use_newton_actuators=native.use_newton_actuators,
            physics=self.physics_config(config),
            physics_material=RigidBodyMaterialBaseCfg(static_friction=1.0, dynamic_friction=1.0, restitution=0.0),
            visualizer_cfgs=list(_LAUNCH_CONFIG.sim.visualizer_cfgs) if _LAUNCH_CONFIG is not None else [],
        )

    def configure_scene_cameras(self, scene_cfg: Any) -> None:
        if _LAUNCH_CONFIG is None:
            return
        from isaaclab.sensors import CameraCfg

        # Lab 3.1 declares the viewer's OVRTX camera while resolving the launch.
        for name, config in vars(_LAUNCH_CONFIG.scene).items():
            if isinstance(config, CameraCfg):
                setattr(scene_cfg, name, config)

    @staticmethod
    def stage_context(sim: Any) -> Any:
        from isaaclab.sim import use_stage

        return use_stage(sim.stage)

    @staticmethod
    def register_scene(sim: Any, scene: Any) -> None:
        sim.register_interactive_scene(scene)

    def write_scene_data(self, sim: Any, scene: Any) -> None:
        super().write_scene_data(sim, scene)
        self.physics.after_scene_write(sim)

    def prepare_scene(self, scene: Any) -> None:
        from isaaclab import cloner
        from isaaclab.assets import AssetBaseCfg
        from ..scene_fixtures import TERRAIN_PRIM_PATH

        physics_context = self.physics.replication_context()
        contexts: tuple[Any, ...] = (cloner.UsdReplicateContext, physics_context)
        if self._rendering and self.options.renderer == "ovrtx":
            from isaaclab_ov.cloner import OvrtxReplicateContext

            contexts += (OvrtxReplicateContext,)
        elif self._rendering and self.options.renderer == "newton_warp" and not self.uses_newton:
            from isaaclab_newton.cloner import NewtonReplicateContext

            # Warp's render-only Newton model must include the same scene subtree.
            contexts += (NewtonReplicateContext,)
        root = AssetBaseCfg(prim_path=scene.env_regex_ns, cloning_contexts=contexts)
        # The shared terrain lives outside every env subtree. Declare it as a
        # separate clone-plan source for physics and rendering.
        ground = AssetBaseCfg(prim_path=TERRAIN_PRIM_PATH, cloning_contexts=contexts)
        cloner.clone_plan_from_env_0(scene.cfg.clone_cfg, (root, ground), scene.num_envs, scene.cfg.env_spacing)

    @staticmethod
    def clone_environments(scene: Any) -> None:
        from isaaclab import cloner

        cloner.replicate(scene.clone_plan, replicate_physics=scene.cfg.replicate_physics)

    @staticmethod
    def has_gui(sim: Any) -> bool:
        return bool(sim.has_gui)

    @staticmethod
    def is_rendering(sim: Any) -> bool:
        return bool(sim.is_rendering)

    @staticmethod
    def physics_time(sim: Any) -> float:
        # PhysxManager leaves the shared manager clock at zero in Lab 3.
        # The public counter advances only on SimulationContext.step, so
        # rendering does not change Holosoma's fixed-timestep physics clock.
        return float(sim.get_physics_step_count() * sim.get_physics_dt())

    @staticmethod
    def forward_kinematics(sim: Any, asset: Any) -> None:
        sim.forward()

    @staticmethod
    def write_external_wrench(asset: Any, wrench: Any, body_ids: Any, env_ids: Any) -> None:
        if getattr(asset, "is_world_fixed", False):
            # Exact world attachment has no generalized coordinates to force.
            return
        # Instantaneous composers are cleared by write_data_to_sim each step.
        # World-frame input avoids a quaternion rotation/allocation here, and
        # preserves forces other writers put in the permanent composer.
        asset.instantaneous_wrench_composer.add_forces_and_torques_index(
            forces=wrench[..., :3],
            torques=wrench[..., 3:],
            env_ids=env_ids,
            body_ids=body_ids,
            is_global=True,
        )

    def create_camera_cfg(self, *, offset_position: Any, offset_orientation: Any, **kwargs: Any) -> Any:
        from isaaclab.sensors import CameraCfg

        projection = getattr(kwargs.get("spawn"), "projection_type", "pinhole")
        if self.options.renderer == "newton_warp" and projection != "pinhole":
            raise ValueError(
                f"Warp cameras do not support Holosoma's USD {projection!r} projection. "
                "Choose renderer='isaac_rtx' for these fisheye models."
            )
        return CameraCfg(
            offset=CameraCfg.OffsetCfg(
                pos=offset_position, rot=self.config_quat_to_native(offset_orientation), convention="opengl"
            ),
            renderer_cfg=self.renderer_config(),
            **kwargs,
        )

    def renderer_config(self) -> Any:
        """Declare the camera renderer both at launch and at sensor construction."""
        settings = {name: value for name, value in asdict(self.options.renderer_options).items() if value is not None}
        if self.options.renderer != "newton_warp" and settings:
            name = next(iter(settings))
            raise ValueError(
                f"isaaclab3.renderer_options.{name} is Warp-only; selected renderer is {self.options.renderer!r}."
            )
        if self.options.renderer == "ovrtx":
            from isaaclab_ov.renderers import OVRTXRendererCfg

            return OVRTXRendererCfg()
        if self.options.renderer == "newton_warp":
            from isaaclab_newton.renderers import NewtonWarpRendererCfg

            if self.uses_newton:
                return NewtonWarpRendererCfg(
                    class_type="holosoma.simulator.isaacsim.backends.newton_warp_renderer:HolosomaNewtonWarpRenderer",
                    **settings,
                )
            return NewtonWarpRendererCfg(**settings)
        from isaaclab_isaacsim.renderers import IsaacRtxRendererCfg

        return IsaacRtxRendererCfg()

    def has_viewport(self, sim: Any) -> bool:
        # The native OVRTX visualizer owns its view; Kit's post-update camera
        # controller and keyboard subscriptions apply only to the Kit viewport.
        return self.uses_kit and super().has_viewport(sim)

    @property
    def material_channels(self) -> tuple[str, ...]:
        return self.physics.material_channels

    def camera_depth(self, value: Any) -> Any:
        """Normalize native camera misses before Holosoma's shared depth policy."""
        depth = self.tensor(value)
        if self.options.renderer == "newton_warp":
            import torch

            return torch.where(depth == 0, torch.inf, depth)
        return depth

    @staticmethod
    def create_camera(cfg: Any) -> Any:
        from isaaclab.sensors import Camera

        return Camera(cfg)

    @property
    def shared_camera_rendering(self) -> bool:
        """RTX renderers submit a stable full batch; Warp can render due cameras alone."""
        return self.options.renderer in ("ovrtx", "isaac_rtx")

    def refresh_cameras(self, cameras: list[Any], *, force: bool = False) -> None:
        if not cameras:
            return
        from isaaclab.sensors import SensorBase

        if force:
            # Lab 3.1 skips clean buffers on a zero-time update. Invalidate without
            # resetting camera history or advancing the SDK's sampling clock.
            for camera in cameras:
                camera._invalidate_buffers()
        # Scene.update already advanced the sensor timestamps.
        SensorBase.update_batch(cameras, dt=0.0)

    supports_mount_pose_edit = False
    raycast_mesh_is_shared = False
    movie_camera_is_scene_sensor = True
    requires_viewer_scene_update = False
    requires_robot_physics = True

    @property
    def height_scanner_alignment(self) -> dict[str, str | bool]:
        return {"ray_alignment": "yaw"}

    def register_terrain_mesh_cache(self, terrain_manager: Any, scene: Any) -> None:
        """Lab 3 casters populate their concrete engine's mesh cache."""

    def camera_updates_pose(self, mount: Any) -> bool:
        return bool(mount.target_kind != "world")

    def raycast_terrain_paths(self, discover: Callable[[str, str], list[str]]) -> list[str]:
        from ..raycast_targets import TERRAIN_PRIM_PATH

        return discover(TERRAIN_PRIM_PATH, TERRAIN_PRIM_PATH)

    def movie_camera_path(self, name: str) -> str:
        return f"{self.env_regex_ns}/{name}"

    def movie_camera_index(self, record_env_id: int) -> int:
        return record_env_id

    def create_movie_pose_view(self, frontend: Any, name: str, record_env_id: int) -> Any:
        if not (self.uses_kit and self.uses_newton):
            return None
        from isaaclab.sim.views import UsdFrameView

        path = f"{frontend.scene.env_prim_paths[record_env_id]}/{name}"
        return UsdFrameView(path, device=frontend.device, stage=frontend.sim.stage)

    def author_robot_physics(self, prim_path: str, asset_config: Any, *, stage: Any, material_defaults: Any) -> None:
        from .native_properties import author_robot_physics

        author_robot_physics(prim_path, asset_config, self, stage=stage, material_defaults=material_defaults)

    def configure_launcher_args(self, args: Any) -> None:
        super().configure_launcher_args(args)
        if self.video_enabled:
            args.video = True

    @staticmethod
    def enable_offscreen_rendering() -> None:
        from isaaclab.app import get_settings_manager

        get_settings_manager().set("/isaaclab/render/offscreen", True)

    @staticmethod
    def close_app(app: Any, exit_code: int) -> None:
        from holosoma.utils.sim_utils import _flush_simulation_logs

        _flush_simulation_logs()
        app.close(exit_code=exit_code)
