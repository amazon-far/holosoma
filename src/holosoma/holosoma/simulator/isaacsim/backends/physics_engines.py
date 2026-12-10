"""Physics-specific SDK operations for Isaac Lab 3.

Native imports occur only when the selected engine performs an operation.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict
from typing import Any

from holosoma.config_types.mujoco import MujocoConfig
from holosoma.config_types.simulator import IsaacLab3Config, IsaacLab3NewtonConfig

from .physx_config import GPU_MAX_RIGID_PATCH_COUNT, physx_scene_kwargs


def newton_solver_settings(shared: MujocoConfig, newton: IsaacLab3NewtonConfig) -> dict[str, Any]:
    """Map shared solver controls and reject unsupported explicit settings."""
    if shared.solver == "pgs":
        raise ValueError("sim.mujoco.solver='pgs' is unsupported by Newton MJWarp; use cg or newton")
    if shared.integrator == "implicit":
        raise ValueError("sim.mujoco.integrator='implicit' is unsupported by Newton MJWarp; use implicitfast")
    if shared.noslip_iterations not in (None, 0):
        raise ValueError("sim.mujoco.noslip_iterations: Newton MJWarp supports only zero")
    if shared.warp.naconmax is not None:
        raise ValueError(
            "sim.mujoco.warp.naconmax: Newton's solver does not expose total-pool allocation; use nconmax_per_env"
        )
    result = {
        name: getattr(shared, name)
        for name in (
            "integrator",
            "solver",
            "cone",
            "jacobian",
            "impratio",
            "iterations",
            "tolerance",
            "ls_iterations",
            "ls_tolerance",
        )
        if getattr(shared, name) is not None
    }
    result["nconmax"] = shared.warp.nconmax_per_env if shared.warp.nconmax_per_env is not None else 128
    if shared.warp.njmax_per_env is not None:
        result["njmax"] = shared.warp.njmax_per_env
    result["use_mujoco_contacts"] = newton.collision_source == "mujoco"
    result["disable_sensors"] = newton.deterministic_mode != "not_guaranteed"
    return result


class PhysicsEngine(ABC):
    """Native configuration, property access and scene hooks for one engine."""

    launch_name: str
    uses_newton = False
    uses_kit_physx = False
    material_channels: tuple[str, ...] = ("static_friction", "dynamic_friction", "restitution")
    com_data_name = "body_com_pose_b"
    lidar_uses_env_root = False

    def configure_scene(self, sim: Any, config: Any) -> None:
        """Apply scene attributes outside the engine configuration, when needed."""

    def after_scene_write(self, sim: Any) -> None:
        """Publish staged poses that the engine does not flush with scene writes."""

    def read_property(self, asset: Any, name: str) -> Any:
        data_names = {"masses": "body_mass", "coms": self.com_data_name, "inertias": "body_inertia"}
        if name in data_names:
            value = getattr(asset.data, data_names[name]).torch.cpu().clone()
            if name == "inertias" and asset.num_bodies == 1 and not hasattr(asset, "num_joints"):
                return value[:, 0]
            return value
        return self.read_material(asset, name)

    @abstractmethod
    def config(self, config: Any, options: IsaacLab3Config) -> Any:
        """Build native solver and collision configuration."""

    @abstractmethod
    def replication_context(self) -> Any:
        """Select the engine's scene-cloning context."""

    @abstractmethod
    def ray_caster_class(self) -> type[Any]:
        """Select the engine's native caster type."""

    @abstractmethod
    def read_material(self, asset: Any, name: str) -> Any:
        """Read the engine's material channels."""

    @abstractmethod
    def write_property(self, asset: Any, name: str, value: Any, env_ids: Any) -> None:
        """Write selected physics properties through native asset APIs."""


class PhysxEngine(PhysicsEngine):
    """Kit PhysX property access and scene replication."""

    launch_name = "isaacsim_physx"
    uses_kit_physx = True

    def config(self, config: Any, options: IsaacLab3Config) -> Any:
        from isaaclab_physx.physics import PhysxCfg

        return PhysxCfg(**(physx_scene_kwargs(config.physx) if config is not None else {}))

    def replication_context(self) -> Any:
        from isaaclab_physx.cloner import PhysxReplicateContext

        return PhysxReplicateContext

    def ray_caster_class(self) -> type[Any]:
        from isaaclab_physx.sensors import MultiMeshRayCaster
        from .ray_casters import mutable_warp_ray_caster_class

        return mutable_warp_ray_caster_class(MultiMeshRayCaster)

    def read_material(self, asset: Any, name: str) -> Any:
        import warp as wp

        return wp.to_torch(getattr(asset.root_view, f"get_{name}")())

    def write_property(self, asset: Any, name: str, value: Any, env_ids: Any) -> None:
        import torch
        import warp as wp

        if name in ("masses", "coms", "inertias"):
            if name == "inertias" and value.ndim == 2:
                value = value.unsqueeze(1)
            # Indexed asset kernels require selectors on the asset device.
            native_ids = wp.from_torch(env_ids.to(device=asset.device, dtype=torch.int64).contiguous(), dtype=wp.int64)
            self.write_body_property(asset, name, value, native_ids, env_ids)
        else:
            self.write_material(asset, name, value, env_ids)

    def write_body_property(self, asset: Any, name: str, value: Any, native_ids: Any, env_ids: Any) -> None:
        getattr(asset, f"set_{name}_index")(**{name: value.to(asset.device)}, env_ids=native_ids, full_data=True)

    def write_material(self, asset: Any, name: str, value: Any, env_ids: Any) -> None:
        import torch
        import warp as wp

        native_value = wp.from_torch(value.contiguous(), dtype=wp.float32)
        native_ids = wp.from_torch(env_ids.to(device="cpu", dtype=torch.int32).contiguous())
        getattr(asset.root_view, f"set_{name}")(native_value, native_ids)


class OvPhysxEngine(PhysxEngine):
    """Standalone OVPhysX scene policy and indexed property access."""

    launch_name = "ovphysx"
    uses_kit_physx = False

    def config(self, config: Any, options: IsaacLab3Config) -> Any:
        from isaaclab_ov.physics import OvPhysxCfg

        return OvPhysxCfg(gpu_max_rigid_patch_count=GPU_MAX_RIGID_PATCH_COUNT)

    def configure_scene(self, sim: Any, config: Any) -> None:
        from pxr import Sdf

        prim = sim.stage.GetPrimAtPath(sim.cfg.physics_prim_path)
        values = physx_scene_kwargs(config.physx)
        fields = (
            ("bounceThreshold", "Float", values["bounce_threshold_velocity"]),
            ("solverType", "Token", "TGS" if values["solver_type"] == 1 else "PGS"),
            ("maxPositionIterationCount", "Int", values["max_position_iteration_count"]),
            ("maxVelocityIterationCount", "Int", values["max_velocity_iteration_count"]),
        )
        for name, value_type, value in fields:
            prim.CreateAttribute(f"physxScene:{name}", getattr(Sdf.ValueTypeNames, value_type)).Set(value)

    def replication_context(self) -> Any:
        from isaaclab_ov.cloner import OvPhysxReplicateContext

        return OvPhysxReplicateContext

    def ray_caster_class(self) -> type[Any]:
        from isaaclab_ov.sensors.ray_caster import MultiMeshRayCaster
        from .ray_casters import mutable_warp_ray_caster_class

        return mutable_warp_ray_caster_class(MultiMeshRayCaster)

    @staticmethod
    def material_attribute(asset: Any) -> Any:
        from isaaclab_ov import tensor_types

        if hasattr(asset, "num_joints"):
            return tensor_types.SHAPE_FRICTION_AND_RESTITUTION
        return tensor_types.RIGID_BODY_SHAPE_FRICTION_AND_RESTITUTION

    def read_material(self, asset: Any, name: str) -> Any:
        import warp as wp

        if name == "material_properties":
            return wp.to_torch(asset.root_view.get_attribute(self.material_attribute(asset)))
        return super().read_material(asset, name)

    def write_body_property(self, asset: Any, name: str, value: Any, native_ids: Any, env_ids: Any) -> None:
        selected = value[env_ids.to(value.device)].to(asset.device)
        getattr(asset, f"set_{name}_index")(**{name: selected}, env_ids=native_ids)

    def write_material(self, asset: Any, name: str, value: Any, env_ids: Any) -> None:
        import torch
        import warp as wp

        if name == "material_properties":
            native_value = wp.from_torch(value.contiguous(), dtype=wp.float32)
            native_ids = wp.from_torch(env_ids.to(device="cpu", dtype=torch.int32).contiguous())
            asset.root_view.set_attribute(self.material_attribute(asset), native_value, indices=native_ids)
        else:
            super().write_material(asset, name, value, env_ids)


class NewtonEngine(PhysicsEngine):
    """Newton MJWarp configuration, properties and scene replication."""

    launch_name = "newton_mjwarp"
    uses_newton = True
    material_channels = ("static_friction", "restitution")
    com_data_name = "body_com_pos_b"
    lidar_uses_env_root = True

    def config(self, config: Any, options: IsaacLab3Config) -> Any:
        from isaaclab_newton.physics import NewtonCfg, NewtonShapeCfg, NewtonCollisionPipelineCfg
        from .newton_mjwarp_cfg import HolosomaMJWarpSolverCfg

        newton = options.newton
        shared = config.mujoco if config is not None else MujocoConfig()
        return NewtonCfg(
            num_substeps=config.substeps if config is not None else 1,
            use_cuda_graph=newton.use_cuda_graph,
            debug_mode=newton.debug_mode,
            deterministic_mode=newton.deterministic_mode,
            collision_decimation=newton.collision_decimation,
            solver_cfg=HolosomaMJWarpSolverCfg(shared_config=asdict(shared), **newton_solver_settings(shared, newton)),
            collision_cfg=(
                NewtonCollisionPipelineCfg(
                    **{name: value for name, value in asdict(newton.collision).items() if value is not None}
                )
                if newton.collision_source == "newton"
                else None
            ),
            default_shape_cfg=NewtonShapeCfg(margin=newton.default_shape_margin),
        )

    def replication_context(self) -> Any:
        from isaaclab_newton.cloner import NewtonReplicateContext

        return NewtonReplicateContext

    def ray_caster_class(self) -> type[Any]:
        from isaaclab_newton.sensors import LegacyMultiMeshRayCaster
        from .ray_casters import mutable_warp_ray_caster_class

        return mutable_warp_ray_caster_class(LegacyMultiMeshRayCaster)

    def after_scene_write(self, sim: Any) -> None:
        # Native mesh casters read body poses directly after reset/teleport.
        sim.forward()

    def read_material(self, asset: Any, name: str) -> Any:
        from .newton_properties import read_materials

        if name != "material_properties":
            raise ValueError(f"Unsupported Newton body property {name!r}.")
        return read_materials(asset)

    def write_property(self, asset: Any, name: str, value: Any, env_ids: Any) -> None:
        import torch
        import warp as wp

        if name == "material_properties":
            from .newton_properties import write_materials

            write_materials(asset, value, env_ids)
            return
        indices = env_ids.to(device=asset.device, dtype=torch.int64).contiguous()
        selected = value.to(asset.device).index_select(0, indices)
        native_ids = wp.from_torch(indices, dtype=wp.int64)
        if name == "masses":
            asset.set_masses_index(masses=selected, env_ids=native_ids)
        elif name == "coms":
            asset.set_coms_index(coms=selected[..., :3].contiguous(), env_ids=native_ids)
        elif name == "inertias":
            if selected.ndim == 2:
                selected = selected.unsqueeze(1)
            asset.set_inertias_index(inertias=selected, env_ids=native_ids)
        else:
            raise ValueError(f"Unsupported Newton body property {name!r}.")
