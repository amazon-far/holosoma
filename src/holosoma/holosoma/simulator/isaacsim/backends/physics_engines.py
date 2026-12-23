"""Physics-specific SDK operations for Isaac Lab 3.

Native imports occur only when the selected engine performs an operation.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict
from typing import TYPE_CHECKING, Any

from holosoma.config_types.mujoco import MujocoConfig
from holosoma.config_types.simulator import IsaacLab3Config, IsaacLab3NewtonConfig

from .base import GPU_MAX_RIGID_PATCH_COUNT, physx_scene_kwargs

if TYPE_CHECKING:
    from torch import Tensor


def newton_solver_settings(shared: MujocoConfig, newton: IsaacLab3NewtonConfig) -> dict[str, Any]:
    """Map shared solver controls and reject unsupported explicit settings."""
    if shared.solver == "pgs":
        raise ValueError("sim.mujoco.solver='pgs' is unsupported by Newton MJWarp; use cg or newton")
    if shared.integrator == "implicit":
        raise ValueError("sim.mujoco.integrator='implicit' is unsupported by Newton MJWarp; use implicitfast")
    if shared.integrator == "discrete":
        raise ValueError("sim.mujoco.integrator='discrete' requires direct MuJoCo or MJWarp 4.1")
    for name in ("fricmix", "solmix"):
        if getattr(shared, name) is not None:
            raise ValueError(f"sim.mujoco.{name} requires classic MuJoCo 4.1+ or standalone MJWarp 4.2+")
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
        from isaaclab_isaacsim.physics import PhysxCfg

        return PhysxCfg(**(physx_scene_kwargs(config.physx) if config is not None else {}))

    def replication_context(self) -> Any:
        from isaaclab_isaacsim.cloner import PhysxReplicateContext

        return PhysxReplicateContext

    def ray_caster_class(self) -> type[Any]:
        from isaaclab_isaacsim.sensors import MultiMeshRayCaster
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
        collision_cfg = None
        if newton.collision_source == "newton":
            collision = {name: value for name, value in asdict(newton.collision).items() if value is not None}
            collision_cfg = NewtonCollisionPipelineCfg(
                soft_contact_gap=collision.pop("soft_contact_margin"), **collision
            )
        return NewtonCfg(
            num_substeps=config.substeps if config is not None else 1,
            use_cuda_graph=newton.use_cuda_graph,
            debug_mode=newton.debug_mode,
            deterministic_mode=newton.deterministic_mode,
            collision_decimation=newton.collision_decimation,
            solver_cfg=HolosomaMJWarpSolverCfg(shared_config=asdict(shared), **newton_solver_settings(shared, newton)),
            collision_cfg=collision_cfg,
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
        if name != "material_properties":
            raise ValueError(f"Unsupported Newton body property {name!r}.")
        return read_materials(asset)

    def write_property(self, asset: Any, name: str, value: Any, env_ids: Any) -> None:
        import torch
        import warp as wp

        if name == "material_properties":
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


def _material_bindings(asset: Any) -> tuple[Any, Tensor, Tensor, Tensor]:
    """Return the manager, global material arrays and ``[env, shape]`` IDs.

    Resolve each asset instance's articulation and named bodies before collecting
    their colliders. This keeps partial randomization away from other actors,
    even when their shape IDs are interleaved in Newton's global model.
    """
    import torch
    import warp as wp
    from isaaclab.sim import SimulationContext

    simulation = SimulationContext.instance()
    if simulation is None:
        raise RuntimeError("Newton material properties require an initialized simulation context.")
    manager = simulation.physics_manager
    if manager.backend is None:
        raise RuntimeError("Newton material properties require an initialized physics model.")
    model = manager.backend.model
    friction = wp.to_torch(model.shape_material_mu)
    restitution = wp.to_torch(model.shape_material_restitution)
    if friction.ndim != 1 or friction.shape != restitution.shape:
        raise RuntimeError("Newton material channels must have matching one-dimensional global shape arrays.")

    if getattr(asset, "is_world_fixed", False):
        return manager, friction, restitution, asset.shape_ids

    view = asset.root_view
    articulations = view.articulation_ids.numpy()
    if articulations.ndim != 2 or articulations.shape[1] != 1:
        raise RuntimeError("Newton asset material access requires one articulation per instance.")
    if articulations.shape[0] != asset.num_instances:
        raise RuntimeError("Newton material selection must contain every asset instance.")
    selected_names = set(view.link_names)
    if not selected_names or len(selected_names) != len(view.link_names):
        raise RuntimeError("Newton material selection requires unique body names.")

    starts = model.articulation_start.numpy()
    ends = model.articulation_end.numpy()
    children = model.joint_child.numpy()
    rows = []
    for (articulation,) in articulations:
        articulation = int(articulation)
        if not 0 <= articulation < len(ends):
            raise RuntimeError("Newton material selection contains an invalid articulation ID.")
        start, end = int(starts[articulation]), int(ends[articulation])
        if not 0 <= start < end <= len(children):
            raise RuntimeError("Newton material selection contains an invalid joint range.")
        body_ids = set(int(body) for body in children[start:end])
        selected_bodies = {}
        for body in body_ids:
            if not 0 <= body < len(model.body_label):
                raise RuntimeError("Newton material selection contains an invalid body ID.")
            name = model.body_label[body].rsplit("/", 1)[-1]
            if name in selected_names:
                if name in selected_bodies:
                    raise RuntimeError(f"Newton material selection contains duplicate body name {name!r}.")
                selected_bodies[name] = body
        if selected_bodies.keys() != selected_names:
            raise RuntimeError("Newton material selection does not resolve every requested body.")
        shapes = sorted({shape for body in selected_bodies.values() for shape in model.body_shapes.get(body, [])})
        if len(shapes) != view.shape_count or any(not 0 <= shape < friction.numel() for shape in shapes):
            raise RuntimeError("Newton material selection has an inconsistent owned shape count or invalid shape ID.")
        rows.append(shapes)
    shape_ids = torch.tensor(rows, dtype=torch.int64, device=friction.device)
    return manager, friction, restitution, shape_ids


def read_materials(asset: Any) -> Tensor:
    """Read ``[env, shape, (friction, restitution)]`` into an owned CPU buffer.

    Newton has one friction coefficient. There is no dynamic-friction channel.
    """
    import torch

    _, friction, restitution, shape_ids = _material_bindings(asset)
    flat_ids = shape_ids.flatten()
    return torch.stack(
        (
            friction.index_select(0, flat_ids).reshape(shape_ids.shape),
            restitution.index_select(0, flat_ids).reshape(shape_ids.shape),
        ),
        dim=-1,
    ).cpu()


def write_materials(asset: Any, full_materials: Tensor, env_ids: Tensor) -> None:
    """Write selected rows of the full two-channel buffer and notify the solver."""
    import torch
    from newton import ModelFlags

    manager, friction, restitution, shape_ids = _material_bindings(asset)
    expected = (*shape_ids.shape, 2)
    if tuple(full_materials.shape) != expected:
        raise ValueError(f"Newton material buffer must have shape {expected}, got {tuple(full_materials.shape)}.")
    indices = env_ids.to(device=friction.device, dtype=torch.int64).contiguous()
    selected = full_materials.to(friction.device).index_select(0, indices)
    global_ids = shape_ids.index_select(0, indices).flatten()
    friction.index_copy_(0, global_ids, selected[..., 0].reshape(-1))
    restitution.index_copy_(0, global_ids, selected[..., 1].reshape(-1))
    manager.add_model_change(ModelFlags.SHAPE_PROPERTIES)
