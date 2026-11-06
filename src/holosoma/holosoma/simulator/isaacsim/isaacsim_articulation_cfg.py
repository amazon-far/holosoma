from __future__ import annotations

import os
import re
import xml.etree.ElementTree as ET
from typing import TYPE_CHECKING, Any

import isaaclab.sim as sim_utils
from isaaclab.actuators import IdealPDActuatorCfg, ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim.utils import clone

from holosoma.config_types.scene import object_label
from holosoma.simulator.isaacsim.converters import (
    physics_to_collision_props,
    physics_to_mass_props,
    physics_to_rigid_body_props,
)
from holosoma.simulator.isaacsim.urdf_visual_colors import spawn_from_urdf_with_visual_colors
from holosoma.simulator.shared.asset_format import select_asset_format
from holosoma.utils.path import resolve_asset_path
from holosoma.utils.dof_properties import resolve_dof_properties

if TYPE_CHECKING:
    from holosoma.config_types.robot import RobotConfig
    from holosoma.config_types.scene import ObjectConfig, PhysicsConfig
    from holosoma.config_types.simulator import JointDriveCfg
    from holosoma.simulator.isaacsim.backends.base import IsaacLabBackendAdapter


def _group_dof_parameters(
    dof_names: list[str], property_sources: dict[str, dict[str, float]]
) -> list[tuple[list[str], dict[str, dict[str, float] | None]]]:
    """Group ``dof_names`` by which ``property_sources`` tables name them, in first-seen order.

    Each group comes with one actuator parameter per table, keyed by escaped joint name, or ``None`` where the
    table names none of the group's DOFs (the asset value is kept), so every parameter covers its whole group.
    """
    groups: dict[tuple[bool, ...], list[str]] = {}
    for name in dof_names:
        groups.setdefault(tuple(name in values for values in property_sources.values()), []).append(name)
    return [
        (
            names,
            {
                prop: {re.escape(name): values[name] for name in names} if present else None
                for (prop, values), present in zip(property_sources.items(), supplied, strict=True)
            },
        )
        for supplied, names in groups.items()
    ]


def build_actuator_cfgs(
    robot_config: RobotConfig, joint_drive: JointDriveCfg | None = None, *, native: bool = False
) -> dict[str, IdealPDActuatorCfg | ImplicitActuatorCfg]:
    """Actuator groups covering every DOF, each with the configured properties of its DOFs.

    Without ``joint_drive`` they are ``IdealPDActuatorCfg`` with zero stiffness (the action term computes the PD
    torque); with it, ``ImplicitActuatorCfg`` carrying its stiffness and damping. Configured ``dof_damping`` is added
    to the actuator damping: the velocity target stays zero, so it opposes joint velocity.
    """
    overrides = resolve_dof_properties(robot_config)
    groups = _group_dof_parameters(
        robot_config.dof_names,
        {
            "effort_limit": overrides.effort,
            "velocity_limit": overrides.velocity,
            "armature": overrides.armature,
            "friction": overrides.friction,
        },
    )
    actuators: dict[str, IdealPDActuatorCfg | ImplicitActuatorCfg] = {}
    for index, (names, parameters) in enumerate(groups):
        expressions = [re.escape(name) for name in names]
        key = "all_dofs" if len(groups) == 1 else f"dofs_{index}"
        if native:
            prefix = "actuator" if joint_drive is None else "joint"
            for kind in ("effort", "velocity"):
                parameters[f"{prefix}_{kind}_limit"] = parameters.pop(f"{kind}_limit")
        elif joint_drive is None:
            parameters["velocity_limit_sim"] = parameters["velocity_limit"]
        else:
            parameters["effort_limit_sim"] = parameters.pop("effort_limit")
            parameters["velocity_limit_sim"] = parameters.pop("velocity_limit")
        if joint_drive is None:
            damped = any(name in overrides.damping for name in names)
            actuators[key] = IdealPDActuatorCfg(
                joint_names_expr=expressions,
                stiffness=0.0,
                damping={re.escape(name): overrides.damping.get(name, 0.0) for name in names} if damped else 0.0,
                **parameters,
            )
        else:
            actuators[key] = ImplicitActuatorCfg(
                joint_names_expr=expressions,
                stiffness={re.escape(name): joint_drive.stiffness[name] for name in names},
                damping={
                    re.escape(name): joint_drive.damping[name] + overrides.damping.get(name, 0.0) for name in names
                },
                **parameters,
            )
    return actuators


def _articulation_spawn_kwargs(
    fix_base: bool, self_collisions: bool, backend: IsaacLabBackendAdapter
) -> dict[str, Any]:
    """Articulation-root schema and fixed-root spawner kwargs for the selected Isaac Lab version.

    ``fix_base`` adds a world fixed joint on the root link for URDF and USD spawns. A floating
    base leaves ``fix_root_link`` unset so an authored USD keeps its own root setting.
    """
    # NOTE: (4, 0) -> (8, 4) necessary for reproducing FAR-tracking-implementation
    solver_iterations = {"solver_position_iteration_count": 8, "solver_velocity_iteration_count": 4}
    fix_root_link = True if fix_base else None
    if backend.is_isaaclab3:
        from isaaclab_newton.sim.schemas import NewtonArticulationCfg
        from isaaclab_isaacsim.sim.schemas import PhysxArticulationCfg

        # The spawner-level flag has the active physics manager author the single world joint (PhysX
        # relocates the root, Newton keeps it); the deprecated root cfg cannot relocate a referenced root.
        return {
            "articulation_props": [
                PhysxArticulationCfg(enabled_self_collisions=self_collisions, **solver_iterations),
                NewtonArticulationCfg(self_collision_enabled=self_collisions),
            ],
            "fix_root_link": fix_root_link,
        }
    kwargs: dict[str, Any] = {"enabled_self_collisions": self_collisions, **solver_iterations}
    if fix_root_link:
        kwargs["fix_root_link"] = True
    return {"articulation_props": sim_utils.ArticulationRootPropertiesCfg(**kwargs)}


def _articulation_spawn_cfg(
    fmt: str,
    asset_path: str,
    *,
    physics: PhysicsConfig | None,
    backend: IsaacLabBackendAdapter,
    fix_base: bool,
    self_collisions: bool,
    merge_fixed_joints: bool,
    replace_cylinders_with_capsules: bool,
    drive_target_type: str,
    urdf_damping: bool = False,
    conversion_subdir: str | None = None,
) -> sim_utils.UrdfFileCfg | sim_utils.UsdFileCfg:
    """Spawn cfg for the articulation at ``asset_path``: a ``"urdf"`` converted to USD at spawn, or a ``"usd"``.

    ``physics`` reaches every link through the converters scene objects use; it must not carry ``mass``.
    A converted URDF's joint drives have zero stiffness (URDF has no joint springs) and, with ``urdf_damping``,
    the URDF's ``<dynamics damping>``, else zero damping.

    The conversion is written to ``converted_rank<N>`` next to the URDF, or to its ``conversion_subdir`` when
    given. Each conversion bakes in ``fix_base``, so articulations configured differently from one URDF need
    their own subdirectory.
    """
    # The articulation is never a kinematic body, so fixed=False; a welded base is fix_root_link below.
    rigid_props = physics_to_rigid_body_props(physics, fixed=False)
    # physics_to_collision_props always returns a cfg, and applying one stamps a PhysxCollisionAPI on every
    # collider, so it is passed only when an isaacsim collision offset is configured.
    collision_props = (
        physics_to_collision_props(physics) if physics is not None and physics.isaacsim is not None else None
    )
    mass_props = physics_to_mass_props(physics)
    articulation_kwargs = _articulation_spawn_kwargs(fix_base, self_collisions, backend)
    if fmt == "urdf":
        if merge_fixed_joints and backend.is_isaaclab3:
            # The native importer ignores dont_collapse on fixed joints used for contact markers.
            merge_fixed_joints = not any(
                joint.get("type") == "fixed" and joint.get("dont_collapse", "").lower() in {"true", "1"}
                for joint in ET.parse(asset_path).getroot().findall("joint")
            )
        # Get local rank to avoid race conditions in multi-GPU setups
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        usd_conversion_dir = os.path.join(
            os.path.dirname(asset_path), f"converted_rank{local_rank}", conversion_subdir or ""
        )
        return sim_utils.UrdfFileCfg(
            # IsaacLab's URDF spawn plus the URDF visual colours on the converted meshes (the importer leaves
            # STL visuals white); wrapped with ``clone`` like the stock spawner so env cloning still works.
            **({} if backend.is_isaaclab3 else {"func": clone(spawn_from_urdf_with_visual_colors)}),
            usd_dir=usd_conversion_dir,
            asset_path=asset_path,
            fix_base=fix_base and not backend.is_isaaclab3,
            merge_fixed_joints=merge_fixed_joints,
            replace_cylinders_with_capsules=replace_cylinders_with_capsules,
            force_usd_conversion=True,
            joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
                # damping=None takes it from the URDF.
                gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(
                    stiffness=0, damping=None if urdf_damping else 0
                ),
                target_type=drive_target_type,
            ),
            activate_contact_sensors=True,
            rigid_props=rigid_props,
            collision_props=collision_props,
            mass_props=mass_props,
            **articulation_kwargs,
        )
    return sim_utils.UsdFileCfg(
        usd_path=asset_path,
        activate_contact_sensors=True,
        rigid_props=rigid_props,
        collision_props=collision_props,
        mass_props=mass_props,
        **articulation_kwargs,
    )


def build_robot_articulation_cfg(
    robot_config: RobotConfig, joint_drive: JointDriveCfg | None = None, *, backend: IsaacLabBackendAdapter
) -> ArticulationCfg:
    """Assemble the robot ``ArticulationCfg`` from ``robot_config``.

    Resolves the asset root, maps the shared ``link_physics`` onto IsaacLab rigid/collision/mass
    props (via the same converters scene objects use), builds the URDF-convert or USD spawn cfg,
    the initial-state cfg, and actuator groups with consistent property coverage.

    Without ``joint_drive`` the actuators are ``IdealPDActuatorCfg`` with zero gains (the action term computes the PD
    torque). ``joint_drive`` (the gains of the native PD drive, ``FullSimConfig.joint_drive``) builds
    ``ImplicitActuatorCfg`` groups carrying its stiffness and damping, so PhysX integrates the drive inside the solver.
    """
    asset = robot_config.asset
    fmt, asset_rel = ("urdf", asset.urdf_file) if asset.usd_file is None else ("usd", asset.usd_file)
    spawn = _articulation_spawn_cfg(
        fmt,
        resolve_asset_path(asset_rel, asset.asset_root),
        physics=asset.link_physics,
        backend=backend,
        fix_base=asset.fix_base_link,
        self_collisions=asset.enable_self_collisions,
        merge_fixed_joints=asset.collapse_fixed_joints,
        replace_cylinders_with_capsules=asset.replace_cylinder_with_capsule,
        drive_target_type="none" if joint_drive is None else "position",
    )

    dof_names_list = [re.escape(name) for name in robot_config.dof_names]
    init_state = ArticulationCfg.InitialStateCfg(
        pos=tuple(robot_config.init_state.position),
        rot=backend.config_quat_to_native(robot_config.init_state.orientation),
        joint_pos=dict(zip(dof_names_list, robot_config.default_dof_positions().values())),
        joint_vel={".*": 0.0},
    )

    actuators = build_actuator_cfgs(robot_config, joint_drive, native=backend.is_isaaclab3)

    return ArticulationCfg(
        prim_path=f"{backend.env_regex_ns}/Robot",
        spawn=spawn,
        init_state=init_state,
        actuators=actuators,
        soft_joint_pos_limit_factor=0.9,
    )


def build_object_articulation_cfg(
    name: str,
    obj: ObjectConfig,
    supported_formats: list[str],
    scene_asset_root: str | None,
    *,
    backend: IsaacLabBackendAdapter,
) -> ArticulationCfg:
    """Assemble the ``ArticulationCfg`` of articulated object ``name``, spawned at ``/World/envs/env_.*/{name}``.

    Joints are passive: implicit drives carry the configured stiffness (a spring about the default position, set
    as every joint's drive target after spawn) and damping. Unconfigured properties keep the asset's values.
    """
    fmt, asset_rel = select_asset_format(obj, supported_formats)
    asset_path = resolve_asset_path(asset_rel, obj.asset_root or scene_asset_root)
    spawn = _articulation_spawn_cfg(
        fmt,
        asset_path,
        physics=obj.physics,
        backend=backend,
        fix_base=obj.fixed,
        # PhysX skips contacts between links joined by a joint; other links collide, as in MuJoCo.
        self_collisions=True,
        merge_fixed_joints=False,
        replace_cylinders_with_capsules=False,
        drive_target_type="position",
        urdf_damping=True,
        conversion_subdir=name,
    )
    overrides = resolve_dof_properties(obj, label=object_label(name))
    damping = {} if backend.uses_newton else overrides.damping
    if fmt == "urdf" and backend.is_isaaclab3 and not backend.uses_newton:
        # The Lab 3 URDF importer authors passive damping on the Newton joint schema.
        # PhysX needs the same coefficient on its implicit drive.
        authored_damping = {
            joint.attrib["name"]: float(dynamics.attrib["damping"])
            for joint in ET.parse(asset_path).getroot().findall("joint")
            if (dynamics := joint.find("dynamics")) is not None and "damping" in dynamics.attrib
        }
        damping = {**authored_damping, **damping}
    effort_field = "joint_effort_limit" if backend.is_isaaclab3 else "effort_limit_sim"
    velocity_field = "joint_velocity_limit" if backend.is_isaaclab3 else "velocity_limit_sim"
    groups = _group_dof_parameters(
        obj.dof_names,
        {
            "stiffness": overrides.stiffness,
            "damping": damping,
            "armature": overrides.armature,
            "friction": overrides.friction,
            velocity_field: overrides.velocity,
        },
    )
    actuators = {
        # Uncapped, so an asset drive limit (a URDF effort of 0) cannot clip the spring or applied torques.
        f"dofs_{index}": ImplicitActuatorCfg(
            joint_names_expr=[re.escape(dof) for dof in dofs], **{effort_field: float("inf"), **parameters}
        )
        for index, (dofs, parameters) in enumerate(groups)
    }
    init_state = ArticulationCfg.InitialStateCfg(
        pos=tuple(obj.position),
        rot=backend.config_quat_to_native(obj.orientation),
        joint_pos={re.escape(dof): value for dof, value in obj.default_dof_positions().items()},
        joint_vel={".*": 0.0},
    )
    return ArticulationCfg(
        prim_path=f"{backend.env_regex_ns}/{name}", spawn=spawn, init_state=init_state, actuators=actuators
    )


def build_contact_sensor_cfg(debug_vis: bool, *, backend: IsaacLabBackendAdapter) -> ContactSensorCfg:
    """Build the robot ContactSensorCfg covering every robot body prim.

    ``debug_vis`` draws the red contact spheres; the caller passes ``SimulatorInitConfig.debug_viz``
    so they follow the same switch as the other debug overlays. Isaac Lab applies it in
    ``SensorBase.__init__`` and again in ``_initialize_impl`` whenever the marker handle is unset, so
    a ``set_debug_vis(False)`` issued between construction and scene initialization gets undone --
    sweep after the first reset if you need to toggle the markers at runtime.
    """
    return ContactSensorCfg(
        prim_path=f"{backend.env_regex_ns}/Robot/.*",
        # 0.0 refreshes on every scene.update(), i.e. once per physics step at any fps
        update_period=0.0,
        # Holosoma consumes net_forces_w only, sampled per substep by ContactSubstepRecorder; the
        # sensor's own history and the four air/contact-duration tensors serve no consumer.
        track_air_time=False,
        force_threshold=10.0,
        debug_vis=debug_vis,
    )
