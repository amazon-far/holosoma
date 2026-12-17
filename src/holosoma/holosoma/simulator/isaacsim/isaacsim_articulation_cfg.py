from __future__ import annotations

import os
import re
from typing import Any, TYPE_CHECKING

import isaaclab.sim as sim_utils
from isaaclab.actuators import IdealPDActuatorCfg, ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim.utils import clone

from holosoma.simulator.isaacsim.converters import (
    physics_to_collision_props,
    physics_to_mass_props,
    physics_to_rigid_body_props,
)
from holosoma.simulator.isaacsim.urdf_visual_colors import spawn_from_urdf_with_visual_colors
from holosoma.simulator.shared.asset_format import select_asset_format
from holosoma.utils.path import resolve_asset_path
from holosoma.utils.robot_properties import resolve_dof_properties

if TYPE_CHECKING:
    from holosoma.config_types.robot import RobotConfig
    from holosoma.config_types.scene import ArticulatedObjectConfig
    from holosoma.config_types.simulator import JointDriveCfg

ARTICULATION_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        # usd_path=f"{ISAACLAB_NUCLEUS_DIR}/Robots/Unitree/H1/h1.usd",
        usd_path="holosoma/data/robots/h1/h1.usd",
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False, solver_position_iteration_count=4, solver_velocity_iteration_count=4
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 1.05),
        joint_pos={
            ".*_hip_yaw_joint": 0.0,
            ".*_hip_roll_joint": 0.0,
            ".*_hip_pitch_joint": -0.28,  # -16 degrees
            ".*_knee_joint": 0.79,  # 45 degrees
            ".*_ankle_joint": -0.52,  # -30 degrees
            "torso_joint": 0.0,
            ".*_shoulder_pitch_joint": 0.28,
            ".*_shoulder_roll_joint": 0.0,
            ".*_shoulder_yaw_joint": 0.0,
            ".*_elbow_joint": 0.52,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "legs": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_hip_yaw_joint",
                ".*_hip_roll_joint",
                ".*_hip_pitch_joint",
                ".*_knee_joint",
                "torso_joint",
            ],
            effort_limit=300,
            velocity_limit=100.0,
            stiffness={
                ".*_hip_yaw_joint": 150.0,
                ".*_hip_roll_joint": 150.0,
                ".*_hip_pitch_joint": 200.0,
                ".*_knee_joint": 200.0,
                "torso_joint": 200.0,
            },
            damping={
                ".*_hip_yaw_joint": 5.0,
                ".*_hip_roll_joint": 5.0,
                ".*_hip_pitch_joint": 5.0,
                ".*_knee_joint": 5.0,
                "torso_joint": 5.0,
            },
        ),
        "feet": ImplicitActuatorCfg(
            joint_names_expr=[".*_ankle_joint"],
            effort_limit=100,
            velocity_limit=100.0,
            stiffness={".*_ankle_joint": 20.0},
            damping={".*_ankle_joint": 4.0},
        ),
        "arms": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_shoulder_pitch_joint",
                ".*_shoulder_roll_joint",
                ".*_shoulder_yaw_joint",
                ".*_elbow_joint",
            ],
            effort_limit=300,
            velocity_limit=100.0,
            stiffness={
                ".*_shoulder_pitch_joint": 40.0,
                ".*_shoulder_roll_joint": 40.0,
                ".*_shoulder_yaw_joint": 40.0,
                ".*_elbow_joint": 40.0,
            },
            damping={
                ".*_shoulder_pitch_joint": 10.0,
                ".*_shoulder_roll_joint": 10.0,
                ".*_shoulder_yaw_joint": 10.0,
                ".*_elbow_joint": 10.0,
            },
        ),
    },
)


def build_actuator_cfgs(
    robot_config: RobotConfig, joint_drive: JointDriveCfg | None = None
) -> dict[str, IdealPDActuatorCfg | ImplicitActuatorCfg]:
    """Actuator groups covering every DOF, each with the configured properties of its DOFs.

    Without ``joint_drive`` they are ``IdealPDActuatorCfg`` with zero gains (the action term computes the PD torque);
    with it, ``ImplicitActuatorCfg`` carrying its stiffness and damping.
    """
    overrides = resolve_dof_properties(robot_config)
    # Group DOFs by their configured properties so each actuator parameter covers the complete group.
    # Unspecified parameters retain asset values.
    property_sources = {
        "effort_limit": overrides.effort,
        "velocity_limit": overrides.velocity,
        "armature": overrides.armature,
        "friction": overrides.friction,
    }
    groups: dict[tuple[bool, ...], list[str]] = {}
    for name in robot_config.dof_names:
        supplied = tuple(name in values for values in property_sources.values())
        groups.setdefault(supplied, []).append(name)
    actuators: dict[str, IdealPDActuatorCfg | ImplicitActuatorCfg] = {}
    for index, (supplied, names) in enumerate(groups.items()):
        expressions = {name: re.escape(name) for name in names}
        parameters = {
            prop: {expressions[name]: values[name] for name in names} if present else None
            for (prop, values), present in zip(property_sources.items(), supplied)
        }
        key = "all_dofs" if len(groups) == 1 else f"dofs_{index}"
        if joint_drive is None:
            parameters["velocity_limit_sim"] = parameters["velocity_limit"]
            actuators[key] = IdealPDActuatorCfg(
                joint_names_expr=list(expressions.values()), stiffness=0.0, damping=0.0, **parameters
            )
        else:
            parameters["effort_limit_sim"] = parameters.pop("effort_limit")
            parameters["velocity_limit_sim"] = parameters.pop("velocity_limit")
            actuators[key] = ImplicitActuatorCfg(
                joint_names_expr=list(expressions.values()),
                stiffness={expressions[name]: joint_drive.stiffness[name] for name in names},
                damping={expressions[name]: joint_drive.damping[name] for name in names},
                **parameters,
            )
    return actuators


def _articulation_spawn_cfg(
    fmt: str,
    asset_path: str,
    *,
    fix_base: bool,
    merge_fixed_joints: bool,
    replace_cylinders_with_capsules: bool,
    drive_target_type: str,
    activate_contact_sensors: bool,
    rigid_props: Any,
    collision_props: Any,
    mass_props: Any,
    articulation_props: sim_utils.ArticulationRootPropertiesCfg,
) -> sim_utils.UrdfFileCfg | sim_utils.UsdFileCfg:
    """Spawn cfg for the articulation at ``asset_path``: a ``"urdf"`` converted to USD at spawn, or a ``"usd"``."""
    if fmt == "urdf":
        # Get local rank to avoid race conditions in multi-GPU setups
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        usd_conversion_dir = os.path.join(os.path.dirname(asset_path), f"converted_rank{local_rank}")
        return sim_utils.UrdfFileCfg(
            # IsaacLab's URDF spawn plus the URDF visual colours on the converted meshes (the importer leaves
            # STL visuals white); wrapped with ``clone`` like the stock spawner so env cloning still works.
            func=clone(spawn_from_urdf_with_visual_colors),
            usd_dir=usd_conversion_dir,
            asset_path=asset_path,
            fix_base=fix_base,
            merge_fixed_joints=merge_fixed_joints,
            replace_cylinders_with_capsules=replace_cylinders_with_capsules,
            force_usd_conversion=True,
            joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
                gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0, damping=0),
                target_type=drive_target_type,
            ),
            activate_contact_sensors=activate_contact_sensors,
            rigid_props=rigid_props,
            collision_props=collision_props,
            mass_props=mass_props,
            articulation_props=articulation_props,
        )
    return sim_utils.UsdFileCfg(
        usd_path=asset_path,
        activate_contact_sensors=activate_contact_sensors,
        rigid_props=rigid_props,
        collision_props=collision_props,
        mass_props=mass_props,
        articulation_props=articulation_props,
    )


def build_robot_articulation_cfg(
    robot_config: RobotConfig, joint_drive: JointDriveCfg | None = None
) -> ArticulationCfg:
    """Assemble the robot ``ArticulationCfg`` from ``robot_config``.

    Resolves the asset root, maps the shared ``link_physics`` onto IsaacLab rigid/collision/mass
    props (via the same converters scene objects use), builds the URDF-convert or USD spawn cfg,
    the initial-state cfg, and actuator groups with consistent property coverage, then overrides the template
    :data:`ARTICULATION_CFG`. Pure config -> cfg: the caller instantiates the ``Articulation``.

    Without ``joint_drive`` the actuators are ``IdealPDActuatorCfg`` with zero gains (the action term computes the PD
    torque). ``joint_drive`` (the gains of the native PD drive, ``FullSimConfig.joint_drive``) builds
    ``ImplicitActuatorCfg`` groups carrying its stiffness and damping, so PhysX integrates the drive inside the solver.
    """
    robot_asset_cfg = robot_config.asset

    # PhysX solver knobs (damping, velocity caps) come from the shared link_physics.physx via the
    # converter objects use (physics_to_rigid_body_props), so a robot link and a scene object map
    # the physx sub-config identically. fixed=False (the robot is a free-base articulation, never
    # a kinematic body); None link_physics gives the converter's PhysXPhysicsConfig defaults.
    # @apply_nested on the articulation, so it reaches every link (body_names='.*' semantics).
    robot_link_physics = robot_asset_cfg.link_physics
    robot_rigid_props = physics_to_rigid_body_props(robot_link_physics, fixed=False)

    # Collision offsets (contact/rest offset, torsional patch) from link_physics.isaacsim, if set,
    # via the converter objects use. @apply_nested over every link collider. Gated on the isaacsim
    # sub-config being present (not just link_physics): physics_to_collision_props always returns a
    # non-None cfg, and passing it would run modify_collision_properties (stamping an empty
    # PhysxCollisionAPI on every robot collider) even when no offset is configured. Gating keeps it
    # None, and thus byte-for-byte the prior spawn, unless an offset is set.
    robot_collision_props = (
        physics_to_collision_props(robot_link_physics)
        if robot_link_physics is not None and robot_link_physics.isaacsim is not None
        else None
    )

    # density (a shared core field) reaches the robot links the way it reaches objects:
    # physics_to_mass_props gives a MassPropertiesCfg, @apply_nested over every link.
    # link_physics.mass is validator-rejected (_validate_link_physics), so only density flows,
    # matching how MuJoCo (geom.density) honors it on a robot
    # link. physics_to_mass_props returns None when neither mass nor density is set, so this is
    # byte-for-byte the prior spawn for a robot with no link_physics density (e.g. g1).
    robot_mass_props = physics_to_mass_props(robot_link_physics)

    articulation_kwargs: dict[str, Any] = {
        "enabled_self_collisions": robot_asset_cfg.enable_self_collisions,
        # NOTE: (4, 0) -> (8, 4) necessary for reproducing FAR-tracking-implementation
        "solver_position_iteration_count": 8,
        "solver_velocity_iteration_count": 4,
    }
    if robot_asset_cfg.fix_base_link:
        # Welds the root for a USD asset too (the URDF converter already honours fix_base below);
        # left unset otherwise so an authored USD keeps its own root setting.
        articulation_kwargs["fix_root_link"] = True
    robot_articulation_props = sim_utils.ArticulationRootPropertiesCfg(**articulation_kwargs)

    fmt, asset_rel = (
        ("urdf", robot_asset_cfg.urdf_file) if robot_asset_cfg.usd_file is None else ("usd", robot_asset_cfg.usd_file)
    )
    spawn = _articulation_spawn_cfg(
        fmt,
        resolve_asset_path(asset_rel, robot_asset_cfg.asset_root),
        fix_base=robot_asset_cfg.fix_base_link,
        merge_fixed_joints=robot_asset_cfg.collapse_fixed_joints,
        replace_cylinders_with_capsules=robot_asset_cfg.replace_cylinder_with_capsule,
        drive_target_type="none" if joint_drive is None else "position",
        activate_contact_sensors=True,
        rigid_props=robot_rigid_props,
        collision_props=robot_collision_props,
        mass_props=robot_mass_props,
        articulation_props=robot_articulation_props,
    )

    dof_names_list = [re.escape(name) for name in robot_config.dof_names]
    init_state = ArticulationCfg.InitialStateCfg(
        pos=tuple(robot_config.init_state.position),
        rot=tuple(robot_config.init_state.orientation),  # [w,x,y,z], IsaacLab's convention too
        joint_pos=dict(zip(dof_names_list, robot_config.default_dof_positions().values())),
        joint_vel={".*": 0.0},
    )

    actuators = build_actuator_cfgs(robot_config, joint_drive)

    return ARTICULATION_CFG.replace(
        prim_path="/World/envs/env_.*/Robot", spawn=spawn, init_state=init_state, actuators=actuators
    )


def build_object_articulation_cfg(
    name: str, obj: ArticulatedObjectConfig, supported_formats: list[str], scene_asset_root: str | None
) -> ArticulationCfg:
    """Assemble the ``ArticulationCfg`` of articulated object ``name``, spawned at ``/World/envs/env_.*/{name}``.

    Joints are passive: implicit drives carry the configured stiffness (a spring about the default position, set
    as the drive target after spawn) and damping. Properties a joint is not configured with keep the asset's values.
    """
    fmt, asset_rel = select_asset_format(obj, supported_formats)
    rigid_props = physics_to_rigid_body_props(obj.physics, fixed=False)
    collision_props = (
        physics_to_collision_props(obj.physics)
        if obj.physics is not None and obj.physics.isaacsim is not None
        else None
    )
    articulation_kwargs: dict[str, Any] = {
        "enabled_self_collisions": False,
        "solver_position_iteration_count": 8,
        "solver_velocity_iteration_count": 4,
    }
    if obj.fixed:
        articulation_kwargs["fix_root_link"] = True
    spawn = _articulation_spawn_cfg(
        fmt,
        resolve_asset_path(asset_rel, obj.asset_root or scene_asset_root),
        fix_base=obj.fixed,
        merge_fixed_joints=False,
        replace_cylinders_with_capsules=False,
        drive_target_type="position",
        activate_contact_sensors=False,
        rigid_props=rigid_props,
        collision_props=collision_props,
        mass_props=physics_to_mass_props(obj.physics),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(**articulation_kwargs),
    )

    overrides = resolve_dof_properties(obj, label=f"articulated_objects[{name!r}]")
    property_sources = {
        "stiffness": overrides.stiffness,
        "damping": overrides.damping,
        "armature": overrides.armature,
        "friction": overrides.friction,
    }
    groups: dict[tuple[bool, ...], list[str]] = {}
    for dof in obj.dof_names:
        groups.setdefault(tuple(dof in values for values in property_sources.values()), []).append(dof)
    actuators: dict[str, ImplicitActuatorCfg] = {}
    for index, (supplied, dofs) in enumerate(groups.items()):
        expressions = {dof: re.escape(dof) for dof in dofs}
        parameters = {
            prop: {expressions[dof]: values[dof] for dof in dofs} if present else None
            for (prop, values), present in zip(property_sources.items(), supplied, strict=True)
        }
        # Uncapped, so an asset drive limit (a URDF effort of 0) cannot clip the spring.
        actuators[f"joints_{index}"] = ImplicitActuatorCfg(
            joint_names_expr=list(expressions.values()), effort_limit_sim=1.0e9, **parameters
        )

    init_state = ArticulationCfg.InitialStateCfg(
        pos=tuple(obj.position),
        rot=tuple(obj.orientation),  # [w,x,y,z], IsaacLab's convention too
        joint_pos={re.escape(dof): value for dof, value in obj.default_dof_positions().items()},
        joint_vel={".*": 0.0},
    )
    return ArticulationCfg(
        prim_path=f"/World/envs/env_.*/{name}", spawn=spawn, init_state=init_state, actuators=actuators
    )


def build_contact_sensor_cfg(debug_vis: bool) -> ContactSensorCfg:
    """Build the robot ContactSensorCfg covering every robot body prim.

    ``debug_vis`` draws the red contact spheres; the caller passes ``SimulatorInitConfig.debug_viz``
    so they follow the same switch as the other debug overlays. Isaac Lab applies it in
    ``SensorBase.__init__`` and again in ``_initialize_impl`` whenever the marker handle is unset, so
    a ``set_debug_vis(False)`` issued between construction and scene initialization gets undone --
    sweep after the first reset if you need to toggle the markers at runtime.
    """
    return ContactSensorCfg(
        prim_path="/World/envs/env_.*/Robot/.*",
        # 0.0 refreshes on every scene.update(), i.e. once per physics step at any fps
        update_period=0.0,
        # Holosoma consumes net_forces_w only, sampled per substep by ContactSubstepRecorder; the
        # sensor's own history and the four air/contact-duration tensors serve no consumer.
        track_air_time=False,
        force_threshold=10.0,
        debug_vis=debug_vis,
    )
