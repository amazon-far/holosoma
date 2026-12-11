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
from holosoma.utils.path import resolve_asset_path
from holosoma.utils.robot_properties import resolve_dof_properties

if TYPE_CHECKING:
    from holosoma.config_types.robot import RobotConfig
    from holosoma.config_types.simulator import JointDriveCfg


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


def build_robot_articulation_cfg(
    robot_config: RobotConfig, joint_drive: JointDriveCfg | None = None
) -> ArticulationCfg:
    """Assemble the robot ``ArticulationCfg`` from ``robot_config``.

    Resolves the asset root, maps the shared ``link_physics`` onto IsaacLab rigid/collision/mass
    props (via the same converters scene objects use), builds the URDF-convert or USD spawn cfg,
    the initial-state cfg, and actuator groups with consistent property coverage. Pure config -> cfg: the
    caller instantiates the ``Articulation``.

    Without ``joint_drive`` the actuators are ``IdealPDActuatorCfg`` with zero gains (the action term computes the PD
    torque). ``joint_drive`` (the gains of the native PD drive, ``FullSimConfig.joint_drive``) builds
    ``ImplicitActuatorCfg`` groups carrying its stiffness and damping, so PhysX integrates the drive inside the solver.
    """
    robot_asset_cfg = robot_config.asset

    # Robot links map link_physics through the same converters as scene objects; each props cfg is
    # @apply_nested, so it reaches every link.
    robot_link_physics = robot_asset_cfg.link_physics
    robot_rigid_props = physics_to_rigid_body_props(robot_link_physics, fixed=False)

    # Gated on link_physics.isaacsim: a non-None cfg stamps PhysxCollisionAPI on every collider.
    robot_collision_props = (
        physics_to_collision_props(robot_link_physics)
        if robot_link_physics is not None and robot_link_physics.isaacsim is not None
        else None
    )

    # Density only: link_physics.mass is rejected by _validate_link_physics.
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

    spawn: sim_utils.UrdfFileCfg | sim_utils.UsdFileCfg
    if robot_asset_cfg.usd_file is None:
        # convert from urdf dynamically
        full_urdf_path = resolve_asset_path(robot_asset_cfg.urdf_file, robot_asset_cfg.asset_root)

        # Get local rank to avoid race conditions in multi-GPU setups
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        usd_conversion_dir = os.path.join(os.path.dirname(full_urdf_path), f"converted_rank{local_rank}")

        spawn = sim_utils.UrdfFileCfg(
            # IsaacLab's URDF spawn plus the URDF visual colours on the converted meshes (the importer leaves
            # STL visuals white); wrapped with ``clone`` like the stock spawner so env cloning still works.
            func=clone(spawn_from_urdf_with_visual_colors),
            usd_dir=usd_conversion_dir,
            asset_path=full_urdf_path,
            fix_base=robot_asset_cfg.fix_base_link,
            merge_fixed_joints=robot_asset_cfg.collapse_fixed_joints,
            replace_cylinders_with_capsules=robot_asset_cfg.replace_cylinder_with_capsule,
            force_usd_conversion=True,
            joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
                gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(
                    stiffness=0,
                    damping=0,
                ),
                target_type="none" if joint_drive is None else "position",
            ),
            activate_contact_sensors=True,
            rigid_props=robot_rigid_props,
            collision_props=robot_collision_props,
            mass_props=robot_mass_props,
            articulation_props=robot_articulation_props,
        )
    else:
        spawn = sim_utils.UsdFileCfg(
            usd_path=resolve_asset_path(robot_asset_cfg.usd_file, robot_asset_cfg.asset_root),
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

    return ArticulationCfg(
        prim_path="/World/envs/env_.*/Robot",
        spawn=spawn,
        init_state=init_state,
        actuators=actuators,
        soft_joint_pos_limit_factor=0.9,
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
