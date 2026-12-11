"""
Utility functions for working with USD prims in IsaacSim.
"""

from __future__ import annotations

import fnmatch
from typing import Any

import numpy as np
import numpy.typing as npt
import omni
import omni.log
import omni.usd
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics


def get_current_stage() -> Usd.Stage:
    return omni.usd.get_context().get_stage()


def is_rigid_body_enabled(prim: Usd.Prim) -> bool:
    """Whether a prim has an enabled USD rigid-body API."""
    if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
        return False
    attr = UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr()
    return not (attr and attr.HasAuthoredValue()) or bool(attr.Get())


def authored_kinematic_enabled(prim: Usd.Prim) -> bool | None:
    """The authored ``kinematicEnabled`` of a prim's ``RigidBodyAPI``, or None when unauthored."""
    attr = UsdPhysics.RigidBodyAPI(prim).GetKinematicEnabledAttr()
    return bool(attr.Get()) if attr and attr.HasAuthoredValue() else None


def resolve_robot_root_prim_expression(stage: Usd.Stage | None = None) -> str:
    """Find the asset's articulation root independently of the observation body order."""
    stage = stage or get_current_stage()
    root_path = "/World/envs/env_0/Robot"
    robot = stage.GetPrimAtPath(root_path)
    roots = [prim for prim in Usd.PrimRange(robot) if prim.HasAPI(UsdPhysics.ArticulationRootAPI)]
    if len(roots) != 1:
        raise ValueError(f"Expected one robot articulation root below '{root_path}', found {len(roots)}.")
    root = roots[0]
    # A fixed articulation may author the API on its world weld instead of its root link.
    if root.IsA(UsdPhysics.Joint):
        joint = UsdPhysics.Joint(root)
        targets = joint.GetBody0Rel().GetTargets() + joint.GetBody1Rel().GetTargets()
        bodies = [target for target in targets if str(target).startswith(root_path + "/")]
        if len(bodies) != 1:
            raise ValueError(f"Robot root joint '{root.GetPath()}' must attach exactly one robot body to the world.")
        root = stage.GetPrimAtPath(bodies[0])
    return str(root.GetPath()).replace("/env_0/", "/env_.*/", 1)


def _is_geometry_of_matching_link(
    prim: Usd.Prim, matching_paths: set[Sdf.Path], joint_link_paths: set[Sdf.Path]
) -> bool:
    """Recognize geometry by schema and ownership, independently of exporter directory names.

    A geometry wrapper repeating an ancestor link's name belongs to that link. A separate
    link reusing that name must establish its identity with RigidBodyAPI (even disabled) or
    a joint-body relationship. Ordinary differently named frames remain candidates.
    """
    if prim.HasAPI(UsdPhysics.RigidBodyAPI) or prim.GetPath() in joint_link_paths:
        return False
    descendants = iter(Usd.PrimRange(prim, Usd.TraverseInstanceProxies()))
    is_geometry = False
    for descendant in descendants:
        if descendant.HasAPI(UsdPhysics.RigidBodyAPI) or descendant.GetPath() in joint_link_paths:
            descendants.PruneChildren()
        elif descendant.IsA(UsdGeom.Gprim):
            is_geometry = True
            break
    parent = prim.GetParent()
    while parent.IsValid():
        if parent.GetPath() in matching_paths:
            return is_geometry
        # A mesh owned by another body is not a link. An Xform with a different name
        # can be a fixed mount with its own geometry, so retain that frame.
        if parent.HasAPI(UsdPhysics.RigidBodyAPI):
            return bool(prim.IsA(UsdGeom.Gprim))
        parent = parent.GetParent()
    return False


def _find_robot_link_prim(link_name: str, stage: Usd.Stage) -> Usd.Prim:
    robot_root_path = "/World/envs/env_0/Robot"
    robot_root = stage.GetPrimAtPath(robot_root_path)
    if not robot_root.IsValid():
        raise ValueError(f"Cannot resolve robot link '{link_name}': prim '{robot_root_path}' does not exist.")

    prims = list(Usd.PrimRange(robot_root, Usd.TraverseInstanceProxies()))
    joint_link_paths = {
        path
        for prim in prims
        if prim.IsA(UsdPhysics.Joint)
        for path in (
            UsdPhysics.Joint(prim).GetBody0Rel().GetTargets() + UsdPhysics.Joint(prim).GetBody1Rel().GetTargets()
        )
    }
    matches = [prim for prim in prims if prim.GetName() == link_name and UsdGeom.Xformable(prim)]
    # USD exports can reuse a link's name for its visual/collision mesh. Resolve those
    # descendants to the matching link before checking uniqueness.
    matching_paths = {prim.GetPath() for prim in matches}
    matches = [prim for prim in matches if not _is_geometry_of_matching_link(prim, matching_paths, joint_link_paths)]
    if len(matches) != 1:
        paths = [str(prim.GetPath()) for prim in matches]
        raise ValueError(
            f"Cannot resolve robot link '{link_name}' below '{robot_root_path}': "
            f"expected one matching prim, found {len(matches)} ({paths})."
        )
    return matches[0]


def resolve_robot_link_prim_expression(link_name: str, stage: Usd.Stage | None = None) -> str:
    """Resolve a configured body name to its per-environment Isaac prim expression.

    URDF importers may preserve an extra root link, placing robot bodies below paths such as
    ``Robot/import_root/base_link`` instead of directly below ``Robot``. Holosoma body names
    remain plain link names across backends, so Isaac adapters resolve the imported hierarchy
    from env 0 and return the equivalent expression for every environment.
    """
    stage = stage or get_current_stage()
    robot_root_path = "/World/envs/env_0/Robot"
    suffix = str(_find_robot_link_prim(link_name, stage).GetPath())[len(robot_root_path) :]
    return f"/World/envs/env_.*/Robot{suffix}"


def resolve_robot_link_rigid_body_prim_expression(link_name: str, stage: Usd.Stage | None = None) -> str:
    """Resolve a source robot link to the Isaac rigid body that owns its geometry."""
    stage = stage or get_current_stage()
    robot_root_path = "/World/envs/env_0/Robot"
    prim = _find_robot_link_prim(link_name, stage)
    while prim.IsValid() and str(prim.GetPath()).startswith(robot_root_path):
        if is_rigid_body_enabled(prim):
            suffix = str(prim.GetPath())[len(robot_root_path) :]
            return f"/World/envs/env_.*/Robot{suffix}"
        prim = prim.GetParent()
    raise ValueError(f"Robot link '{link_name}' is not owned by a rigid body below '{robot_root_path}'.")


def find_matching_prims(
    root_path: str, pattern: str = "*", include_root: bool = False, stage: Usd.Stage | None = None
) -> list[Usd.Prim]:
    """Find all prims under a root path that match a pattern.

    Args:
        stage: USD stage to search
        root_path: Base path to start searching from
        pattern: Pattern to match against relative paths (using fnmatch)
        include_root: Whether to include the root prim in results if it matches

    Returns:
        List of matching Usd.Prim objects
    """
    stage = stage or get_current_stage()

    matching_prims: list[Usd.Prim] = []
    root_prim = stage.GetPrimAtPath(root_path)
    if not root_prim.IsValid():
        return matching_prims

    # Process the root prim if requested
    if include_root and fnmatch.fnmatch("", pattern):
        matching_prims.append(root_prim)

    # Recursively traverse and match pattern, but only return top-level matches
    def _traverse_prims(prim: Usd.Prim, base_path: str, matched_ancestors: set[str] | None = None) -> None:
        if matched_ancestors is None:
            matched_ancestors = set()

        for child in prim.GetChildren():
            path = str(child.GetPath())
            rel_path = path[len(base_path) :]

            # Check if this prim matches the pattern
            if fnmatch.fnmatch(rel_path, pattern):
                # Only add if none of its ancestors have already matched
                is_top_level_match = True
                for ancestor_path in matched_ancestors:
                    if path.startswith(ancestor_path + "/"):
                        is_top_level_match = False
                        break

                if is_top_level_match:
                    matching_prims.append(child)
                    # Add this path to matched ancestors for its descendants
                    new_matched_ancestors = matched_ancestors | {path}
                    _traverse_prims(child, base_path, new_matched_ancestors)
                else:
                    # This is a descendant of an already matched prim, skip it
                    # but continue traversing in case there are other matches
                    _traverse_prims(child, base_path, matched_ancestors)
            else:
                # This prim doesn't match, continue traversing with same matched ancestors
                _traverse_prims(child, base_path, matched_ancestors)

    _traverse_prims(root_prim, root_path)
    return matching_prims


def log_robot_properties(robot_path: str, pattern: str = "*", stage: Usd.Stage | None = None) -> None:
    """Log mass properties and velocity limits of robot links matching a pattern.

    Args:
        stage: USD stage
        robot_path: Base path to the robot prim
        pattern: Pattern to match link names (e.g. "*" for all, "*/hand/*" for hand links)
    """

    from prettytable import PrettyTable
    from pxr import PhysxSchema

    # Default to current stage
    stage = stage or get_current_stage()

    # Find all matching prims under the robot
    matching_prims = find_matching_prims(robot_path, pattern, stage=stage)

    # Create table for mass properties
    mass_table = PrettyTable()
    mass_table.title = f"Robot Mass Properties (Pattern: {pattern})"
    mass_table.field_names = ["Name", "Mass (kg)", "Center of Mass", "Diagonal Inertia", "Principal Axes"]
    mass_table.align["Name"] = "l"

    # Create table for velocity limits
    velocity_table = PrettyTable()
    velocity_table.title = f"Robot Velocity Limits (Pattern: {pattern})"
    velocity_table.field_names = ["Name", "Max Linear Velocity", "Max Angular Velocity", "Max Joint Velocity"]
    velocity_table.align["Name"] = "l"

    # Process each matching prim
    for prim in matching_prims:
        name = prim.GetName()

        # Check if prim has mass properties
        if prim.HasAPI(UsdPhysics.MassAPI):
            mass_api = UsdPhysics.MassAPI(prim)

            mass_attr = mass_api.GetMassAttr()
            com_attr = mass_api.GetCenterOfMassAttr()
            inertia_attr = mass_api.GetDiagonalInertiaAttr()
            axes_attr = mass_api.GetPrincipalAxesAttr()
            axes = axes_attr.Get() if axes_attr else None
            mass_table.add_row(
                [
                    name,
                    f"{float(mass_attr.Get())}" if mass_attr else "-",
                    str([float(x) for x in com_attr.Get()]) if com_attr else "-",
                    str([float(x) for x in inertia_attr.Get()]) if inertia_attr else "-",
                    "-" if axes is None else str([float(axes.GetReal()), *(float(x) for x in axes.GetImaginary())]),
                ]
            )

        # Get velocity limits from both APIs
        max_linear_vel: Any = "-"
        max_angular_vel: Any = "-"
        max_joint_vel: Any = "-"

        # Check PhysxRigidBodyAPI for linear/angular velocity limits
        if prim.HasAPI(PhysxSchema.PhysxRigidBodyAPI):
            physx_api = PhysxSchema.PhysxRigidBodyAPI(prim)

            # Get max linear velocity
            if physx_api.GetMaxLinearVelocityAttr():
                max_linear_vel = physx_api.GetMaxLinearVelocityAttr().Get()
                if isinstance(max_linear_vel, float):
                    max_linear_vel = f"{max_linear_vel}"

            # Get max angular velocity
            if physx_api.GetMaxAngularVelocityAttr():
                max_angular_vel = physx_api.GetMaxAngularVelocityAttr().Get()
                if isinstance(max_angular_vel, float):
                    max_angular_vel = f"{max_angular_vel}"

        # Check PhysxJointAPI for joint velocity limit
        if prim.HasAPI(PhysxSchema.PhysxJointAPI):
            joint_api = PhysxSchema.PhysxJointAPI(prim)
            if joint_api.GetMaxJointVelocityAttr():
                max_joint_vel = joint_api.GetMaxJointVelocityAttr().Get()
                if isinstance(max_joint_vel, float):
                    max_joint_vel = f"{max_joint_vel}"

        # Add velocity limits to table if any limits are defined
        if max_linear_vel != "-" or max_angular_vel != "-" or max_joint_vel != "-":
            velocity_table.add_row([name, max_linear_vel, max_angular_vel, max_joint_vel])

    # Print tables
    if mass_table.rows:
        omni.log.info("\n" + mass_table.get_string())
    else:
        omni.log.info(f"No prims with mass properties found matching pattern: {pattern}")

    if velocity_table.rows:
        omni.log.info("\n" + velocity_table.get_string())
    else:
        omni.log.info(f"No prims with velocity limits found matching pattern: {pattern}")


def compute_world_transform(stage: Usd.Stage, prim_path: str) -> Gf.Matrix4d:
    """Compute the world transform matrix for a prim.

    Args:
        stage: USD stage
        prim_path: Path to the prim

    Returns:
        Gf.Matrix4d: World transform matrix
    """
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        omni.log.warn(f"Invalid prim path for transform computation: {prim_path}")
        return Gf.Matrix4d(1.0)  # Return identity matrix

    # UsdGeom.Xformable works for all transformable prims and handles hierarchy automatically
    xformable = UsdGeom.Xformable(prim)
    if xformable:
        return xformable.ComputeLocalToWorldTransform(Usd.TimeCode.Default())

    return Gf.Matrix4d(1.0)  # Fallback to identity


def get_pose(transform: Gf.Transform) -> tuple[npt.NDArray[np.float64], tuple[float, float, float, float]]:
    """Extract position and rotation from a transform.

    Args:
        transform: Gf.Transform object

    Returns:
        Tuple of (position_array, rotation_tuple) where:
        - position_array: numpy array of (x, y, z)
        - rotation_tuple: (w, x, y, z) quaternion
    """
    translation: Gf.Vec3d = transform.GetTranslation()
    rotation: Gf.Quatd = transform.GetRotation().GetQuat()
    rot_tuple = (rotation.real, rotation.imaginary[0], rotation.imaginary[1], rotation.imaginary[2])
    return np.array(translation), rot_tuple


def set_instanceable(stage: Usd.Stage, prim_path: str, instanceable: bool = True) -> bool:
    """Set the instanceable flag on a prim and (when clearing) its whole subtree.

    Clearing must cover descendants too: a nested instanceable prim hides its children from
    ``Usd.PrimRange``/``stage.Traverse`` (instance proxies), so physics edits and the composition
    validator would silently miss geometry living inside it. Paths are collected before mutating
    (flipping instanceable mid-traversal is undefined).

    Args:
        stage: The USD stage containing the prim
        prim_path: Path to the prim to modify
        instanceable: True to make instanceable (root only), False to clear root + subtree

    Returns:
        bool: True if flag was set, False if prim not found
    """
    prim = stage.GetPrimAtPath(prim_path)
    if not prim:
        return False

    prim.SetInstanceable(instanceable)
    if not instanceable:
        # TraverseInstanceProxies so prims INSIDE still-instanced subtrees are found too.
        paths = [p.GetPath() for p in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()) if p.IsInstanceable()]
        for path in paths:
            sub = stage.GetPrimAtPath(path)
            if sub:
                sub.SetInstanceable(False)
    return True
