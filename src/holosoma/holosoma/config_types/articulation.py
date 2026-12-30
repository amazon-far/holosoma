"""Joint and body fields shared by the robot and articulated scene objects."""

from __future__ import annotations

from dataclasses import field
from operator import attrgetter
from typing import ClassVar

from pydantic import field_serializer
from pydantic.dataclasses import dataclass

from holosoma.utils.dof_properties import require_unique_names, resolve_dof_properties
from holosoma.utils.name_tags import expand_joint_value_map, validate_tag_table


@dataclass(frozen=True, kw_only=True)
class ArticulationConfig:
    """Named joints and bodies of an articulation, with sparse name/tag tables overriding asset joint properties.

    Subclasses hold the default joint positions at the dotted path :attr:`DEFAULTS_FIELD`.
    """

    DEFAULTS_FIELD: ClassVar[str]
    """Dotted path of the name/tag -> default joint position table."""

    dof_names: list[str] = field(default_factory=list)
    """Every non-fixed joint, each a named hinge/revolute or slide/prismatic joint. This order is the column
    order of the joint state on every backend, independent of asset enumeration."""

    body_names: list[str] = field(default_factory=list)
    """Links whose world poses and velocities are served, in this order."""

    dof_pos_limits: dict[str, tuple[float, float]] | None = None
    """Name/tag -> (lower, upper) position bounds (rad / m). Unspecified joints keep asset limits."""
    dof_vel_limits: dict[str, float] | None = None
    """Name/tag -> velocity limit (rad/s or m/s). Unspecified joints keep asset limits.
    MuJoCo reports these values (otherwise infinity), but does not enforce joint velocity limits."""
    dof_armature: dict[str, float] | None = None
    """Name/tag -> armature. Unspecified joints keep asset values."""
    dof_joint_friction: dict[str, float] | None = None
    """Name/tag -> joint friction. Unspecified joints keep asset values. MuJoCo uses friction loss
    (N m for hinges, N for slides); PhysX uses a dimensionless coefficient."""
    dof_damping: dict[str, float] | None = None
    """Name/tag -> passive joint damping (N m s/rad for hinges, N s/m for slides), a torque opposing joint velocity
    on top of any drive's. Unspecified joints keep asset values, except robot joints on Isaac Sim, which add none."""

    body_tags: dict[str, set[str]] = field(default_factory=dict)
    """Named groups of bodies, declared and referenced with a leading ``#``
    (``{"#feet": ["left_ankle_roll_link", "right_ankle_roll_link"]}``). Entries are exact ``body_names``
    entries or other ``#tags``. ``#all`` always selects every current body and cannot be declared. Used by
    tag-aware term parameters, e.g. a termination term's ``bodies=["#root", "#hip_links"]`` or the
    mass-randomization ``link_bodies``; see ``holosoma.utils.name_tags``."""

    joint_tags: dict[str, set[str]] = field(default_factory=dict)
    """Named groups of DOFs, same syntax as ``body_tags`` over ``dof_names``.
    Tags are sets. Duplicate members collapse, and declaration order has no meaning.
    ``#all`` always selects every current DOF and cannot be declared. Used by action/controller parameters,
    default joint position and ``dof_*`` table keys, the joint randomization terms' ``joints``, or
    algorithm configurations such as symmetry augmentation's two-joint ``#mirror_*`` tags."""

    @property
    def dof_effort_limits(self) -> dict[str, float] | None:
        """Name/tag -> effort limit; None unless the subclass has actuated joints."""
        return None

    @property
    def dof_stiffness(self) -> dict[str, float] | None:
        """Name/tag -> passive spring stiffness; None unless the subclass has passive springs."""
        return None

    @field_serializer("body_tags", "joint_tags")
    def _serialize_tags(self, tags: dict[str, set[str]]) -> dict[str, list[str]]:
        """Serialize set membership as sorted arrays for saved configurations."""
        return {tag: sorted(members) for tag, members in sorted(tags.items())}

    def default_dof_positions(self) -> dict[str, float]:
        """Return a fresh, validated map of exact DOF names to default joint positions.

        Expands tags in ``dof_names`` order without modifying the config. Unspecified joints get zero;
        overlapping assignments and non-finite values are rejected (rad for hinges, m for slides).
        Use ``list(result.values())`` for a vector.
        """
        supplied = expand_joint_value_map(
            attrgetter(self.DEFAULTS_FIELD)(self),
            self.joint_tags,
            self.dof_names,
            what=f"{type(self).__name__}.{self.DEFAULTS_FIELD}",
            required=False,
        )
        return {name: supplied.get(name, 0.0) for name in self.dof_names}

    def _validate_joints_and_bodies(self) -> None:
        """Check unique DOF and body names, both tag tables, and every per-DOF table; for subclass validators."""
        label = type(self).__name__
        require_unique_names(self.dof_names, what=f"{label}.dof_names")
        require_unique_names(self.body_names, what=f"{label}.body_names")
        validate_tag_table(self.joint_tags, self.dof_names, kind="joint")
        validate_tag_table(self.body_tags, self.body_names, kind="body")
        resolve_dof_properties(self, label=label)
