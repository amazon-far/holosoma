"""Scene-asset configuration types.

Declarative description of what is spawned into a scene — standalone objects,
rigid or with joints, scene files (USD/URDF), and their physics.
"""

from __future__ import annotations

import fnmatch
import warnings
from collections.abc import Mapping
from dataclasses import field
from typing import Annotated, Any, ClassVar

import tyro
from pydantic import ConfigDict, field_serializer, model_validator
from pydantic.dataclasses import dataclass
from pydantic_core import ArgsKwargs

import holosoma.config_values.light
from holosoma.config_types.light import DEFAULT_LIGHT_KEY, DefaultLightConfig, LightConfig
from holosoma.config_types.mujoco import MujocoGeomPhysicsConfig as MujocoPhysicsConfig
from holosoma.config_types.value_types import UnitQuaternionWXYZ
from holosoma.utils.config_registry import UseRegistry
from holosoma.utils.dof_properties import resolve_dof_properties
from holosoma.utils.name_tags import expand_joint_value_map, validate_tag_table

# Reject unknown fields on the physics configs so a typo'd or misplaced field (e.g. a damping
# field that belongs on ``physx``) fails loud at construction instead of being ignored.
_FORBID_EXTRA = ConfigDict(extra="forbid")


@dataclass(frozen=True, config=_FORBID_EXTRA)
class PhysXPhysicsConfig:
    """Rigid-body solver knobs for the PhysX solver (IsaacSim).

    They sit in their own sub-config, separate from IsaacSim's material settings, because they are
    PhysX solver semantics rather than surface properties.
    """

    linear_damping: float = 0.1
    """Linear velocity damping coefficient. Defaults to 0.1."""

    angular_damping: float = 0.1
    """Angular velocity damping coefficient. Defaults to 0.1."""

    max_linear_velocity: float = 1000.0
    """Maximum linear velocity limit. Defaults to 1000.0."""

    max_angular_velocity: float = 1000.0
    """Maximum angular velocity limit. Defaults to 1000.0."""


@dataclass(frozen=True, config=_FORBID_EXTRA)
class IsaacSimPhysicsConfig:
    """IsaacSim rigid-body physics: material (friction/restitution) and collision offsets.

    Friction/restitution map 1:1 to IsaacLab ``RigidBodyMaterialCfg`` (friction is a static/dynamic
    pair with combine modes). The collision offsets map to
    ``CollisionPropertiesCfg`` (``physxCollision:contactOffset``/``restOffset``). All are applied at
    spawn, so PhysX reads them when the body is first initialized.
    """

    static_friction: float = 1.0
    """Static friction coefficient. Defaults to 1.0."""

    dynamic_friction: float = 1.0
    """Dynamic friction coefficient. Defaults to 1.0."""

    restitution: float = 0.0
    """Bounce coefficient. Defaults to 0.0."""

    friction_combine_mode: str = "multiply"
    """Friction combination mode. Options: "multiply", "max", "min", "average". Defaults to "multiply"."""

    restitution_combine_mode: str = "multiply"
    """Restitution combination mode. Options: "multiply", "max", "min", "average". Defaults to "multiply"."""

    contact_offset: float | None = None
    """Collision contact offset in meters: distance at which PhysX starts generating contacts.
    ``None`` (default) keeps the asset's authored value. Required: >= ``rest_offset``."""

    rest_offset: float | None = None
    """Collision rest offset in meters: surface separation at rest. ``None`` (default) keeps the
    asset's authored value. Required: <= ``contact_offset``."""

    torsional_patch_radius: float | None = None
    """Radius (m) of the contact patch PhysX uses to apply torsional friction: the rotational
    friction resisting twist about the contact normal (a flat object spinning in place on a
    surface). 0 (or ``None``, the default) disables torsional friction; a non-zero radius enables it,
    scaled by the material's friction coefficients. Set it to roughly the contact-patch size."""

    @model_validator(mode="after")
    def _validate_offsets(self) -> IsaacSimPhysicsConfig:
        """PhysX requires contact_offset >= rest_offset; checked only when both are set."""
        if self.contact_offset is not None and self.rest_offset is not None and self.contact_offset < self.rest_offset:
            raise ValueError(
                f"IsaacSimPhysicsConfig.contact_offset ({self.contact_offset}) must be >= rest_offset "
                f"({self.rest_offset}); PhysX rejects contact_offset < rest_offset."
            )
        if self.torsional_patch_radius is not None and self.torsional_patch_radius < 0:
            raise ValueError(
                f"IsaacSimPhysicsConfig.torsional_patch_radius ({self.torsional_patch_radius}) must be >= 0."
            )
        return self


@dataclass(frozen=True, config=_FORBID_EXTRA)
class PhysicsConfig:
    """Unified physics configuration shared across simulators.

    Only the fields every backend interprets identically — ``mass`` (kg) and ``density``
    (kg/m^3) — live in the core. Everything that a given engine interprets in its own way is
    pushed into a backend-specific sub-config, so a field never silently means different things
    on different backends:

    - :class:`PhysXPhysicsConfig` (``physx``): solver damping / velocity limits, read by
      IsaacSim (PhysX semantics).
    - :class:`IsaacSimPhysicsConfig` (``isaacsim``): IsaacSim rigid-body material.
    - :class:`MujocoPhysicsConfig` (``mujoco``): MuJoCo geom friction/solver props.

    Friction is not a shared core field. Each engine models it differently (IsaacSim: a
    ``static_friction``/``dynamic_friction`` pair; MuJoCo: ``friction[0]`` of a 3-vector), so it
    lives in the per-backend sub-configs and there is no cross-check that the two agree. For
    cross-backend friction parity, set both (``isaacsim.static_friction``/``dynamic_friction`` and
    ``mujoco.friction``) to matching values; setting only one leaves the other backend at its
    defaults.
    """

    mass: float | None = None
    """Direct mass override in kg (highest priority). Defaults to None."""

    density: float | None = None
    """Density in kg/m³ for mass calculation (medium priority). Defaults to None."""

    physx: PhysXPhysicsConfig | None = None
    """PhysX solver knobs (damping / velocity limits) used by IsaacSim. Defaults to None."""

    isaacsim: IsaacSimPhysicsConfig | None = None
    """IsaacSim-specific physics configuration. Defaults to None."""

    mujoco: MujocoPhysicsConfig | None = None
    """MuJoCo-specific physics configuration. Defaults to None."""


@dataclass(frozen=True)
class ObjectPatternConfig:
    """Per-object override for bodies in a scene file, matched by name pattern."""

    physics: PhysicsConfig | None = None
    """Physics configuration to apply to matching objects. Defaults to None."""

    fixed: bool | None = None
    """Override whether matching bodies are static. ``None`` (default) keeps the file's
    own structure (free joint / movable base / dynamic body => free; jointless /
    fixed-to-world / kinematic => static); ``True``/``False`` forces static/free."""

    position_offset: list[float] | None = None
    """Per-body world-frame position offset ``[dx, dy, dz]`` added to the body's authored placement.
    ``None`` (default) keeps the authored placement."""


@dataclass(frozen=True)
class SceneFileConfig:
    """A multi-body scene file: ONE file expands to N registered bodies (1->N).

    Keyed in :attr:`SceneConfig.scene_files` by a file-scope namespace; each top-level body
    in the file becomes its own registered actor named ``{key}_{body}`` so two files (or a
    file and a standalone rigid object) never collide. A body is registered free (INDIVIDUAL)
    or static (SCENE) according to the
    FILE's own structure (a free joint / movable base / dynamic rigid body => free;
    jointless / fixed-to-world / kinematic => static), unless an ``object_configs`` entry
    overrides it with ``fixed``. Inter-body relative poses authored in the file are
    preserved; the whole file is placed at ``position``/``orientation`` (world pose).
    Tri-format like ObjectConfig.

    Two distinct, complementary controls:

    - WHICH bodies load: ``include_patterns`` / ``exclude_patterns`` (see
      :meth:`should_include`).
    - HOW the loaded bodies behave: ``object_configs`` (see :meth:`resolve_fixed` /
      :meth:`resolve_physics`). A body that matches NO ``object_configs``
      pattern still loads, keeping the file's own structural ``fixed`` and its authored physics.
    """

    # --- asset format (tri-format sibling fields, like ObjectConfig) ---
    usd_path: str | None = None
    """Path to USD scene file. Defaults to None."""

    urdf_path: str | None = None
    """Path to URDF scene file. Defaults to None."""

    xml_path: str | None = None
    """Path to MJCF/XML scene file. Defaults to None."""

    position: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    """Position offset [x, y, z]. Defaults to [0.0, 0.0, 0.0]."""

    orientation: UnitQuaternionWXYZ = field(
        default_factory=lambda: [1.0, 0.0, 0.0, 0.0], metadata={"validate_default": True}
    )
    """Unit quaternion [w, x, y, z]. Norm deviations up to 1e-4 are normalized."""

    include_patterns: list[str] = field(default_factory=lambda: ["*"])
    """Glob patterns (against bare body names) for WHICH bodies load. Default ``["*"]`` =
    all. A body must match at least one to load (see :meth:`should_include`). For an
    unauthored USD, listing body prim paths here also opts into a multi-body split."""

    exclude_patterns: list[str] = field(default_factory=list)
    """Glob patterns for bodies to DROP; takes precedence over ``include_patterns``.
    Defaults to empty list (drop nothing). See :meth:`should_include`."""

    # Suppress from the tyro CLI: a populated dict-of-dataclasses default DOES expose per-key
    # flags, but these keys are fnmatch globs (e.g. "*bottle_Actor_0001") that don't make usable
    # flag names. object_configs is set in presets, not on the CLI.
    object_configs: Annotated[dict[str, ObjectPatternConfig] | None, tyro.conf.Suppress] = None
    """Per-body OVERRIDES (``fixed`` / ``physics`` / ``position_offset``) by name pattern. Defaults
    to None. Set in scene presets (config_values); not overridable on the CLI."""

    asset_root: str | None = None
    """Root directory for resolving relative paths. Defaults to None."""

    def should_include(self, body_name: str) -> bool:
        """Whether a body of this file should load, per include/exclude patterns.

        The single subset-selection rule, shared by every backend (MuJoCo /
        IsaacSim) so a scene file's body set is identical regardless of which backend
        loads it. Semantics:

        1. ``exclude_patterns`` wins: a body matching ANY exclude pattern is dropped.
        2. ``include_patterns`` (default ``["*"]`` => everything) then gates the rest: a
           body must match at least one include pattern to load.

        Patterns are ``fnmatch`` globs against the bare body name; a leading ``*/`` is
        stripped (:meth:`_normalize_pattern`, shared with the ``object_configs`` resolvers)
        so file-path-style patterns (``*/free_box``) match the same everywhere.
        """

        def _matches_any(patterns: list[str]) -> bool:
            return any(fnmatch.fnmatch(body_name, self._normalize_pattern(p)) for p in patterns)

        if self.exclude_patterns and _matches_any(self.exclude_patterns):
            return False
        # Empty include list would match nothing; the field defaults to ["*"], and an
        # explicit [] is treated as "no include filter" (load everything not excluded).
        if not self.include_patterns:
            return True
        return _matches_any(self.include_patterns)

    @staticmethod
    def _normalize_pattern(pattern: str) -> str:
        """Strip a leading ``*/`` so file-path-style patterns match the bare body name.

        The single normalization for include/exclude filtering AND ``object_configs`` matching,
        so one pattern string means the same thing in both places.
        """
        return pattern.removeprefix("*/")

    def resolve_fixed(self, body_name: str, structural_default: bool) -> bool:
        """Whether ``body_name`` is static, applying any per-object config override.

        Defaults to ``structural_default`` (what the file's own structure says — freejoint
        / movable base / dynamic body => free; jointless / fixed / kinematic => static).
        An ``object_configs`` entry whose pattern matches the body and sets ``fixed`` to a
        non-None value overrides it. Shared by every backend so the rule is identical.
        """
        for pattern, obj_config in (self.object_configs or {}).items():
            if obj_config.fixed is not None and fnmatch.fnmatch(body_name, self._normalize_pattern(pattern)):
                return obj_config.fixed
        return structural_default

    def resolve_physics(self, body_name: str) -> PhysicsConfig | None:
        """Per-body physics override from ``object_configs``, or ``None`` if none matches.

        The first ``object_configs`` entry whose pattern matches ``body_name`` and carries a
        non-None ``physics`` wins. Shared by every backend so a scene file's per-body physics
        (mass/damping/material) is resolved identically whether it loads under
        IsaacSim, or MuJoCo — counterpart to :meth:`resolve_fixed` for the ``fixed`` field.
        """
        for pattern, obj_config in (self.object_configs or {}).items():
            if obj_config.physics is not None and fnmatch.fnmatch(body_name, self._normalize_pattern(pattern)):
                return obj_config.physics
        return None

    def resolve_position_offset(self, body_name: str) -> list[float] | None:
        """Per-body world-frame position offset from ``object_configs``, or ``None`` if none matches.

        First ``object_configs`` entry whose pattern matches ``body_name`` with a non-None
        ``position_offset`` wins; the offset is added to the body's composed world placement. Shared
        by every backend; counterpart to :meth:`resolve_fixed` / :meth:`resolve_physics`.
        """
        for pattern, obj_config in (self.object_configs or {}).items():
            if obj_config.position_offset is not None and fnmatch.fnmatch(body_name, self._normalize_pattern(pattern)):
                return obj_config.position_offset
        return None


@dataclass(frozen=True)
class ObjectConfig:
    """A standalone scene object, keyed in :attr:`SceneConfig.objects` by its actor name (the ObjectRegistry key).

    An object without ``dof_names`` is one rigid body. With them it is links joined by hinge/slide joints in a tree
    (a lid, flap or drawer): ``fixed`` welds the root link while the joints still move, ``physics`` applies to
    every link and cannot carry mass, and links collide with each other except across a joint. Joint state is
    served as ``object_dof_pos/<name>`` and ``object_dof_vel/<name>`` in ``dof_names`` order; joints are passive
    except for springs, damping and the torques applied with ``BaseSimulator.apply_object_torques``. Per-DOF tables
    follow :class:`RobotConfig`'s and override the asset only for the joints they name.
    """

    DEFAULTS_FIELD: ClassVar[str] = "default_joint_positions"

    # --- asset format (tri-format sibling fields) ---
    # what format is used depends on the simulator preference
    urdf_file: str | None = None
    usd_file: str | None = None
    xml_file: str | None = None

    asset_root: str | None = None
    """Optional per-asset root; falls back to SceneConfig.asset_root when None."""

    # --- placement & physics ---
    position: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    """Position [x, y, z] of the object's root body. Defaults to [0.0, 0.0, 0.0]."""

    orientation: UnitQuaternionWXYZ = field(
        default_factory=lambda: [1.0, 0.0, 0.0, 0.0], metadata={"validate_default": True}
    )
    """Root unit quaternion [w, x, y, z]. Norm deviations up to 1e-4 are normalized."""

    fixed: bool = False
    """If True the root body is static — attached to the world with no joint, so it holds
    its pose and never moves; registered as ObjectType.SCENE with a read-only pose. If
    False (default) it is a free body (ObjectType.INDIVIDUAL) with a free joint."""

    linear_velocity: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    """Initial world-frame linear velocity [vx, vy, vz] of the free root. Defaults to [0, 0, 0].
    A non-zero value on a ``fixed`` object is rejected by ``validate_velocity_requires_free``."""

    angular_velocity: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    """Initial angular velocity [wx, wy, wz] of the free root. Defaults to [0, 0, 0].
    A non-zero value on a ``fixed`` object is rejected by ``validate_velocity_requires_free``."""

    physics: PhysicsConfig | None = None
    """Physics configuration for the object. Defaults to None."""

    # --- joints (an object without them is one rigid body) ---
    dof_names: list[str] = field(default_factory=list)
    """Every non-fixed joint of the asset, each a named hinge/revolute or slide/prismatic joint. This order
    is the column order of the joint state on every backend. Empty for a rigid object."""

    body_names: list[str] = field(default_factory=list)
    """Links whose world poses and velocities are served as ``rigid_body_*_w/<name>``, in this order, as
    :attr:`RobotConfig.body_names` are for the robot. Defaults to none."""

    default_joint_positions: dict[str, float] = field(default_factory=dict)
    """Joint positions at spawn and reset (rad for hinges, m for slides) by exact ``dof_names`` entry.
    Unspecified joints start at zero. Also the rest position of every joint's spring, configured or authored."""

    dof_pos_limits: dict[str, tuple[float, float]] | None = None
    """Name -> (lower, upper) position bounds (rad / m). Unspecified joints keep asset limits."""
    dof_vel_limits: dict[str, float] | None = None
    """Name -> velocity limit (rad/s or m/s), as :attr:`RobotConfig.dof_vel_limits`: Isaac Sim enforces it as the
    joint's maximum velocity, MuJoCo reports it without enforcing it. Unspecified joints keep asset limits."""
    dof_armature: dict[str, float] | None = None
    """Name -> armature. Unspecified joints keep asset values."""
    dof_joint_friction: dict[str, float] | None = None
    """Name -> joint friction, as :attr:`RobotConfig.dof_joint_friction`. Unspecified joints keep asset values."""
    dof_damping: dict[str, float] | None = None
    """Name -> passive damping (N m s/rad for hinges, N s/m for slides). Unspecified joints keep asset values."""
    dof_stiffness: dict[str, float] | None = None
    """Name -> passive spring stiffness (N m/rad for hinges, N/m for slides). Unspecified joints keep asset
    values."""

    joint_tags: dict[str, set[str]] = field(default_factory=dict)
    """Named groups of ``dof_names``, declared and referenced with a leading ``#``, as
    :attr:`RobotConfig.joint_tags`. Usable as keys of ``default_joint_positions`` and the ``dof_*`` tables, and in
    the joint randomization terms' ``joints``."""

    body_tags: dict[str, set[str]] = field(default_factory=dict)
    """Named groups of ``body_names``, declared and referenced with a leading ``#``, as
    :attr:`RobotConfig.body_tags`."""

    @field_serializer("body_tags", "joint_tags")
    def _serialize_tags(self, tags: dict[str, set[str]]) -> dict[str, list[str]]:
        """Serialize set membership as sorted arrays for saved configurations."""
        return {tag: sorted(members) for tag, members in sorted(tags.items())}

    @property
    def dof_effort_limits(self) -> dict[str, float] | None:
        """Passive joints take no effort limits."""
        return None

    def default_dof_positions(self) -> dict[str, float]:
        """Exact DOF names to default joint positions, in ``dof_names`` order; unspecified joints get zero."""
        supplied = expand_joint_value_map(
            self.default_joint_positions,
            self.joint_tags,
            self.dof_names,
            what="ObjectConfig.default_joint_positions",
            required=False,
        )
        return {name: supplied.get(name, 0.0) for name in self.dof_names}

    @model_validator(mode="after")
    def validate_velocity_requires_free(self) -> ObjectConfig:
        """A static (``fixed=True``) object is welded to the world and cannot move, so an
        initial velocity on it can never take effect."""
        if self.fixed and (any(self.linear_velocity) or any(self.angular_velocity)):
            raise ValueError(
                f"A fixed=True (static) ObjectConfig sets a non-zero "
                f"initial velocity (linear_velocity={self.linear_velocity}, "
                f"angular_velocity={self.angular_velocity}). A static object is welded to the "
                f"world and cannot move; set fixed=False for a moving body, or leave the "
                f"velocities at zero."
            )
        return self

    @model_validator(mode="after")
    def _validate_dofs(self) -> ObjectConfig:
        joint_fields = {
            "body_names": self.body_names,
            "default_joint_positions": self.default_joint_positions,
            "dof_pos_limits": self.dof_pos_limits,
            "dof_vel_limits": self.dof_vel_limits,
            "dof_armature": self.dof_armature,
            "dof_joint_friction": self.dof_joint_friction,
            "dof_damping": self.dof_damping,
            "dof_stiffness": self.dof_stiffness,
            "joint_tags": self.joint_tags,
            "body_tags": self.body_tags,
        }
        if not self.dof_names:
            if set_fields := sorted(name for name, value in joint_fields.items() if value):
                raise ValueError(f"ObjectConfig sets {set_fields} without dof_names; a rigid object has no joints.")
            return self
        if len(set(self.dof_names)) != len(self.dof_names):
            raise ValueError(f"ObjectConfig.dof_names has duplicate entries: {self.dof_names}")
        if len(set(self.body_names)) != len(self.body_names):
            raise ValueError(f"ObjectConfig.body_names has duplicate entries: {self.body_names}")
        validate_tag_table(self.joint_tags, self.dof_names, kind="joint")
        validate_tag_table(self.body_tags, self.body_names, kind="body")
        if self.physics is not None and self.physics.mass is not None:
            raise ValueError(
                "ObjectConfig.physics applies to every link of an object with joints and cannot carry mass; set link "
                "masses in the asset or use density."
            )
        resolve_dof_properties(self, label="ObjectConfig")
        return self


RigidObjectConfig = ObjectConfig
"""Deprecated name of :class:`ObjectConfig`."""


_RIGID_OBJECTS_DEPRECATED = "SceneConfig.rigid_objects is deprecated and will be removed: use SceneConfig.objects."


def _merge_rigid_objects(arguments: Mapping[str, Any]) -> dict[str, Any]:
    merged = dict(arguments)
    if rigid_objects := merged.pop("rigid_objects"):  # saved configs carry an empty one
        warnings.warn(_RIGID_OBJECTS_DEPRECATED, FutureWarning, stacklevel=4)
        merged["objects"] = {**(merged.get("objects") or {}), **rigid_objects}
    return merged


def object_label(name: str) -> str:
    """How error messages name standalone object ``name``."""
    return f"objects[{name!r}]"


@dataclass(frozen=True)
class SceneConfig:
    """Composition of scene assets for the simulator."""

    replicate_physics: bool = True
    """Whether to reuse physics properties across duplicated assets (IsaacSim's env cloner only;
    the other backends have no equivalent knob and ignore it)."""

    asset_root: str | None = None
    """Optional root directory for relative asset paths."""

    scene_files: dict[str, SceneFileConfig] = field(default_factory=dict)
    """Scene files (USD/URDF) to load, keyed by file-scope namespace; registered bodies
    are ``{key}_{body}``. The key must not collide with any object key."""

    objects: dict[str, ObjectConfig] = field(default_factory=dict)
    """Standalone objects, rigid or with joints, keyed by actor name (the ObjectRegistry key)."""

    env_spacing: float = 20.0
    """Distance between parallel environments in the grid layout."""

    # Named lights for the scene, assembled by a scene preset. Three modes:
    #   {"default_light": DefaultLightConfig()} (default): each backend authors its own default lighting
    #       — Isaac Sim a directional sun, MuJoCo its headlight.
    #   {} (empty): author no lights (MuJoCo headlight off too), leaving only the scene's baked lights.
    #   {name: DomeLightConfig(), ...} (populated): author exactly those lights.
    # Override a light's fields on the CLI with ``--scene.lights.<name>.<field>``; enabled=False omits it.
    lights: dict[str, Annotated[LightConfig, UseRegistry(holosoma.config_values.light.LIGHT_REGISTRY)]] = field(
        default_factory=lambda: {DEFAULT_LIGHT_KEY: DefaultLightConfig()}
    )

    @property
    def rigid_objects(self) -> dict[str, ObjectConfig]:
        """Deprecated synonym of :attr:`objects`."""
        warnings.warn(_RIGID_OBJECTS_DEPRECATED, FutureWarning, stacklevel=2)
        return self.objects

    @model_validator(mode="before")
    @classmethod
    def _accept_rigid_objects(cls, data: Any) -> Any:
        """Merge a deprecated ``rigid_objects`` argument or saved-config key into ``objects``; its entries win."""
        if isinstance(data, ArgsKwargs):
            if data.kwargs is None or "rigid_objects" not in data.kwargs:
                return data
            return ArgsKwargs(data.args, _merge_rigid_objects(data.kwargs))
        if isinstance(data, dict) and "rigid_objects" in data:
            return _merge_rigid_objects(data)
        return data

    @property
    def articulated_objects(self) -> dict[str, ObjectConfig]:
        """The standalone objects with joints."""
        return {name: obj for name, obj in self.objects.items() if obj.dof_names}

    @property
    def single_body_objects(self) -> dict[str, ObjectConfig]:
        """The standalone objects without joints, each one rigid body."""
        return {name: obj for name, obj in self.objects.items() if not obj.dof_names}

    def static_object_names(self, scene_file_static_names: set[str]) -> set[str]:
        """Names of every static actor: fixed standalone objects plus the given static scene-file bodies."""
        return {name for name, obj in self.objects.items() if obj.fixed} | scene_file_static_names

    @model_validator(mode="after")
    def validate_unique_names(self) -> SceneConfig:
        """Names are ObjectRegistry keys and must be unique across the whole scene.

        Keys are unique within each dict by construction; the remaining hazard is a key
        shared between ``objects`` and ``scene_files`` (their namespaces are one space), which
        would let a file body (``{file}_{body}``) silently shadow a standalone object, so reject
        overlaps up front (the registry is the final backstop).
        """
        dupes = set(self.objects) & set(self.scene_files)
        if dupes:
            raise ValueError(
                f"Duplicate names across scene objects/scene_files: {sorted(dupes)}. "
                f"Each objects and scene_files name must be unique."
            )
        return self
