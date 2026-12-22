"""Resolve sparse per-DOF physical-property overrides of a robot or articulated object without changing its config."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, Protocol

from holosoma.utils.name_tags import (
    expand_joint_value_map,
    expand_name_assignments,
    expand_name_spec,
    validate_tag_table,
)


class DofPropertySource(Protocol):
    """An articulation config with sparse per-DOF property tables: a robot or an articulated object."""

    DEFAULTS_FIELD: ClassVar[str]
    """The config field holding its default joint positions, for error messages."""

    @property
    def dof_names(self) -> list[str]: ...
    @property
    def body_names(self) -> list[str]: ...
    @property
    def joint_tags(self) -> dict[str, set[str]]: ...
    @property
    def body_tags(self) -> dict[str, set[str]]: ...
    @property
    def dof_pos_limits(self) -> dict[str, tuple[float, float]] | None: ...
    @property
    def dof_vel_limits(self) -> dict[str, float] | None: ...
    @property
    def dof_effort_limits(self) -> dict[str, float] | None: ...
    @property
    def dof_armature(self) -> dict[str, float] | None: ...
    @property
    def dof_joint_friction(self) -> dict[str, float] | None: ...
    @property
    def dof_damping(self) -> dict[str, float] | None: ...
    @property
    def dof_stiffness(self) -> dict[str, float] | None: ...

    def default_dof_positions(self) -> dict[str, float]: ...


@dataclass(frozen=True)
class DofPropertyOverrides:
    position: dict[str, tuple[float, float]]
    velocity: dict[str, float]
    effort: dict[str, float]
    armature: dict[str, float]
    friction: dict[str, float]
    damping: dict[str, float]
    stiffness: dict[str, float]


def _ordered_dof_names(names: Sequence[Any], *, what: str) -> list[str]:
    if isinstance(names, (str, bytes)):
        raise TypeError(f"{what} names must be a sequence of DOF names, not {names!r}.")
    ordered = list(names)
    invalid = [(index, name) for index, name in enumerate(ordered) if not isinstance(name, str)]
    if invalid:
        raise TypeError(f"{what} names must be strings; invalid entries: {invalid}.")
    duplicates = sorted(name for name, count in Counter(ordered).items() if count > 1)
    if duplicates:
        raise ValueError(f"{what} names contain duplicate DOF(s): {duplicates}.")
    return ordered


def _ordered_values(values: Sequence[Any], *, what: str) -> list[Any]:
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{what} values must be a sequence, not {values!r}.")
    return list(values)


def _as_float(value: Any, *, what: str, index: int, name: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{what} value at index {index} for DOF {name!r} must be numeric, got {value!r}.") from exc


def dof_values_from_sequence(
    names: Sequence[str],
    values: Sequence[Any],
    *,
    what: str,
) -> dict[str, float]:
    """Build an exact-name DOF map from parallel ordered sequences.

    This validates authoring alignment and numeric conversion only. Field-specific
    physical constraints remain the responsibility of :class:`RobotConfig`.
    """
    ordered_names = _ordered_dof_names(names, what=what)
    ordered_values = _ordered_values(values, what=what)
    if len(ordered_names) != len(ordered_values):
        raise ValueError(f"{what} has {len(ordered_values)} values for {len(ordered_names)} DOF names.")
    return {
        name: _as_float(value, what=what, index=index, name=name)
        for index, (name, value) in enumerate(zip(ordered_names, ordered_values, strict=False))
    }


def dof_limits_from_sequences(
    names: Sequence[str],
    lower: Sequence[Any],
    upper: Sequence[Any],
    *,
    what: str = "DOF position limits",
) -> dict[str, tuple[float, float]]:
    """Build exact-name DOF limits from parallel name, lower, and upper sequences.

    This validates authoring alignment and numeric conversion only. Range semantics
    remain the responsibility of :class:`RobotConfig`.
    """
    ordered_names = _ordered_dof_names(names, what=what)
    ordered_lower = _ordered_values(lower, what=f"{what} lower")
    ordered_upper = _ordered_values(upper, what=f"{what} upper")
    if len(ordered_names) != len(ordered_lower) or len(ordered_names) != len(ordered_upper):
        raise ValueError(
            f"{what} has {len(ordered_lower)} lower and {len(ordered_upper)} upper values "
            f"for {len(ordered_names)} DOF names."
        )
    return {
        name: (
            _as_float(lo, what=f"{what} lower", index=index, name=name),
            _as_float(hi, what=f"{what} upper", index=index, name=name),
        )
        for index, (name, lo, hi) in enumerate(zip(ordered_names, ordered_lower, ordered_upper, strict=False))
    }


def resolve_dof_properties(
    config: DofPropertySource,
    *,
    label: str = "RobotConfig",
) -> DofPropertyOverrides:
    """Resolve sparse physical-property assignments to canonical names.

    Reject overlapping keys, invalid values, and defaults outside configured position limits.
    Unspecified joints retain asset values. ``label`` names the config in error messages.
    """

    def resolve(spec: Sequence[str]) -> list[str]:
        return expand_name_spec(spec, config.joint_tags, config.dof_names, kind="joint")

    positions = expand_name_assignments(
        config.dof_pos_limits or {}, resolve, what=f"{label}.dof_pos_limits", kind="DOF"
    )
    for name, (lower, upper) in positions.items():
        if math.isnan(lower) or math.isnan(upper) or lower > upper or lower == math.inf or upper == -math.inf:
            raise ValueError(f"{label}.dof_pos_limits: DOF {name!r} has invalid range [{lower}, {upper}].")

    defaults = config.default_dof_positions()
    for name, (lower, upper) in positions.items():
        default = defaults[name]
        if not lower <= default <= upper:
            raise ValueError(
                f"{label}.{config.DEFAULTS_FIELD}: "
                f"DOF {name!r} default {default} is outside configured position range [{lower}, {upper}]."
            )

    tables = {
        "dof_vel_limits": config.dof_vel_limits,
        "dof_effort_limits": config.dof_effort_limits,
        "dof_armature": config.dof_armature,
        "dof_joint_friction": config.dof_joint_friction,
        "dof_damping": config.dof_damping,
        "dof_stiffness": config.dof_stiffness,
    }
    scalar_maps = []
    for field, table in tables.items():
        values = expand_name_assignments(table or {}, resolve, what=f"{label}.{field}", kind="DOF")
        for name, value in values.items():
            finite_required = field not in ("dof_vel_limits", "dof_effort_limits")
            if math.isnan(value) or value < 0 or (finite_required and not math.isfinite(value)):
                raise ValueError(
                    f"{label}.{field}: DOF {name!r} needs a nonnegative "
                    f"{'finite ' if finite_required else ''}value, got {value}."
                )
        scalar_maps.append(values)
    return DofPropertyOverrides(positions, *scalar_maps)


def check_defaults_within_limits(
    config: DofPropertySource, limits: dict[str, tuple[float, float]], *, label: str = "RobotConfig"
) -> None:
    """Raise ``ValueError`` naming every DOF whose default lies outside its effective ``(lower, upper)`` limits.

    ``limits`` are the limits the simulation uses, asset or configured; DOFs without limits are omitted.
    """
    defaults = config.default_dof_positions()
    outside = [
        f"{name} {defaults[name]:g} not in [{lower:g}, {upper:g}]"
        for name, (lower, upper) in limits.items()
        if not lower - 1e-6 <= defaults[name] <= upper + 1e-6
    ]
    if outside:
        raise ValueError(
            f"{label}.{config.DEFAULTS_FIELD}: defaults outside the joint position limits: {', '.join(outside)}."
        )


def require_unique_names(names: Sequence[str], *, what: str) -> None:
    """Raise ``ValueError`` if ``names`` repeats an entry."""
    duplicates = sorted(name for name, count in Counter(names).items() if count > 1)
    if duplicates:
        raise ValueError(f"{what} has duplicate entries: {duplicates}")


def validate_articulation_names(config: DofPropertySource, *, label: str) -> None:
    """Check unique DOF and body names, the joint and body tag tables, and every per-DOF property table."""
    require_unique_names(config.dof_names, what=f"{label}.dof_names")
    require_unique_names(config.body_names, what=f"{label}.body_names")
    validate_tag_table(config.joint_tags, config.dof_names, kind="joint")
    validate_tag_table(config.body_tags, config.body_names, kind="body")
    resolve_dof_properties(config, label=label)


def expand_default_dof_positions(
    config: DofPropertySource, defaults: Mapping[str, float], *, label: str
) -> dict[str, float]:
    """Expand a name/tag -> default position table to exact DOF names in ``dof_names`` order; unspecified get zero."""
    supplied = expand_joint_value_map(
        defaults, config.joint_tags, config.dof_names, what=f"{label}.{config.DEFAULTS_FIELD}", required=False
    )
    return {name: supplied.get(name, 0.0) for name in config.dof_names}
