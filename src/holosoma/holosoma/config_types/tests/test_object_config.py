"""Validation of ObjectConfig and its place in SceneConfig."""

from __future__ import annotations

from typing import Any

import pydantic
import pytest

from holosoma.config_types.scene import ObjectConfig, PhysicsConfig, RigidObjectConfig, SceneConfig

_XML = "holosoma/data/scene_objects/hinged_box/hinged_box.xml"


def _box(**kwargs: Any) -> ObjectConfig:
    return ObjectConfig(dof_names=["lid_hinge", "drawer_slide"], xml_file=_XML, **kwargs)


def test_default_positions_follow_dof_names_with_zero_for_unset() -> None:
    assert _box(default_joint_positions={"drawer_slide": 0.05}).default_dof_positions() == {
        "lid_hinge": 0.0,
        "drawer_slide": 0.05,
    }


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"dof_names": [], "dof_damping": {"lid_hinge": 0.1}}, "without dof_names"),
        ({"dof_names": ["lid_hinge", "lid_hinge"]}, "duplicate"),
        ({"default_joint_positions": {"hinge": 1.0}}, "Unknown joint name 'hinge'"),
        ({"dof_pos_limits": {"lid_hinge": (0.5, 1.6)}}, "outside configured position range"),
        ({"dof_stiffness": {"lid_hinge": -1.0}}, "dof_stiffness"),
        ({"dof_damping": {"lid_hinge": float("inf")}}, "dof_damping"),
        ({"physics": PhysicsConfig(mass=1.0)}, "cannot carry mass"),
    ],
)
def test_invalid_config_is_rejected(kwargs: dict[str, Any], match: str) -> None:
    fields = {"dof_names": ["lid_hinge", "drawer_slide"], "xml_file": _XML, **kwargs}
    with pytest.raises(pydantic.ValidationError, match=match):
        ObjectConfig(**fields)


def test_scene_splits_objects_by_their_joints() -> None:
    scene = SceneConfig(objects={"box": ObjectConfig(xml_file=_XML, physics=PhysicsConfig(mass=1.0)), "chest": _box()})
    assert list(scene.single_body_objects) == ["box"]
    assert list(scene.articulated_objects) == ["chest"]


def test_deprecated_rigid_objects_join_objects_with_a_warning() -> None:
    with pytest.warns(FutureWarning, match="rigid_objects is deprecated"):
        scene = SceneConfig(rigid_objects={"box": RigidObjectConfig(xml_file=_XML)}, objects={"chest": _box()})
    assert set(scene.standalone_objects) == {"box", "chest"}


def test_name_shared_across_object_maps_is_rejected() -> None:
    with pytest.raises(pydantic.ValidationError, match="Duplicate names"):
        SceneConfig(rigid_objects={"box": ObjectConfig(xml_file=_XML)}, objects={"box": _box()})
