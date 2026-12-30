"""Validation of ObjectConfig and its place in SceneConfig."""

from __future__ import annotations

import dataclasses
from typing import Any

import pydantic
import pytest

from holosoma.config_types.scene import ObjectConfig, PhysicsConfig, RigidObjectConfig, SceneConfig, SceneFileConfig
from holosoma.utils.dof_properties import resolve_dof_properties

_XML = "holosoma/data/scene_objects/hinged_box/hinged_box.xml"


def _box(**kwargs: Any) -> ObjectConfig:
    return ObjectConfig(dof_names=["lid_hinge", "drawer_slide"], xml_file=_XML, **kwargs)


def test_default_positions_follow_dof_names_with_zero_for_unset() -> None:
    assert _box(default_joint_positions={"drawer_slide": 0.05}).default_dof_positions() == {
        "lid_hinge": 0.0,
        "drawer_slide": 0.05,
    }


def test_joint_tags_select_joints_in_defaults_and_tables() -> None:
    box = _box(
        joint_tags={"#moving": {"lid_hinge", "drawer_slide"}},
        default_joint_positions={"#moving": 0.05},
        dof_damping={"#moving": 0.2},
    )
    assert box.default_dof_positions() == {"lid_hinge": 0.05, "drawer_slide": 0.05}
    assert resolve_dof_properties(box).damping == {"lid_hinge": 0.2, "drawer_slide": 0.2}


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"dof_names": [], "dof_damping": {"lid_hinge": 0.1}}, "without dof_names"),
        ({"dof_names": ["lid_hinge", "lid_hinge"]}, "duplicate"),
        ({"default_joint_positions": {"hinge": 1.0}}, "Unknown joint name 'hinge'"),
        ({"dof_spring_rest": {"#lid": 1.0}}, "Unknown joint tag '#lid'"),
        ({"dof_pos_limits": {"lid_hinge": (0.5, 1.6)}}, "outside configured position range"),
        ({"dof_stiffness": {"lid_hinge": -1.0}}, "dof_stiffness"),
        ({"dof_vel_limits": {"lid_hinge": -1.0}}, "dof_vel_limits"),
        ({"dof_damping": {"lid_hinge": float("inf")}}, "dof_damping"),
        ({"physics": PhysicsConfig(mass=1.0)}, "cannot carry mass"),
        ({"joint_tags": {"#lid": {"hinge"}}}, "hinge"),
        ({"dof_names": [], "joint_tags": {"#lid": {"lid_hinge"}}}, "without dof_names"),
    ],
)
def test_invalid_config_is_rejected(kwargs: dict[str, Any], match: str) -> None:
    fields = {"dof_names": ["lid_hinge", "drawer_slide"], "xml_file": _XML, **kwargs}
    with pytest.raises(pydantic.ValidationError, match=match):
        ObjectConfig(**fields)


def test_deprecated_rigid_objects_join_objects_and_split_by_joints() -> None:
    with pytest.warns(FutureWarning, match="rigid_objects is deprecated"):
        scene = SceneConfig(rigid_objects={"box": RigidObjectConfig(xml_file=_XML)}, objects={"chest": _box()})  # type: ignore[call-arg]
    assert set(scene.objects) == {"box", "chest"}
    assert list(scene.single_body_objects) == ["box"]
    assert list(scene.articulated_objects) == ["chest"]


def test_deprecated_rigid_objects_read_and_replace_objects() -> None:
    scene = SceneConfig(objects={"box": ObjectConfig(xml_file=_XML)})
    with pytest.warns(FutureWarning, match="rigid_objects is deprecated"):
        edited = dict(scene.rigid_objects)
        edited["box"] = ObjectConfig(xml_file=_XML, position=[0.0, 0.0, 1.0])
        scene = dataclasses.replace(scene, rigid_objects=edited)  # type: ignore[call-arg]
    assert scene.objects["box"].position == [0.0, 0.0, 1.0]


def test_saved_rigid_objects_key_loads_into_objects() -> None:
    with pytest.warns(FutureWarning, match="rigid_objects is deprecated"):
        scene: SceneConfig = pydantic.TypeAdapter(SceneConfig).validate_python(
            {"rigid_objects": {"box": {"xml_file": _XML}}}
        )
    assert list(scene.objects) == ["box"]


def test_name_shared_with_a_scene_file_is_rejected() -> None:
    with pytest.raises(pydantic.ValidationError, match="Duplicate names"):
        SceneConfig(objects={"box": ObjectConfig(xml_file=_XML)}, scene_files={"box": SceneFileConfig(xml_path=_XML)})
