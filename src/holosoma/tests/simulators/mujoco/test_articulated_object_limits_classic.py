"""Default joint positions are checked against the joint limits the simulation uses, asset or configured."""

from __future__ import annotations

import pytest

pytest.importorskip("torch")
pytest.importorskip("mujoco")

pytestmark = pytest.mark.mujoco_classic

from holosoma.config_types.scene import ArticulatedObjectConfig, SceneConfig  # noqa: E402
from tests.simulators.mujoco._build import build_classic_sim  # noqa: E402

_XML = "holosoma/data/scene_objects/hinged_box/hinged_box.xml"


def _scene(**kwargs: object) -> SceneConfig:
    box = ArticulatedObjectConfig(
        dof_names=["lid_hinge", "drawer_slide"],
        xml_file=_XML,
        position=[0.0, 1.5, 0.3],
        fixed=True,
        default_joint_positions={"lid_hinge": 2.0},  # the asset's hinge range is [0, 1.6]
        **kwargs,  # type: ignore[arg-type]
    )
    return SceneConfig(articulated_objects={"box": box})


def test_default_outside_the_asset_limits_is_rejected() -> None:
    with pytest.raises(ValueError, match="defaults outside the joint position limits: lid_hinge 2 not in"):
        build_classic_sim(_scene())


def test_configured_limits_admit_the_default() -> None:
    sim = build_classic_sim(_scene(dof_pos_limits={"lid_hinge": (0.0, 2.5)}))
    assert sim.object_dof_pos("box")[0, 0].item() == pytest.approx(2.0)
