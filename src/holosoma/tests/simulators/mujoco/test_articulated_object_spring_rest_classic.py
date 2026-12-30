"""A sprung object joint settles at its spring rest position, which defaults to the joint's default position."""

from __future__ import annotations

import pytest

pytest.importorskip("torch")
pytest.importorskip("mujoco")

pytestmark = pytest.mark.mujoco_classic

from holosoma.config_types.scene import ObjectConfig, SceneConfig  # noqa: E402
from tests.simulators._sim_harness import step, steps_for_seconds  # noqa: E402
from tests.simulators.mujoco._build import build_classic_sim  # noqa: E402

_XML = "holosoma/data/scene_objects/hinged_box/hinged_box.xml"
_START = 0.3  # rad
_REST = 1.2  # rad, inside the asset's hinge range [0, 1.6]
# Stiff enough that gravity on the lid (about 0.15 N m) shifts the equilibrium by under 0.01 rad.
_STIFFNESS = 20.0  # N m/rad


@pytest.mark.parametrize(("spring_rest", "expected"), [({"lid_hinge": _REST}, _REST), (None, _START)])
def test_lid_settles_at_its_spring_rest(spring_rest: dict[str, float] | None, expected: float) -> None:
    box = ObjectConfig(
        dof_names=["lid_hinge", "drawer_slide"],
        xml_file=_XML,
        position=[0.0, 1.5, 0.3],
        fixed=True,
        default_joint_positions={"lid_hinge": _START},
        dof_stiffness={"lid_hinge": _STIFFNESS},
        dof_damping={"lid_hinge": 1.0},
        dof_spring_rest=spring_rest,
    )
    sim = build_classic_sim(SceneConfig(objects={"box": box}))
    assert sim.object_dof_pos("box")[0, 0].item() == pytest.approx(_START)
    step(sim, steps_for_seconds(sim, 2.0))
    assert sim.object_dof_pos("box")[0, 0].item() == pytest.approx(expected, abs=0.02)
