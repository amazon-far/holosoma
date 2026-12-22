"""Articulated-object loading in ``MujocoSceneManager.add_object`` -- MJCF-string tests, no simulator build."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from pathlib import Path

    import mujoco

else:
    # no_sim lane runs in an env without the mujoco package (isaacsim conda); skip when unavailable.
    mujoco = pytest.importorskip("mujoco")

from holosoma.config_types.scene import ObjectConfig, PhysicsConfig
from holosoma.config_values.simulator import mujoco as mujoco_config
from holosoma.simulator.mujoco.scene_manager import MujocoSceneManager

pytestmark = pytest.mark.no_sim

# A welded cabinet: the jointless frame is welded through the base, and the door is hinged to the frame
# through an unnamed body.
_CABINET = """
<mujoco><worldbody>
  <body name="base"><geom type="box" size="0.2 0.2 0.2"/>
    <body name="frame" pos="0 0 0.3"><geom type="box" size="0.2 0.2 0.05"/>
      <body pos="0.2 0 0"><joint name="door" type="hinge" axis="0 0 1"/><geom type="box" size="0.2 0.02 0.2"/></body>
    </body>
  </body>
</worldbody></mujoco>
"""


def _compile_cabinet(tmp_path: Path, *, fixed: bool) -> mujoco.MjModel:
    asset = tmp_path / "cabinet.xml"
    asset.write_text(_CABINET)
    cfg = ObjectConfig(dof_names=["door"], xml_file=str(asset), fixed=fixed, physics=PhysicsConfig(density=123.0))
    scene_manager = MujocoSceneManager(mujoco_config.config)
    scene_manager.add_object("cab", cfg, ["xml"])
    return scene_manager.compile()


def _excluded_pairs(model: mujoco.MjModel) -> set[frozenset[str]]:
    signature = model.exclude_signature
    return {
        frozenset(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, (int(sig) >> shift) & 0xFFFF) for shift in (16, 0))
        for sig in signature
    }


def test_welded_object_excludes_every_pair_mujoco_does_not_filter(tmp_path: Path) -> None:
    model = _compile_cabinet(tmp_path, fixed=True)
    door = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.jnt_bodyid[0]))
    assert _excluded_pairs(model) == {frozenset({"cab_base", "cab_frame"}), frozenset({"cab_frame", door})}


def test_unnamed_link_takes_the_object_physics(tmp_path: Path) -> None:
    model = _compile_cabinet(tmp_path, fixed=False)
    # The unnamed door body takes the object's density like every other link (box 0.4 x 0.04 x 0.4 m).
    assert model.body_mass[int(model.jnt_bodyid[1])] == pytest.approx(123.0 * 0.4 * 0.04 * 0.4)


def test_free_object_relies_on_mujoco_parent_filter(tmp_path: Path) -> None:
    assert _compile_cabinet(tmp_path, fixed=False).nexclude == 0
