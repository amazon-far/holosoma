"""MuJoCo native joint drive: torque motors converted to position servos with the drive's gains."""

from __future__ import annotations

import importlib.util
from typing import TYPE_CHECKING

import numpy as np
import pytest

if TYPE_CHECKING:
    import mujoco
else:
    mujoco = pytest.importorskip("mujoco")

from holosoma.config_types.simulator import JointDriveCfg
from holosoma.simulator.mujoco.robot_addressing import (
    build_name_maps,
    convert_dof_motors_to_servos,
    validate_dof_actuators,
)
from holosoma.simulator.mujoco.tests._robot_spec import compile_robot_spec

pytestmark = pytest.mark.no_sim

_KP, _KD, _EFFORT = 40.0, 2.0, 1.0
_DRIVE = JointDriveCfg(stiffness={"j0": _KP}, damping={"j0": _KD})

# A fixed-base pendulum without gravity, so the servo settles exactly at its target. The motor's ranges are
# the effort limit as dof_effort_limits sets it (actuator ctrl/force range and joint actuator force range).
_ROBOT = f"""<mujoco>
  <worldbody><body name="base"><geom size="0.05"/>
    <body name="link0"><joint name="j0" type="hinge" axis="0 1 0" actuatorfrcrange="{-_EFFORT} {_EFFORT}"/>
      <geom type="capsule" fromto="0 0 0 0 0 -0.3" size="0.03" mass="1"/></body>
  </body></worldbody>
  <actuator><motor name="j0" joint="j0" ctrlrange="{-_EFFORT} {_EFFORT}" forcerange="{-_EFFORT} {_EFFORT}"/></actuator>
</mujoco>"""

_WARP = pytest.param(
    "warp",
    marks=[
        pytest.mark.mujoco_warp,
        pytest.mark.skipif(importlib.util.find_spec("mujoco_warp") is None, reason="mujoco_warp is not installed"),
    ],
)


def _servo_model(actuators: str | None = None) -> tuple[mujoco.MjModel, list[int]]:
    xml = _ROBOT if actuators is None else _ROBOT.split("<actuator>")[0] + f"<actuator>{actuators}</actuator></mujoco>"
    model, meta = compile_robot_spec(mujoco.MjSpec.from_string(xml))
    model.opt.gravity[:] = 0.0
    clean_to_prefixed, _ = build_name_maps(meta)
    if actuators is None:
        convert_dof_motors_to_servos(model, meta, ["j0"], clean_to_prefixed, _DRIVE)
    return model, validate_dof_actuators(model, meta, ["j0"], clean_to_prefixed, _DRIVE)


def _simulate(model: mujoco.MjModel, backend: str, target: float, steps: int) -> tuple[float, float, float]:
    """Hold ``target`` for ``steps`` steps; return the first step's force and the final position and force."""
    if backend == "classic":
        data = mujoco.MjData(model)
        data.ctrl[0] = target
        mujoco.mj_step(model, data)
        first = float(data.actuator_force[0])
        for _ in range(steps - 1):
            mujoco.mj_step(model, data)
        return first, float(data.qpos[0]), float(data.actuator_force[0])

    import mujoco_warp as mjw

    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("mujoco_warp needs CUDA")
    warp_model = mjw.put_model(model)
    warp_data = mjw.put_data(model, mujoco.MjData(model), nworld=2)
    warp_data.ctrl.fill_(target)
    mjw.step(warp_model, warp_data)
    first_forces = warp_data.actuator_force.numpy()[:, 0]
    for _ in range(steps - 1):
        mjw.step(warp_model, warp_data)
    positions, forces = warp_data.qpos.numpy()[:, 0], warp_data.actuator_force.numpy()[:, 0]
    assert np.allclose(first_forces, first_forces[0]) and np.allclose(positions, positions[0])
    return float(first_forces[0]), float(positions[0]), float(forces[0])


@pytest.mark.parametrize("backend", ["classic", _WARP])
def test_the_servo_drives_to_a_target_beyond_the_effort_limit_at_the_limit_force(backend: str) -> None:
    model, _ = _servo_model()

    first_force, position, final_force = _simulate(model, backend, target=2.0, steps=5000)

    # A target of 2 rad exceeds the 1 N m effort limit: the force saturates, but the target is not clamped.
    assert first_force == pytest.approx(_EFFORT)
    assert position == pytest.approx(2.0, abs=1e-3)
    assert final_force == pytest.approx(0.0, abs=1e-2)


def test_the_reported_force_is_the_servo_pd_force() -> None:
    model, _ = _servo_model()
    data = mujoco.MjData(model)
    data.ctrl[0], data.qpos[0], data.qvel[0] = 0.5, 0.49, 0.1

    mujoco.mj_forward(model, data)

    assert data.actuator_force[0] == pytest.approx(_KP * (0.5 - 0.49) - _KD * 0.1)


def test_a_joint_drive_accepts_only_the_servo_with_its_gains() -> None:
    _, actuator_ids = _servo_model()
    assert actuator_ids == [0]

    with pytest.raises(ValueError, match="joint drive's position servo"):
        _servo_model('<position name="j0" joint="j0" kp="10" kv="1"/>')
    with pytest.raises(ValueError, match="joint drive's position servo"):
        _servo_model('<motor name="j0" joint="j0"/>')
