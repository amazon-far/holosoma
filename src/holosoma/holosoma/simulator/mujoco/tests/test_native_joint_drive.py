"""MuJoCo native joint drive: torque motors converted to position servos with the drive's gains."""

from __future__ import annotations

import importlib.util
from collections.abc import Mapping
from typing import TYPE_CHECKING

import numpy as np
import pytest

if TYPE_CHECKING:
    import mujoco

    from holosoma.simulator.mujoco.scene_manager import ActorSpecMeta
else:
    mujoco = pytest.importorskip("mujoco")

from holosoma.config_types.simulator import JointDriveCfg
from holosoma.simulator.mujoco.robot_addressing import (
    build_name_maps,
    convert_dof_motors_to_servos,
    validate_dof_actuators,
)
from holosoma.simulator.mujoco.tests._robot_spec import compile_robot_spec

_KP, _KD, _EFFORT = 40.0, 2.0, 1.0
_DRIVE = JointDriveCfg(stiffness={"j0": _KP}, damping={"j0": _KD})
_RANGE = f'"{-_EFFORT} {_EFFORT}"'


def _robot(joint_ranges: str = f"actuatorfrcrange={_RANGE}", motor_ranges: str | None = None) -> str:
    """A fixed-base pendulum; by default its ranges are the effort limit as ``dof_effort_limits`` sets them."""
    if motor_ranges is None:
        motor_ranges = f"ctrlrange={_RANGE} forcerange={_RANGE}"
    return f"""<mujoco>
  <worldbody><body name="base"><geom size="0.05"/>
    <body name="link0"><joint name="j0" type="hinge" axis="0 1 0" {joint_ranges}/>
      <geom type="capsule" fromto="0 0 0 0 0 -0.3" size="0.03" mass="1"/></body>
  </body></worldbody>
  <actuator><motor name="j0" joint="j0" {motor_ranges}/></actuator>
</mujoco>"""


_CLASSIC = pytest.param("classic", marks=pytest.mark.mujoco_classic)
_WARP = pytest.param(
    "warp",
    marks=[
        pytest.mark.mujoco_warp,
        pytest.mark.skipif(importlib.util.find_spec("mujoco_warp") is None, reason="mujoco_warp is not installed"),
    ],
)


def _compile(xml: str) -> tuple[mujoco.MjModel, ActorSpecMeta, Mapping[str, str]]:
    """Compile ``xml`` without gravity, so the servo settles exactly at its target."""
    model, meta = compile_robot_spec(mujoco.MjSpec.from_string(xml))
    model.opt.gravity[:] = 0.0
    clean_to_prefixed, _ = build_name_maps(meta)
    return model, meta, clean_to_prefixed


def _servo_model(xml: str | None = None) -> mujoco.MjModel:
    model, meta, clean_to_prefixed = _compile(_robot() if xml is None else xml)
    convert_dof_motors_to_servos(model, meta, ["j0"], clean_to_prefixed, _DRIVE)
    validate_dof_actuators(model, meta, ["j0"], clean_to_prefixed, _DRIVE)
    return model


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


@pytest.mark.parametrize("backend", [_CLASSIC, _WARP])
def test_the_servo_drives_to_a_target_beyond_the_effort_limit_at_the_limit_force(backend: str) -> None:
    model = _servo_model()

    first_force, position, final_force = _simulate(model, backend, target=2.0, steps=5000)

    # A target of 2 rad exceeds the 1 N m effort limit: the force saturates, but the target is not clamped.
    assert first_force == pytest.approx(_EFFORT)
    assert position == pytest.approx(2.0, abs=1e-3)
    assert final_force == pytest.approx(0.0, abs=1e-2)


@pytest.mark.mujoco_classic
def test_the_reported_force_is_the_servo_pd_force() -> None:
    model = _servo_model()
    data = mujoco.MjData(model)
    data.ctrl[0], data.qpos[0], data.qvel[0] = 0.5, 0.49, 0.1

    mujoco.mj_forward(model, data)

    assert data.actuator_force[0] == pytest.approx(_KP * (0.5 - 0.49) - _KD * 0.1)


@pytest.mark.mujoco_classic
@pytest.mark.parametrize(
    ("joint_ranges", "motor_ranges"),
    [("", f"ctrlrange={_RANGE}"), (f"actuatorfrcrange={_RANGE}", "")],
    ids=["motor-ctrlrange", "joint-actuatorfrcrange"],
)
def test_an_asset_effort_limit_bounds_the_servo_and_its_reported_force(joint_ranges: str, motor_ranges: str) -> None:
    model = _servo_model(_robot(joint_ranges, motor_ranges))
    data = mujoco.MjData(model)
    data.ctrl[0] = 2.0

    mujoco.mj_forward(model, data)

    # Unclamped, the servo would apply kp * 2 = 80 N m.
    assert data.actuator_force[0] == pytest.approx(_EFFORT)
    assert data.qfrc_actuator[model.jnt_dofadr[0]] == pytest.approx(_EFFORT)


@pytest.mark.mujoco_classic
def test_a_joint_drive_accepts_only_the_servo_with_its_gains_and_no_ctrl_range() -> None:
    _servo_model()

    for actuator in ('<position name="j0" joint="j0" kp="10" kv="1"/>', '<motor name="j0" joint="j0"/>'):
        model, meta, clean_to_prefixed = _compile(
            _robot().split("<actuator>")[0] + f"<actuator>{actuator}</actuator></mujoco>"
        )
        with pytest.raises(ValueError, match="joint drive's position servo"):
            validate_dof_actuators(model, meta, ["j0"], clean_to_prefixed, _DRIVE)

    model, meta, clean_to_prefixed = _compile(_robot())
    convert_dof_motors_to_servos(model, meta, ["j0"], clean_to_prefixed, _DRIVE)
    model.actuator_ctrllimited[0] = 1
    with pytest.raises(ValueError, match="no ctrl range"):
        validate_dof_actuators(model, meta, ["j0"], clean_to_prefixed, _DRIVE)
