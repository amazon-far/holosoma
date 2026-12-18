"""Rest writes on the MuJoCo backends."""

from __future__ import annotations

from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest

torch = pytest.importorskip("torch")
mujoco = pytest.importorskip("mujoco")

from holosoma.config_types.full_sim import FullSimConfig  # noqa: E402
from holosoma.config_values.simulator import mujoco as mujoco_config  # noqa: E402
from holosoma.simulator.mujoco.backends.classic_backend import ClassicBackend  # noqa: E402

# A free body carrying a passive hinge, so the rest write must cover joints outside any actuated set.
_XML = """
<mujoco>
  <option timestep=".002"/>
  <worldbody>
    <geom type="plane" size="5 5 .1"/>
    <body pos="0 0 .5">
      <freejoint/>
      <geom type="box" size=".1 .1 .1"/>
      <body pos=".2 0 0">
        <joint name="passive" type="hinge" axis="0 1 0"/>
        <geom type="capsule" size=".02" fromto="0 0 0 .2 0 0"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


def _config(num_envs: int) -> FullSimConfig:
    return cast(
        "FullSimConfig", SimpleNamespace(training=SimpleNamespace(num_envs=num_envs), simulator=mujoco_config.config)
    )


@pytest.mark.mujoco_warp
def test_warp_rests_only_the_given_worlds() -> None:
    pytest.importorskip("mujoco_warp")
    if not torch.cuda.is_available():
        pytest.skip("MJWarp requires CUDA")
    from holosoma.simulator.mujoco.backends.warp_backend import WarpBackend

    model = mujoco.MjModel.from_xml_string(_XML)
    data = mujoco.MjData(model)
    backend = WarpBackend(model, data, _config(4), "cuda:0")
    backend.initialize_state(model, data)
    for _ in range(20):
        backend.step()
    backend.qvel_t[1, -1] = float("nan")
    backend.qvel_t[2, -1] = 500.0
    healthy = (backend.qpos_t[[0, 3]].clone(), backend.qvel_t[[0, 3]].clone())

    backend.rest_worlds(torch.tensor([1, 2], device="cuda:0"))
    backend.forward_kinematics()
    assert torch.equal(backend.qpos_t[[1, 2]].cpu(), torch.as_tensor(model.qpos0).float().expand(2, -1))
    assert not backend.qvel_t[[1, 2]].any()
    assert torch.equal(backend.qpos_t[[0, 3]], healthy[0])
    assert torch.equal(backend.qvel_t[[0, 3]], healthy[1])
    backend.step()
    assert torch.isfinite(backend.qvel_t).all() and backend.qvel_t.abs().max() < 200.0


def test_classic_rest_clears_a_bad_state() -> None:
    model = mujoco.MjModel.from_xml_string(_XML)
    model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_AUTORESET
    data = mujoco.MjData(model)
    backend = ClassicBackend(model, data, _config(1), "cpu")
    for _ in range(10):
        backend.step()
    data.qvel[-1] = np.nan
    backend.step()

    backend.rest_worlds(torch.tensor([0]))
    np.testing.assert_array_equal(data.qpos, model.qpos0)
    backend.step()
    assert np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()
