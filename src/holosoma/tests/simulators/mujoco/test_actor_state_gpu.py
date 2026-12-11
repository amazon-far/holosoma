"""GPU (WarpBackend, multi-env) actor-state tests.

Guards per-env static-body collision: a static body must block dynamics in every
environment, not only env 0. Skipped when no CUDA device or the MuJoCo-Warp stack is
available.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("mujoco")

# MuJoCo WarpBackend (CUDA) only.
pytestmark = pytest.mark.mujoco_warp

if not torch.cuda.is_available():
    pytest.skip("WarpBackend multi-env tests require a CUDA device", allow_module_level=True)


from holosoma.config_types.scene import RigidObjectConfig, SceneConfig  # noqa: E402
from tests.simulators.mujoco._build import build_warp_sim  # noqa: E402

SMALL_BOX = "holosoma/data/scene_objects/boxes/small_box.urdf"
NUM_ENVS = 4


def _z_all(s, name):
    """z of ``name`` in every env, shape [NUM_ENVS]."""
    return s.get_actor_states([name], torch.arange(NUM_ENVS, device=s.sim_device))[:, 2]


def test_static_body_collides_per_env():
    """A static (fixed=True) body must block dynamics in every env, not just env 0.

    mujoco_warp skips recomputing a world-static geom's collision pose each step, so the
    per-env geom_xpos/geom_xquat must be synced; a free box dropped on a static pillar must
    rest on the pillar in all envs.
    """
    box_half, pillar_z = 0.05, 0.30
    rest_z = pillar_z + 2 * box_half  # box center resting on the pillar top
    scene = SceneConfig(
        rigid_objects={
            "freebox": RigidObjectConfig(urdf_file=SMALL_BOX, position=[0.6, 0.0, rest_z + 0.05]),
            "pillar": RigidObjectConfig(urdf_file=SMALL_BOX, position=[0.6, 0.0, pillar_z], fixed=True),
        }
    )
    # Spread envs so the per-env static-geom sync is actually exercised (env 0 would pass even
    # with the bug; envs 1..N are where a world-frozen geom shows up).
    origins = torch.zeros(NUM_ENVS, 3, device="cuda:0")
    origins[:, 0] = torch.arange(NUM_ENVS, device="cuda:0", dtype=torch.float32) * 8.0
    s = build_warp_sim(scene, env_origins=origins, seed=42)

    for _ in range(200):
        s.backend.step()
    z = _z_all(s, "freebox")
    assert torch.allclose(z, torch.full((NUM_ENVS,), rest_z, device=s.sim_device), atol=3e-2), (
        f"box did not rest on the static pillar in every env (z={z.tolist()}, expected ~{rest_z}); "
        f"a per-env value near {box_half} means the box fell through the pillar (collision frozen "
        f"at env 0)."
    )
