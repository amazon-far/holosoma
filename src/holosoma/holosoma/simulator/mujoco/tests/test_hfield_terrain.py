"""Heightfield terrain: solid base, and MJWarp contacts that match MuJoCo C far from the field centre."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import numpy as np
import numpy.typing as npt
import pytest

if TYPE_CHECKING:
    import mujoco

else:
    # no_sim lane runs in an env without the mujoco package (isaacsim conda); skip when unavailable.
    mujoco = pytest.importorskip("mujoco")

from holosoma.managers.terrain.base import TerrainTermBase
from holosoma.simulator.mujoco.scene_manager import HFIELD_BASE_DEPTH, MujocoSceneManager

CELL = 0.1  # m, holosoma's horizontal_scale for rough terrain
VERTICAL_SCALE = 0.005
SAMPLES = 1201  # 120 m field: tile (0, 0) of holosoma's 160 x 240 m default sits ~80 m from its centre
PERIOD = 20  # cells; the surface repeats every 2 m, so every probe patch sees the same ground


def _rough_raw(samples: int, seed: int = 0) -> npt.NDArray[np.int16]:
    """int16 heights in vertical_scale units: 5 mm steps on a 0.2 m grid, bilinear to 0.1 m, periodic."""
    coarse = np.random.default_rng(seed).integers(-6, 7, (PERIOD // 2, PERIOD // 2))
    idx = np.arange(PERIOD) / 2
    i0 = np.floor(idx).astype(int)
    f = idx - i0
    i1 = (i0 + 1) % (PERIOD // 2)
    rows = coarse[i0] * (1 - f)[:, None] + coarse[i1] * f[:, None]
    tile = rows[:, i0] * (1 - f)[None] + rows[:, i1] * f[None]
    reps = -(-samples // PERIOD)
    return np.tile(np.round(tile), (reps, reps))[:samples, :samples].astype(np.int16)


def _terrain_state(raw: npt.NDArray[np.int16], border: float = 0.0) -> SimpleNamespace:
    length = (raw.shape[0] - 1) * CELL
    width = (raw.shape[1] - 1) * CELL
    terrain = SimpleNamespace(
        _height_field_raw=raw,
        _vertical_scale=VERTICAL_SCALE,
        _border_size=border,
        _total_length=length,
        _total_width=width,
    )
    return SimpleNamespace(terrain=terrain, name="floor")


def _hfield_spec(raw: npt.NDArray[np.int16]) -> mujoco.MjSpec:
    scene = SimpleNamespace(world_spec=mujoco.MjSpec())
    MujocoSceneManager._create_hfield(cast("MujocoSceneManager", scene), cast("TerrainTermBase", _terrain_state(raw)))
    return scene.world_spec


@pytest.mark.mujoco_classic
def test_hfield_has_a_solid_base_and_an_unchanged_surface() -> None:
    raw = _rough_raw(41)
    model = _hfield_spec(raw).compile()

    assert model.hfield_size[0, 3] == pytest.approx(HFIELD_BASE_DEPTH)
    # Walking surface in the geom frame: geom z plus the normalized samples scaled by the height range.
    nrow, ncol = model.hfield_nrow[0], model.hfield_ncol[0]
    surface = model.geom_pos[0, 2] + model.hfield_data.reshape(nrow, ncol) * model.hfield_size[0, 2]
    expected = (raw * VERTICAL_SCALE).T  # nrow/ncol are swapped against the terrain's (x, y) layout
    np.testing.assert_allclose(surface, expected, atol=1e-6)


def _probe_model(raw: npt.NDArray[np.int16], geom: str) -> mujoco.MjModel:
    spec = _hfield_spec(raw)
    body = spec.worldbody.add_body(name="probe")
    body.add_freejoint()
    if geom == "capsule":  # G1 foot collision capsules are r = 1 cm
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[0.01, 0.09, 0], mass=1.0)
    else:  # a foot pad
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.10, 0.04, 0.01], mass=1.0)
    return spec.compile()


def _cpu_deepest(model: mujoco.MjModel, data: mujoco.MjData, qpos: npt.NDArray[np.float64]) -> float:
    data.qpos[:] = qpos
    mujoco.mj_kinematics(model, data)
    mujoco.mj_collision(model, data)
    return float(data.contact.dist[: data.ncon].min()) if data.ncon else np.inf


def _resting_poses(
    model: mujoco.MjModel, anchor_xy: npt.NDArray[np.float64], n: int, seed: int
) -> npt.NDArray[np.float64]:
    """Probe poses 5-20 mm into the ground at random xy, yaw and up to 10 degrees of tilt."""
    rng = np.random.default_rng(seed)
    data = mujoco.MjData(model)
    qpos = np.zeros((n, 7))
    for k in range(n):
        tilt_axis = rng.uniform(-np.pi, np.pi)
        tilt = np.deg2rad(rng.uniform(0, 10))
        yaw = rng.uniform(-np.pi, np.pi)
        q_tilt = np.array(
            [np.cos(tilt / 2), np.cos(tilt_axis) * np.sin(tilt / 2), np.sin(tilt_axis) * np.sin(tilt / 2), 0]
        )
        q_yaw = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
        mujoco.mju_mulQuat(qpos[k, 3:], q_tilt, q_yaw)
        qpos[k, :2] = anchor_xy + rng.uniform(0, PERIOD * CELL, 2)
        lo, hi = -0.3, 0.3  # bisect for the highest z that still touches
        for _ in range(28):
            qpos[k, 2] = 0.5 * (lo + hi)
            lo, hi = (qpos[k, 2], hi) if _cpu_deepest(model, data, qpos[k]) < np.inf else (lo, qpos[k, 2])
        qpos[k, 2] = lo - rng.uniform(0.005, 0.020)
    return qpos.astype(np.float32).astype(np.float64)


@pytest.mark.mujoco_warp
@pytest.mark.parametrize("geom", ["capsule", "box"])
@pytest.mark.parametrize("from_centre", ["centre", "far"])
def test_warp_hfield_contacts_match_mujoco_c(geom: str, from_centre: str) -> None:
    torch = pytest.importorskip("torch")
    wp = pytest.importorskip("warp")
    mjw = pytest.importorskip("mujoco_warp")
    if not torch.cuda.is_available():
        pytest.skip("WarpBackend requires CUDA")
    from holosoma.config_types.full_sim import FullSimConfig
    from holosoma.config_values.simulator import mujoco as mujoco_config
    from holosoma.simulator.mujoco.backends.warp_backend import WarpBackend

    raw = _rough_raw(SAMPLES)
    model = _probe_model(raw, geom)
    centre = model.geom_pos[0, :2]
    # PERIOD-aligned patches: at the field centre, or ~79 m from it (holosoma's tile (0, 0) is 84 m out).
    anchor = centre if from_centre == "centre" else np.full(2, 4.0)
    n = 64
    qpos = _resting_poses(model, anchor, n, seed=1)
    data = mujoco.MjData(model)
    cpu = np.array([_cpu_deepest(model, data, q) for q in qpos])

    config = cast(
        "FullSimConfig", SimpleNamespace(training=SimpleNamespace(num_envs=n), simulator=mujoco_config.config)
    )
    backend = WarpBackend(model, data, config, "cuda:0")
    with wp.ScopedDevice(backend.mjw_device):
        backend.mjw_data.qpos.assign(qpos.astype(np.float32))
        mjw.kinematics(backend.mjw_model, backend.mjw_data)
        mjw.collision(backend.mjw_model, backend.mjw_data)
        ncon = int(backend.mjw_data.nacon.numpy()[0])
        world = backend.mjw_data.contact.worldid.numpy()[:ncon]
        dist = backend.mjw_data.contact.dist.numpy()[:ncon]
    warp = np.full(n, np.inf)
    np.minimum.at(warp, world, dist)

    assert np.isfinite(cpu).all(), "every probe pose must penetrate the ground in MuJoCo C"
    # Before the fix: metre-deep phantom contacts far out, centimetre ones even at the centre, and missed
    # contacts (inf), which assert_allclose reports as mismatches.
    tolerance = 5e-4 if geom == "capsule" else 2.5e-2
    np.testing.assert_allclose(warp, cpu, atol=tolerance)


@pytest.mark.mujoco_classic
def test_hfield_fix_rejects_an_unchecked_mujoco_warp() -> None:
    pytest.importorskip("mujoco_warp")
    from holosoma.simulator.mujoco.backends import mjwarp_hfield_fix

    with pytest.raises(RuntimeError, match="mujoco_warp#2120"):
        mjwarp_hfield_fix.install(version="99.0.0")


@pytest.mark.mujoco_warp
def test_warp_backend_installs_the_hfield_fix(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("mujoco_warp")
    if not torch.cuda.is_available():
        pytest.skip("WarpBackend requires CUDA")
    from mujoco_warp._src import collision_gjk

    from holosoma.config_types.full_sim import FullSimConfig
    from holosoma.config_values.simulator import mujoco as mujoco_config
    from holosoma.simulator.mujoco.backends import mjwarp_hfield_fix
    from holosoma.simulator.mujoco.backends.warp_backend import WarpBackend

    # Start from stock functions even if an earlier test installed the fix; monkeypatch restores it after.
    monkeypatch.setattr(collision_gjk, "_inflate", mjwarp_hfield_fix._inflate)
    monkeypatch.setattr(collision_gjk, "_epa_witness", mjwarp_hfield_fix._epa_witness)
    assert not mjwarp_hfield_fix.installed()
    model = mujoco.MjModel.from_xml_string(
        "<mujoco><worldbody><body><freejoint/><geom size='.1'/></body></worldbody></mujoco>"
    )
    config = cast(
        "FullSimConfig", SimpleNamespace(training=SimpleNamespace(num_envs=1), simulator=mujoco_config.config)
    )
    WarpBackend(model, mujoco.MjData(model), config, "cuda:0")
    assert mjwarp_hfield_fix.installed()
