"""Delayed depth term: preprocessing, latency history, refills, row-subset reads, noise, and the augmentation hook."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, Literal

import numpy as np
import pytest

from holosoma.config_types.depth import DepthProcessingConfig
from holosoma.config_types.observation import ObservationManagerCfg, ObsGroupCfg, ObsTermCfg
from holosoma.managers.observation.manager import ObservationManager
from holosoma.managers.observation.terms.depth import DelayedDepthImageObsTerm
from holosoma.utils.depth_processing import preprocess_depth, resize_depth
from holosoma.utils.safe_torch_import import torch

pytestmark = pytest.mark.no_sim

NUM_ENVS = 2
HEIGHT, WIDTH = 6, 8
SEED = 1234
Fill = Literal["far", "near"]


class _Camera:
    """Serves a constant depth frame per step: frame k is filled with 0.5 + 0.1 * k meters."""

    def __init__(self) -> None:
        self.step = 0
        self.sensor_config = {"depth": SimpleNamespace(height=HEIGHT, width=WIDTH)}

    def depth(self, step: int) -> float:
        return 0.5 + 0.1 * step

    def get_camera_data(self, name: str, data_type: str) -> torch.Tensor:
        assert (name, data_type) == ("depth", "depth")
        return torch.full((NUM_ENVS, HEIGHT, WIDTH, 1), self.depth(self.step))

    def rerender_sensors(self, env_ids: torch.Tensor) -> None:
        pass


def _term(**params: Any) -> tuple[DelayedDepthImageObsTerm, Any]:
    camera = _Camera()
    env = SimpleNamespace(num_envs=NUM_ENVS, device="cpu", simulator=camera, dr_base_seed=SEED)
    params = {
        "sensor": "depth",
        "latency_frames": 2,
        "buffer_len": 4,
        "processing": {"near": 0.0, "far": 2.0},
        **params,
    }
    return DelayedDepthImageObsTerm(SimpleNamespace(params=params, func="depth"), env), env


def _normalized(depth_m: float, near: float = 0.0, far: float = 2.0) -> float:
    return (depth_m - near) / (far - near) - 0.5


def _served(term: DelayedDepthImageObsTerm, env: Any) -> list[float]:
    out = term.read(env)
    env.simulator.step += 1
    return [round(v, 6) for v in out[:, 0, 0].tolist()]


# --------------------------------------------------------------- preprocessing


def test_preprocessing_clamps_crops_resizes_and_normalizes() -> None:
    cfg = DepthProcessingConfig(near=0.3, far=3.0, crop_top=1, crop_left=2, resize=[4, 5])
    depth = torch.full((1, HEIGHT, WIDTH), 1.5)
    depth[0, 0, 0] = float("inf")  # cropped away
    depth[0, -1, -1] = float("nan")  # no reading -> far
    depth[0, 2, 3] = 0.1  # closer than near -> near
    depth[0, 3, 4] = 2.95  # a sharp edge, so bicubic over- and undershoots before the final clamp

    out = preprocess_depth(depth, cfg)

    assert out.shape == (1, 4, 5)
    metric = resize_depth(depth, cfg)
    assert torch.all(metric >= cfg.near) and torch.all(metric <= cfg.far)
    assert torch.all(out >= -0.5) and torch.all(out <= 0.5)


@pytest.mark.parametrize(("fill", "plane"), [("far", 3.0), ("near", 0.3)])
def test_pixels_with_no_reading_take_the_invalid_fill(fill: Fill, plane: float) -> None:
    cfg = DepthProcessingConfig(near=0.3, far=3.0, invalid_fill=fill)
    depth = torch.tensor([[[float("nan"), 0.0, -1.0, float("-inf"), float("inf"), 0.1, 1.0]]])

    expected = torch.tensor([[[plane, plane, plane, 0.3, 3.0, 0.3, 1.0]]])
    torch.testing.assert_close(resize_depth(depth, cfg), expected)


def _deployment_depth() -> ModuleType:
    """``holosoma_inference.depth``, loaded from this checkout without its package's dependencies."""
    path = Path(__file__).parents[5] / "holosoma_inference" / "holosoma_inference" / "depth.py"
    if not path.exists():
        pytest.skip("holosoma_inference is not in this checkout")
    for dependency in ("loguru", "scipy"):
        pytest.importorskip(dependency)
    spec = importlib.util.spec_from_file_location("_deployment_depth", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # its dataclasses look their module up while being defined
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("fill", ["far", "near"])
def test_preprocessing_matches_the_deployment_preprocessor(fill: Fill) -> None:
    # Training and deployment must feed the policy the same frame: a G1 D435i frame with every
    # kind of invalid pixel and sharp depth edges, through both pipelines.
    deploy = _deployment_depth()
    rng = np.random.default_rng(0)
    frame = rng.uniform(0.0, 4.0, (60, 106)).astype(np.float32)
    frame[10:30, 20:50] = 0.4  # a near box with sharp edges against the far background
    for value in (np.nan, 0.0, -0.5, np.inf, -np.inf):
        rows, cols = rng.integers(0, 60, 40), rng.integers(0, 106, 40)
        frame[rows, cols] = value
    cfg = DepthProcessingConfig(near=0.3, far=3.0, invalid_fill=fill, resize=[deploy.HEIGHT, deploy.WIDTH])

    expected = deploy.preprocess(frame, cfg.near, cfg.far, fill, resize=deploy.BICUBIC_ANTIALIAS)
    actual = preprocess_depth(torch.from_numpy(frame).unsqueeze(0), cfg)[0].numpy()

    np.testing.assert_allclose(actual, expected, atol=1e-5)


# ------------------------------------------------------------------- history


def test_fixed_latency_serves_the_frame_from_n_steps_ago_after_an_initial_refill() -> None:
    term, env = _term()

    served = [_served(term, env)[0] for _ in range(5)]

    # The first read refills the whole history with frame 0, so the delay ramps in from it.
    expected = [_normalized(env.simulator.depth(max(0, k - 2))) for k in range(5)]
    assert served == pytest.approx(expected, abs=1e-6)


def test_reset_envs_are_refilled_with_the_current_frame_and_others_keep_their_delay() -> None:
    term, env = _term()
    for _ in range(4):
        _served(term, env)

    term.on_episode_start(torch.tensor([0]))
    env0, env1 = _served(term, env)

    assert env0 == pytest.approx(_normalized(env.simulator.depth(4)), abs=1e-6)
    assert env1 == pytest.approx(_normalized(env.simulator.depth(2)), abs=1e-6)


def test_an_empty_reset_after_reset_all_keeps_the_pending_refill() -> None:
    # reset_all resets every env and then steps once, which resets an empty set of envs: the
    # refill requested by the first must survive the second.
    term, env = _term()
    for _ in range(4):
        _served(term, env)

    term.on_episode_start(None)
    term.on_episode_start(torch.tensor([], dtype=torch.long))

    assert _served(term, env) == pytest.approx([_normalized(env.simulator.depth(4))] * 2, abs=1e-6)


def _served_delays(term: DelayedDepthImageObsTerm, env: Any) -> list[int]:
    """How many steps old the frame served to each env is, recovered from its depth."""
    step = env.simulator.step
    near, far = term.processing.near, term.processing.far
    ages = {round(_normalized(env.simulator.depth(k), near, far), 4): step - k for k in range(step + 1)}
    return [ages[round(value, 4)] for value in _served(term, env)]


def test_a_ranged_latency_is_redrawn_every_step_within_bounds() -> None:
    torch.manual_seed(0)
    term, env = _term(latency_frames=[1, 3], buffer_len=4)
    for _ in range(4):
        _served(term, env)

    delays = [_served_delays(term, env) for _ in range(10)]

    assert {delay for step in delays for delay in step} == {1, 2, 3}
    assert any(a != b for a, b in delays)  # drawn per env
    assert len({step[0] for step in delays}) > 1  # and varying from step to step


def test_an_episode_latency_is_fixed_until_that_env_restarts() -> None:
    torch.manual_seed(0)
    # A range that the camera, 0.1 m farther every step, stays inside for the whole test.
    processing = {"near": 0.0, "far": 10.0}
    term, env = _term(latency_frames=[1, 3], buffer_len=4, latency_resample="episode", processing=processing)
    episodes: list[int] = []
    for _ in range(4):
        _served(term, env)
    other = _served_delays(term, env)[1]
    for _ in range(10):
        term.on_episode_start(torch.tensor([0]))
        for _ in range(4):
            _served(term, env)
        delays = [_served_delays(term, env) for _ in range(3)]
        assert len({step[0] for step in delays}) == 1
        assert {step[1] for step in delays} == {other}
        episodes.append(delays[0][0])

    assert set(episodes) == {1, 2, 3}


def test_an_unknown_latency_resample_is_rejected() -> None:
    with pytest.raises(ValueError, match="latency_resample"):
        _term(latency_frames=[1, 3], latency_resample="reset")


def test_a_row_subset_read_matches_a_full_read_and_advances_only_those_rows() -> None:
    def warmed_up() -> tuple[DelayedDepthImageObsTerm, Any]:
        term, env = _term()
        for _ in range(3):
            _served(term, env)
        return term, env

    term, env = warmed_up()
    twin, twin_env = warmed_up()
    rng = torch.get_rng_state()

    subset = term.read(env, torch.tensor([0]))

    assert torch.equal(torch.get_rng_state(), rng)
    torch.testing.assert_close(subset, twin.read(twin_env)[:1])
    # Env 1 was not advanced: its next full read is what it would have been without the subset read.
    fresh, fresh_env = warmed_up()
    torch.testing.assert_close(term.read(env)[1], fresh.read(fresh_env)[1])


def test_shape_is_the_processed_frame_shape_and_reads_no_camera() -> None:
    term, env = _term(processing={"near": 0.0, "far": 2.0, "crop_top": 1, "crop_right": 2})
    env.simulator = None  # sizing must not touch the camera
    assert term.shape(env) == (HEIGHT - 1, WIDTH - 2)
    term, env = _term(processing={"near": 0.0, "far": 2.0, "resize": [3, 4]})
    assert term.shape(env) == (3, 4)


def test_the_observation_manager_sizes_steps_and_refills_the_term() -> None:
    camera = _Camera()
    env = SimpleNamespace(num_envs=NUM_ENVS, device="cpu", simulator=camera, dr_base_seed=SEED)
    term = ObsTermCfg(
        func="holosoma.managers.observation.terms.depth:DelayedDepthImageObsTerm",
        params={"sensor": "depth", "latency_frames": 2, "buffer_len": 4, "processing": {"near": 0.0, "far": 2.0}},
        global_clip=False,
    )
    cfg = ObservationManagerCfg(groups={"depth": ObsGroupCfg(terms={"image": term}, concatenate=False)})
    manager = ObservationManager(cfg, env, device="cpu")
    assert manager.get_obs_dims()["depth"] == {"image": (HEIGHT, WIDTH)}

    def step() -> list[float]:
        manager.new_frame()
        out = manager.step()["depth"]["image"]
        camera.step += 1
        return [round(v, 6) for v in out[:, 0, 0].tolist()]

    for _ in range(4):
        step()
    manager.new_frame()
    terminal = manager.step_terminal(torch.tensor([0]))["depth"]["image"]
    manager.on_episode_start(torch.tensor([0]))
    env0, env1 = [round(v, 6) for v in manager.step()["depth"]["image"][:, 0, 0].tolist()]

    assert terminal[0, 0, 0].item() == pytest.approx(_normalized(camera.depth(2)), abs=1e-6)
    assert env0 == pytest.approx(_normalized(camera.depth(4)), abs=1e-6)  # refilled at its new state
    assert env1 == pytest.approx(_normalized(camera.depth(2)), abs=1e-6)  # keeps its delay


def test_latency_must_fit_in_the_buffer() -> None:
    with pytest.raises(ValueError, match="buffer_len"):
        _term(latency_frames=4, buffer_len=4)


# ------------------------------------------------- sensor noise and augmentation


def _observed(
    augmentation: dict[str, Any],
    *,
    enable_noise: bool = True,
    dr_seed: int = SEED,
    terminal: torch.Tensor | None = None,
) -> torch.Tensor:
    """What an observation manager serves for the first frame, or for a terminal read of ``terminal``."""
    env = SimpleNamespace(num_envs=NUM_ENVS, device="cpu", simulator=_Camera(), dr_base_seed=dr_seed)
    term = ObsTermCfg(
        func="holosoma.managers.observation.terms.depth:DelayedDepthImageObsTerm",
        params={
            "sensor": "depth",
            "latency_frames": 0,
            "buffer_len": 2,
            "processing": {"near": 0.0, "far": 2.0},
            "augmentation": augmentation,
        },
        global_clip=False,
    )
    group = ObsGroupCfg(terms={"image": term}, concatenate=False, enable_noise=enable_noise)
    manager = ObservationManager(ObservationManagerCfg(groups={"depth": group}), env, device="cpu")
    manager.new_frame()
    rng = torch.get_rng_state()
    out = manager.step() if terminal is None else manager.step_terminal(terminal)
    assert torch.equal(torch.get_rng_state(), rng)  # noise never shifts the global RNG
    return out["depth"]["image"]


def test_gaussian_noise_is_gated_by_enable_noise() -> None:
    augmentation = {"gaussian_noise": {"enabled": True, "std": 0.2}}
    clean, noisy = _observed(augmentation, enable_noise=False), _observed(augmentation)

    assert torch.allclose(clean, torch.full_like(clean, _normalized(0.5)))
    # 0.2 m on a 2 m range is a std of 0.1 in normalized units.
    assert 0.07 < (noisy - clean).std().item() < 0.13


OFFSET = {"per_env_offset": {"enabled": True, "distribution": [-0.05, 0.05]}}


def test_the_per_env_offset_shifts_each_env_by_a_constant_and_is_gated_by_enable_noise() -> None:
    clean, served = _observed(OFFSET, enable_noise=False), _observed(OFFSET)

    assert torch.allclose(clean, torch.full_like(clean, _normalized(0.5)))
    shift = (served - clean) * 2.0  # back to meters on the 2 m range
    assert torch.allclose(shift, shift[:, :1, :1].expand_as(shift))
    assert shift[0, 0, 0] != shift[1, 0, 0]
    assert 0.0 < shift.abs().max().item() <= 0.05 + 1e-6


def test_the_per_env_offset_follows_the_randomization_seed_and_not_the_global_one() -> None:
    torch.manual_seed(0)
    first = _observed(OFFSET)
    torch.manual_seed(1)

    torch.testing.assert_close(_observed(OFFSET), first)
    assert not torch.allclose(_observed(OFFSET, dr_seed=SEED + 1), first)


def test_a_terminal_read_gives_each_row_its_own_offset() -> None:
    torch.testing.assert_close(_observed(OFFSET, terminal=torch.tensor([1])), _observed(OFFSET)[1:])


class _HalvedDepthTerm(DelayedDepthImageObsTerm):
    """An extension that halves the metric frame on full reads and records the rows it was given."""

    def __init__(self, cfg: Any, env: Any) -> None:
        super().__init__(cfg, env)
        self.seen: list[list[int] | None] = []

    def augment_frame(self, frame: torch.Tensor, env_ids: torch.Tensor | None = None) -> torch.Tensor:
        self.seen.append(None if env_ids is None else env_ids.tolist())
        return frame / 2 if env_ids is None else frame


def test_a_subclass_augments_the_metric_frame_before_it_enters_the_history() -> None:
    env = SimpleNamespace(num_envs=NUM_ENVS, device="cpu", simulator=_Camera(), dr_base_seed=SEED)
    params = {"sensor": "depth", "latency_frames": 1, "buffer_len": 3, "processing": {"near": 0.0, "far": 2.0}}
    term = _HalvedDepthTerm(SimpleNamespace(params=params, func="depth"), env)

    served = [_served(term, env)[0] for _ in range(3)]

    halved = [_normalized(env.simulator.depth(k) / 2) for k in (0, 0, 1)]
    assert served == pytest.approx(halved, abs=1e-6)
    term.read(env, torch.tensor([1]))
    assert term.seen == [None, None, None, [1]]
