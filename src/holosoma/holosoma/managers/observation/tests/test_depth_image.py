"""Depth image term: preprocessing, sizing, row-subset reads, latency, noise, and the augmentation hook."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, Literal

import numpy as np
import pytest
from pydantic import ConfigDict
from pydantic.dataclasses import dataclass

from holosoma.config_types.depth import DepthImageTermConfig, DepthProcessingConfig
from holosoma.config_types.observation import ObsDelayCfg, ObservationManagerCfg, ObsGroupCfg, ObsTermCfg
from holosoma.managers.observation.manager import ObservationManager
from holosoma.managers.observation.terms.depth import DepthImageObsTerm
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


def _env(seed: int = SEED) -> Any:
    return SimpleNamespace(
        num_envs=NUM_ENVS,
        device="cpu",
        simulator=_Camera(),
        dr_base_seed=seed,
        episode_count=torch.zeros(NUM_ENVS, dtype=torch.long),
    )


def _term(**params: Any) -> tuple[DepthImageObsTerm, Any]:
    env = _env()
    params = {"sensor": "depth", "processing": {"near": 0.0, "far": 2.0}, **params}
    return DepthImageObsTerm(SimpleNamespace(params=params, func="depth"), env), env


def _manager(env: Any, *, enable_noise: bool = True, delay: ObsDelayCfg | None = None, **params: Any) -> Any:
    term = ObsTermCfg(
        func="holosoma.managers.observation.terms.depth:DepthImageObsTerm",
        params={"sensor": "depth", "processing": {"near": 0.0, "far": 2.0}, **params},
        global_clip=False,
        delay=delay,
    )
    group = ObsGroupCfg(terms={"image": term}, concatenate=False, enable_noise=enable_noise)
    return ObservationManager(ObservationManagerCfg(groups={"depth": group}), env, device="cpu")


def _normalized(depth_m: float, near: float = 0.0, far: float = 2.0) -> float:
    return (depth_m - near) / (far - near) - 0.5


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


# ---------------------------------------------------------- reads and latency


@pytest.mark.parametrize("misspelled", [{"augmentatoin": {}}, {"latency_frames": 2}])
def test_unknown_parameters_are_rejected(misspelled: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match=next(iter(misspelled))):
        _term(**misspelled)


def test_a_row_subset_read_returns_those_rows_of_a_full_read() -> None:
    term, env = _term()
    frames = torch.rand(NUM_ENVS, HEIGHT, WIDTH, 1)
    env.simulator.get_camera_data = lambda _name, _type: frames

    torch.testing.assert_close(term.read(env, torch.tensor([1])), term.read(env)[1:])


def test_shape_is_the_processed_frame_shape_and_reads_no_camera() -> None:
    term, env = _term(processing={"near": 0.0, "far": 2.0, "crop_top": 1, "crop_right": 2})
    env.simulator = None  # sizing must not touch the camera
    assert term.shape(env) == (HEIGHT - 1, WIDTH - 2)
    term, env = _term(processing={"near": 0.0, "far": 2.0, "resize": [3, 4]})
    assert term.shape(env) == (3, 4)


def test_a_delayed_camera_is_sized_served_late_and_refilled_through_the_manager() -> None:
    env = _env()
    camera = env.simulator
    manager = _manager(env, delay=ObsDelayCfg(latency_step_range=(2, 2), buffer_len=4))
    assert manager.get_obs_dims()["depth"] == {"image": (HEIGHT, WIDTH)}
    for _ in range(4):
        manager.new_frame()
        manager.step()
        camera.step += 1

    manager.new_frame()
    terminal = manager.step_terminal(torch.tensor([0]))["depth"]["image"]
    manager.on_episode_start(torch.tensor([0]))
    env0, env1 = manager.step()["depth"]["image"][:, 0, 0].tolist()

    assert terminal[0, 0, 0].item() == pytest.approx(_normalized(camera.depth(2)), abs=1e-6)
    assert env0 == pytest.approx(_normalized(camera.depth(4)), abs=1e-6)  # refilled at its new state
    assert env1 == pytest.approx(_normalized(camera.depth(2)), abs=1e-6)  # keeps its delay


# ------------------------------------------------- sensor noise and augmentation


def _observed(
    augmentation: dict[str, Any],
    *,
    enable_noise: bool = True,
    dr_seed: int = SEED,
    terminal: torch.Tensor | None = None,
) -> torch.Tensor:
    """What an observation manager serves for the first frame, or for a terminal read of ``terminal``."""
    manager = _manager(_env(dr_seed), enable_noise=enable_noise, augmentation=augmentation)
    manager.new_frame()
    rng = torch.get_rng_state()
    out = manager.step() if terminal is None else manager.step_terminal(terminal)
    assert torch.equal(torch.get_rng_state(), rng)  # noise never shifts the global RNG
    image = out["depth"]["image"]
    assert isinstance(image, torch.Tensor)
    return image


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


@dataclass(frozen=True, config=ConfigDict(extra="forbid"))
class _ScaledDepthConfig(DepthImageTermConfig):
    factor: float = 0.5


class _ScaledDepthTerm(DepthImageObsTerm):
    """An extension with a parameter of its own that scales the metric frame on full reads only."""

    config_class = _ScaledDepthConfig

    def augment_frame(self, frame: torch.Tensor, env_ids: torch.Tensor | None = None) -> torch.Tensor:
        assert isinstance(self.config, _ScaledDepthConfig)
        return frame * self.config.factor if env_ids is None else frame


def test_a_subclass_augments_the_metric_frame_with_its_own_parameters() -> None:
    env = _env()
    params = {"sensor": "depth", "processing": {"near": 0.0, "far": 2.0}, "factor": 0.25}
    term = _ScaledDepthTerm(SimpleNamespace(params=params, func="depth"), env)

    full, subset = term.read(env), term.read(env, torch.tensor([1]))

    torch.testing.assert_close(full, torch.full_like(full, _normalized(0.5 * 0.25)))
    torch.testing.assert_close(subset, torch.full_like(subset, _normalized(0.5)))
