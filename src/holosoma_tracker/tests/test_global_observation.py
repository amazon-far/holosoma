"""The Holosoma-Global observation terms match the reference values.

``fixtures/global/observation_reference.npz`` holds a two-clip motion set, six environments at
various frames (including clip ends, where future frames are clamped), a robot state, and the
observations computed from them by the code that trained the released Holosoma-Global checkpoint.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from holosoma.config_types.observation import ObsTermCfg
from holosoma.managers.command.terms.wbt import MotionCommand
from holosoma.managers.observation.base import FunctionTerm, ObservationTermBase
from holosoma.managers.utils import resolve_callable
from holosoma_tracker.config_values.recipe import TRACKED_BODIES
from holosoma_tracker.terms import global_odometry
from holosoma_tracker.terms.global_observation import (
    DEFAULT_TRACKING_MODES,
    SparseKeypointTargets,
    future_joint_targets,
    future_root_orientation,
    future_root_position_delta,
    sparse_keypoint_masks,
    tracking_mode_select,
)
from holosoma_tracker.terms.odometry import OdometryBias, OdometryCorruption, OdometryErrorProcess, PoseDropoutWindows
from holosoma_tracker.terms.odometry_config import OdometryCrossfade, OdometryErrorModel, PoseDropoutModel

REFERENCE = Path(__file__).resolve().parent / "fixtures" / "global" / "observation_reference.npz"


class _StateMotionCommand(MotionCommand):
    """A ``MotionCommand`` over a fixed motion set and robot state."""

    def __init__(self, state: dict[str, torch.Tensor]) -> None:
        self._state = state
        self.motion = SimpleNamespace(  # type: ignore[assignment]
            _body_pos_w=state["body_pos"],
            _body_quat_w=state["body_quat"],
            _body_indexes=state["body_indexes"],
            _joint_indexes=state["joint_indexes"],
            motion_start_idx=state["motion_start_idx"],
            motion_end_idx=state["motion_end_idx"],
            get_joint_pos=lambda frames: state["joint_pos"][frames][:, state["joint_indexes"]],
            get_joint_vel=lambda frames: state["joint_vel"][frames][:, state["joint_indexes"]],
        )
        self.motion_ids = state["motion_ids"]
        self.time_steps = state["time_steps"]
        self.ref_body_index = 0
        self.tracked_body_indexes = torch.arange(len(TRACKED_BODIES))
        self.motion_cfg = SimpleNamespace(body_names_to_track=TRACKED_BODIES)  # type: ignore[assignment]
        self.device = "cpu"

    @property
    def robot_body_pos_w(self) -> torch.Tensor:
        return self._state["robot_body_pos_w"]

    @property
    def robot_body_quat_w(self) -> torch.Tensor:
        return self._state["robot_body_quat_w"]

    @property
    def robot_ref_pos_w(self) -> torch.Tensor:
        return self._state["robot_body_pos_w"][:, 0]

    @property
    def robot_ref_quat_w(self) -> torch.Tensor:
        return self._state["robot_body_quat_w"][:, 0]


def _setup() -> tuple[Any, dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    data = {key: torch.from_numpy(value) for key, value in np.load(REFERENCE).items()}
    state = {key.removeprefix("state/"): value for key, value in data.items() if key.startswith("state/")}
    reference = {key.removeprefix("obs/"): value for key, value in data.items() if key.startswith("obs/")}
    command = _StateMotionCommand(state)
    env = SimpleNamespace(
        num_envs=6,
        device="cpu",
        command_manager=SimpleNamespace(get_state=lambda _: command),
        simulator=SimpleNamespace(scene=SimpleNamespace(env_origins=state["env_origins"])),
    )
    return env, state, reference


@pytest.mark.parametrize(
    ("name", "term"),
    [
        ("future_joint_targets", future_joint_targets),
        ("future_root_position_delta", future_root_position_delta),
        ("future_root_orientation", future_root_orientation),
    ],
)
def test_dense_targets_match_reference(name: str, term: Any) -> None:
    env, _, reference = _setup()
    torch.testing.assert_close(term(env), reference[name], rtol=1e-5, atol=1e-6)


def _sparse_term(env: Any) -> SparseKeypointTargets:
    return SparseKeypointTargets(ObsTermCfg(func="unused"), env)


def test_sparse_keypoints_match_reference() -> None:
    env, state, reference = _setup()
    term = _sparse_term(env)
    term.visibility()
    term.mode_indices[:] = state["mode_indices"]
    env.observation_manager = SimpleNamespace(get_term=lambda _group, _name: term)
    masks = sparse_keypoint_masks(env, "actor_targets", "obs1_sparse_poses")
    expected = reference["sparse_keypoints"]  # [poses (270) | masks (30)]
    torch.testing.assert_close(torch.cat((term.read(env), masks), dim=-1), expected, rtol=1e-5, atol=1e-6)
    rows = torch.tensor([1, 4])
    torch.testing.assert_close(term.read(env, rows), expected[rows, :270], rtol=1e-5, atol=1e-6)


def test_tracking_modes_are_redrawn_on_reset() -> None:
    env, _, _ = _setup()
    term = _sparse_term(env)
    torch.manual_seed(0)
    term.visibility()
    first = term.mode_indices.clone()
    assert bool(torch.all((first >= 0) & (first < len(DEFAULT_TRACKING_MODES))))
    term.visibility()
    torch.testing.assert_close(term.mode_indices, first)  # stable within an episode
    for _ in range(20):
        term.reset(torch.tensor([0]))
        term.visibility()
    torch.testing.assert_close(term.mode_indices[1:], first[1:])


def test_mode_select_marks_sparse_modes() -> None:
    env, state, _ = _setup()
    term = _sparse_term(env)
    term.visibility()
    term.mode_indices[:] = state["mode_indices"]
    env.observation_manager = SimpleNamespace(get_term=lambda _group, _name: term)
    select = tracking_mode_select(env, "actor_targets", "obs1_sparse_poses")
    assert select[:, 0].tolist() == [1.0] * 6
    assert select[:, 1].tolist() == [0.0, 1.0, 1.0, 1.0, 0.0, 1.0]


def test_rejects_invalid_modes() -> None:
    env, _, _ = _setup()
    with pytest.raises(ValueError, match="selects no key points"):
        SparseKeypointTargets(ObsTermCfg(func="unused", params={"tracking_modes": {"none": ("nose",)}}), env)
    with pytest.raises(ValueError, match="unknown tracking modes"):
        SparseKeypointTargets(ObsTermCfg(func="unused", params={"mode_weights": {"bad": 1.0}}), env)


def _build_terms(env: Any, terms: dict[str, ObsTermCfg]) -> dict[str, ObservationTermBase]:
    """The terms as the observation manager builds them: classes instantiated, functions wrapped."""
    built: dict[str, ObservationTermBase] = {}
    for name, cfg in terms.items():
        func = resolve_callable(cfg.func, context="observation term")
        is_class = isinstance(func, type) and issubclass(func, ObservationTermBase)
        built[name] = func(cfg, env) if is_class else FunctionTerm(cfg, env, func)
    return built


_ODOMETRY = "holosoma_tracker.terms.global_odometry"
# The Super Odometry inputs: Holosoma-Global's world-pose terms replaced by their odometry-corrupted versions.
SUPER_ODOMETRY_TERMS = {
    "obs0b_dense_root_pos": ObsTermCfg(func=f"{_ODOMETRY}:OdometryRootPositionDelta"),
    "obs0c_dense_root_ori": ObsTermCfg(func=f"{_ODOMETRY}:OdometryRootOrientation"),
    "obs1_sparse_poses": ObsTermCfg(func=f"{_ODOMETRY}:OdometrySparseKeypointTargets"),
    "obs4_pose_validity": ObsTermCfg(func=f"{_ODOMETRY}:pose_validity"),
    "obs5_base_lin_vel": ObsTermCfg(func=f"{_ODOMETRY}:OdometryBaseLinVel"),
}


def _odometry_corruption(num_envs: int) -> OdometryCorruption:
    corruption: Any = OdometryCorruption.__new__(OdometryCorruption)
    corruption.crossfade = OdometryCrossfade(iterations=500)
    corruption.process = OdometryErrorProcess(num_envs, "cpu", 0.02, OdometryErrorModel())
    corruption.windows = PoseDropoutWindows(num_envs, "cpu", PoseDropoutModel())
    corruption.bias = OdometryBias(num_envs, "cpu", corruption.crossfade.bias)
    corruption._train_steps = 250 * corruption.crossfade.steps_per_iteration  # mid-fade: bias and process channels
    return corruption


@pytest.mark.parametrize("super_odometry", [False, True], ids=["holosoma_global", "super_odometry"])
def test_every_target_term_reads_zero_rows(monkeypatch: pytest.MonkeyPatch, super_odometry: bool) -> None:
    """PPO setup measures each term's width by reading zero environments (``ObservationTermBase.shape``); terminal
    observations read a subset of the environments."""
    from holosoma_tracker.config_values.experiment import holosoma_global

    assert holosoma_global.observation is not None
    env, state, _ = _setup()
    terms = dict(holosoma_global.observation.groups["actor_targets"].terms)
    if super_odometry:
        monkeypatch.setattr(global_odometry, "base_lin_vel", lambda env: torch.zeros(env.num_envs, 3))
        corruption = _odometry_corruption(env.num_envs)
        env.randomization_manager = SimpleNamespace(get_state=lambda _: corruption)
        env.simulator.base_quat = state["robot_body_quat_w"][:, 0]
        env.episode_length_buf = torch.arange(env.num_envs) * 50
        terms |= SUPER_ODOMETRY_TERMS
    built = _build_terms(env, terms)
    env.observation_manager = SimpleNamespace(get_term=lambda _group, name: built[name])
    rows = torch.tensor([1, 4])
    for name, term in built.items():
        full = term.read(env, None, **term.cfg.params)
        assert term.shape(env) == tuple(full.shape[1:]), name
        torch.testing.assert_close(term.read(env, rows, **term.cfg.params), full[rows], msg=name)
