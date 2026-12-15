"""Helpers shared by the tracker tests."""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from torch import nn

import holosoma_tracker
from holosoma.config_types.observation import ObsTermCfg
from holosoma.managers.command.terms.wbt import MotionCommand
from holosoma_tracker.agents.config import GlobalPPOConfig
from holosoma_tracker.agents.global_ppo import GlobalPPO
from holosoma_tracker.command.config import MOTION_COMMAND_TERM, FailureAdaptiveSamplerConfig
from holosoma_tracker.command.sampler import FailureAdaptiveSampler
from holosoma_tracker.config_values.tracking_recipe import TRACKED_BODIES
from holosoma_tracker.terms.global_observation import DEFAULT_KEYPOINT_BODIES, SparseKeypointTargets
from holosoma_tracker.terms.observation import FUTURE_FRAMES
from holosoma_tracker.terms.odometry import OdometryBias, OdometryCorruption

MOTION = f"command.setup_terms.{MOTION_COMMAND_TERM}.params.motion_config"
"""Dotted config path of the motion command's motion config."""


def config_differences(left: Any, right: Any, path: str = "") -> list[str]:
    """Dotted paths at which two serialized configs differ (a key on one side only is one path)."""
    if isinstance(left, dict) and isinstance(right, dict):
        found: list[str] = []
        for key in sorted(set(left) | set(right)):
            child = f"{path}.{key}" if path else key
            if key not in left or key not in right:
                found.append(child)
            else:
                found.extend(config_differences(left[key], right[key], child))
        return found
    return [] if left == right else [path]


def bare_global_ppo(
    config: GlobalPPOConfig,
    modules: dict[str, nn.Module],
    learning_rates: tuple[float, float] | None = None,
) -> Any:
    """A ``GlobalPPO`` with the state its ``load`` reads and no environment: the ``actor``, ``critic``,
    ``actor_norm`` and ``critic_norm`` of ``modules`` and Adam optimizers at ``learning_rates`` (default: the
    config's)."""
    actor_lr, critic_lr = learning_rates or (config.actor_learning_rate, config.critic_learning_rate)
    ppo: Any = object.__new__(GlobalPPO)
    ppo.config = config
    ppo.device = "cpu"
    ppo.actor, ppo.critic = modules["actor"], modules["critic"]
    ppo.actor_obs_normalizer, ppo.critic_obs_normalizer = modules["actor_norm"], modules["critic_norm"]
    ppo.empirical_normalization = True
    ppo.actor_learning_rate, ppo.critic_learning_rate = actor_lr, critic_lr
    ppo.actor_optimizer = torch.optim.Adam(ppo.actor.parameters(), lr=actor_lr)
    ppo.critic_optimizer = torch.optim.Adam(ppo.critic.parameters(), lr=critic_lr)
    ppo.current_learning_iteration = 0
    return ppo


def failure_adaptive_sampler(
    lengths: Any, *, motion_prior: torch.Tensor | None = None, **overrides: Any
) -> FailureAdaptiveSampler:
    """A ``FailureAdaptiveSampler`` over clips of ``lengths`` frames (``FailureAdaptiveSamplerConfig(**overrides)``)."""
    config = FailureAdaptiveSamplerConfig(**overrides)
    return FailureAdaptiveSampler(config, torch.as_tensor(lengths), device="cpu", motion_prior=motion_prior)


class _OdometryCommand(MotionCommand):
    """A ``MotionCommand`` whose robot body orientations are ``body_quat`` (body 0 the reference body)."""

    def __init__(self, body_quat: torch.Tensor) -> None:
        self._body_quat = body_quat

    @property
    def robot_body_quat_w(self) -> torch.Tensor:
        return self._body_quat

    @property
    def robot_ref_quat_w(self) -> torch.Tensor:
        return self._body_quat[:, 0]


def odometry_corruption(process: Any, windows: Any, crossfade: Any, fade_weight: float) -> Any:
    """An ``OdometryCorruption`` holding only ``process``, ``windows``, ``crossfade``, zero biases and a fixed
    cross-fade weight."""
    corruption: Any = OdometryCorruption.__new__(OdometryCorruption)
    corruption.process, corruption.windows, corruption.crossfade = process, windows, crossfade
    corruption.bias = OdometryBias(int(process.e_pos_w.shape[0]), "cpu", crossfade.bias)
    corruption.fade_weight = lambda: fade_weight
    return corruption


def odometry_env(corruption: Any, body_quat: torch.Tensor, episode_length_buf: torch.Tensor) -> Any:
    """An environment with an ``_OdometryCommand`` and ``corruption`` as its odometry corruption term."""
    command = _OdometryCommand(body_quat)
    return SimpleNamespace(
        num_envs=int(body_quat.shape[0]),
        episode_length_buf=episode_length_buf,
        simulator=SimpleNamespace(base_quat=body_quat[:, 0]),
        command_manager=SimpleNamespace(get_state=lambda _: command),
        randomization_manager=SimpleNamespace(get_state=lambda _: corruption),
    )


def odometry_term(cls: Any, env: Any) -> Any:
    """The odometry observation term ``cls`` on ``env`` with default params (the recipe's key points for the sparse
    term)."""
    term = cls.__new__(cls)
    term.cfg, term.env = ObsTermCfg(func="unused"), env
    if issubclass(cls, SparseKeypointTargets):
        term.frame_offsets, term.keypoint_names = FUTURE_FRAMES, list(DEFAULT_KEYPOINT_BODIES)
        term._body_ids = torch.tensor([TRACKED_BODIES.index(body) for body in DEFAULT_KEYPOINT_BODIES.values()])
    return term


def odometry_reference_env(
    ref: dict[str, torch.Tensor],
    windows: Any,
    crossfade: Any,
    fade_weight: float,
    *,
    stale: torch.Tensor,
    episode_length_buf: torch.Tensor,
    bias_uniforms: torch.Tensor | None = None,
) -> Any:
    """``odometry_env`` on the error state and robot pose of an odometry reference fixture ``ref``, with the biases
    drawn from ``bias_uniforms`` if given."""
    process = SimpleNamespace(e_pos_w=ref["e_pos_w"], v_hat_w=ref["v_hat_w"], stale=stale)
    corruption = odometry_corruption(process, windows, crossfade, fade_weight)
    if bias_uniforms is not None:
        corruption.bias.resample(torch.arange(int(stale.shape[0])), bias_uniforms)
    return odometry_env(corruption, ref["body_quat"], episode_length_buf)


def patch_sparse_keypoints(monkeypatch: Any, poses: torch.Tensor, visibility: torch.Tensor) -> None:
    """Make ``SparseKeypointTargets`` read ``poses`` with ``visibility``: the clean key-point input of the odometry
    reference tests."""
    monkeypatch.setattr(SparseKeypointTargets, "read", lambda *_, **__: poses)
    monkeypatch.setattr(SparseKeypointTargets, "visibility", lambda _: visibility)


PACKAGE_DIR = Path(holosoma_tracker.__file__).resolve().parent
EVAL_README = PACKAGE_DIR / "eval" / "README.md"
SHA256 = re.compile(r"[0-9a-f]{64}")
CONTRACT_FIXTURE = Path(__file__).resolve().parent / "fixtures" / "holosoma_local_actor_contract.json"


def readme_table(heading: str) -> dict[str, list[str]]:
    """``{label: cells after the model name}`` of the evaluation kit README's table under ``heading``."""
    section = EVAL_README.read_text(encoding="utf-8").split(f"\n{heading}\n", 1)[1].split("\n#", 1)[0]
    rows = [line.strip("|").split("|") for line in section.splitlines() if line.startswith("| `")]
    return {cells[0].strip().strip("`"): [cell.strip() for cell in cells[2:]] for cells in rows}


def printed(text: str, value: float) -> bool:
    """Whether ``text`` is ``value`` rounded to the decimals ``text`` shows."""
    text = text.strip()
    return abs(float(text) - value) <= 0.5 * 10.0 ** -len(text.partition(".")[2]) + 1e-9


def yaw_pitch_quaternions(yaw: Any, pitch: Any = 0.0) -> Any:
    """wxyz quaternions of a rotation by ``yaw`` about z, then by ``pitch`` about the rotated y."""
    half_yaw = np.asarray(yaw, dtype=float) / 2
    half_pitch = np.broadcast_to(np.asarray(pitch, dtype=float), half_yaw.shape) / 2
    cz, sz, cy, sy = np.cos(half_yaw), np.sin(half_yaw), np.cos(half_pitch), np.sin(half_pitch)
    return np.stack((cz * cy, -sz * sy, cz * sy, sz * cy), axis=-1)


__all__ = [
    "CONTRACT_FIXTURE",
    "EVAL_README",
    "MOTION",
    "PACKAGE_DIR",
    "SHA256",
    "bare_global_ppo",
    "config_differences",
    "failure_adaptive_sampler",
    "odometry_corruption",
    "odometry_env",
    "odometry_reference_env",
    "odometry_term",
    "patch_sparse_keypoints",
    "printed",
    "readme_table",
    "yaw_pitch_quaternions",
]
