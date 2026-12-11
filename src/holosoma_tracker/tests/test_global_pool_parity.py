"""``GlobalMotionCommand`` holds only the clips it can read and draws exactly what the in-memory command draws.

``InMemoryMotionCommand`` below is the reference command: it loads every clip of ``motion_dir`` and indexes the clips
by corpus id. Both commands run in lockstep on a synthetic corpus, each on its own environment and its own copy of
the global random stream, through resets, failures, clip ends, pool redraws, a checkpoint resume and evaluation.
After every step these must be bit-identical:

- the corpus clip and frame of every environment;
- the reference frames read at them (current and future frames, tracked-body targets);
- the reset states written to the simulator;
- the sampler counters, pool and distributions;
- the random stream.

The data of every clip the pooled command holds must equal the reference's data for that clip. The pooled command
must hold exactly the clips of its active pool and the clips environments are on, and read a clip from disk only
when the clip enters the pool.
"""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Callable, Iterable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from holosoma.config_types.command import CommandTermCfg
from holosoma.utils.rotations import quat_conjugate, quat_mul
from holosoma_tracker.command.base import TrackerMotionCommandBase
from holosoma_tracker.command.config import FailureAdaptiveSamplerConfig, GlobalMotionConfig
from holosoma_tracker.command.global_motion_command import GlobalMotionCommand
from holosoma_tracker.command.global_sampler import FailureAdaptiveSampler
from holosoma_tracker.command.loader import TrackerMultiMotionLoader

pytestmark = pytest.mark.no_sim

FPS = 50
NUM_CLIPS = 200
NUM_ENVS = 48
POOL_SIZE = 16
POOL_INTERVAL = 30
EPISODE_STEPS = 90
FAILURE_PROB = 0.04
ROBOT_BODIES = ("pelvis", "torso_link", "left_wrist_yaw_link", "right_wrist_yaw_link")
ROBOT_JOINTS = ("waist_yaw_joint", "left_knee_joint", "right_knee_joint", "left_elbow_joint")
# The clips store more bodies and joints than the robot has, in another order.
CLIP_BODIES = ("pelvis", "head_link", "right_wrist_yaw_link", "torso_link", "left_wrist_yaw_link")
CLIP_JOINTS = ("left_knee_joint", "waist_yaw_joint", "neck_joint", "left_elbow_joint", "right_knee_joint")
LOW_PATTERN = "^low_"
LOW_FACTOR = 10.0
FRAME_FIELDS = ("_joint_pos", "_joint_vel", "_body_pos_w", "_body_quat_w", "_body_lin_vel_w", "_body_ang_vel_w")
FUTURE_OFFSETS = (0, 1, 5, 25)


# ---------------------------------------------------------------------------------------------------- reference


_VELOCITY_SMOOTHING_SIGMA = 2.0
_VELOCITY_SMOOTHING_RADIUS = 8


def _gaussian_smooth_time(values: torch.Tensor) -> torch.Tensor:
    if values.shape[0] == 0:
        return values.clone()
    radius = _VELOCITY_SMOOTHING_RADIUS
    offsets = torch.arange(-radius, radius + 1, dtype=values.dtype, device=values.device)
    kernel = torch.exp(-0.5 * (offsets / _VELOCITY_SMOOTHING_SIGMA).square())
    kernel /= kernel.sum()
    series = values.reshape(values.shape[0], -1).transpose(0, 1).unsqueeze(0)
    channels = series.shape[1]
    weights = kernel.reshape(1, 1, -1).expand(channels, 1, -1)
    smoothed = F.conv1d(F.pad(series, (radius, radius), mode="replicate"), weights, groups=channels)
    return smoothed.squeeze(0).transpose(0, 1).reshape_as(values)


def _linear_velocity(positions: torch.Tensor, fps: float) -> torch.Tensor:
    velocity = torch.zeros_like(positions)
    if positions.shape[0] >= 2:
        velocity[0] = (positions[1] - positions[0]) * fps
        velocity[-1] = (positions[-1] - positions[-2]) * fps
        velocity[1:-1] = (positions[2:] - positions[:-2]) * (fps / 2.0)
    return _gaussian_smooth_time(velocity)


def _joint_velocity(joint_positions: torch.Tensor, fps: float) -> torch.Tensor:
    if joint_positions.shape[0] < 2:
        return torch.zeros_like(joint_positions)
    differences = (joint_positions[1:] - joint_positions[:-1]) * fps
    terminal = differences[-2:-1] if differences.shape[0] > 1 else differences[-1:]
    return torch.cat((differences, terminal), dim=0)


def _angular_velocity(quaternions: torch.Tensor, fps: float) -> torch.Tensor:
    velocity = torch.zeros((*quaternions.shape[:-1], 3), dtype=quaternions.dtype, device=quaternions.device)
    if quaternions.shape[0] >= 2:
        relative = quat_mul(quaternions[1:], quat_conjugate(quaternions[:-1], w_last=True), w_last=True)
        relative = relative / relative.norm(dim=-1, keepdim=True).clamp_min(torch.finfo(relative.dtype).eps)
        angle = (2.0 * relative[..., 3].square() - 1.0).clamp(-1.0, 1.0).acos()
        axis = relative[..., :3] / relative[..., :3].norm(dim=-1, keepdim=True).clamp_min(1.0e-9)
        velocity[:-1] = axis * angle.unsqueeze(-1) * fps
    return _gaussian_smooth_time(velocity)


class InMemoryMotionCommand(TrackerMotionCommandBase):
    """The reference command: every clip of ``motion_dir`` in memory, ``motion_ids`` are corpus ids.

    The reference read the prior patterns from the sampler config and matched them against the stems of the loaded
    files; here they are ``motion_weight_patterns``, matched against ``motion_filenames`` (the same stems).
    """

    motion_cfg: GlobalMotionConfig
    motion_weight_patterns: dict[str, float] = {}

    def setup(self) -> None:
        super().setup()
        cfg = self.motion_cfg
        self._time_warp_scale = torch.ones(self.num_envs, device=self.device)
        self._time_warp_residual = torch.zeros(self.num_envs, device=self.device)
        self._frozen_segments: dict[int, dict[str, torch.Tensor]] = {}
        self.sampler: FailureAdaptiveSampler | None = None
        if cfg.recompute_velocities:
            self._recompute_velocities(range(self.motion.num_motions))
        if cfg.failure_adaptive_sampler is not None:
            assert isinstance(self.motion, TrackerMultiMotionLoader)
            lengths = self.motion.motion_end_idx - self.motion.motion_start_idx
            self.sampler = FailureAdaptiveSampler(
                lengths, cfg.failure_adaptive_sampler, self.device, motion_prior=self._motion_prior()
            )
        self._redraw_frozen_frames()

    def _motion_prior(self) -> torch.Tensor | None:
        patterns = self.motion_weight_patterns
        if not patterns:
            return None
        stems = list(self.motion.motion_filenames)
        weights = torch.ones(len(stems), dtype=torch.float32)
        for pattern, weight in patterns.items():
            regex = re.compile(pattern)
            mask = torch.tensor([regex.search(stem) is not None for stem in stems], dtype=torch.bool)
            weights[mask] = weights[mask].clamp_min(weight)
        return weights.to(self.device)

    def _recompute_velocities(self, motion_ids: Iterable[int]) -> None:
        motion = self.motion
        fps = float(motion.fps)
        for motion_id in motion_ids:
            start = int(motion.motion_start_idx[motion_id])
            end = int(motion.motion_end_idx[motion_id])
            motion._joint_vel[start:end] = _joint_velocity(motion._joint_pos[start:end], fps)
            motion._body_lin_vel_w[start:end] = _linear_velocity(motion._body_pos_w[start:end], fps)
            motion._body_ang_vel_w[start:end] = _angular_velocity(motion._body_quat_w[start:end], fps)

    def _redraw_frozen_frames(self) -> None:
        probability = self.motion_cfg.freeze_frame_prob
        if probability == 0.0 or self._env.is_evaluating:
            return
        motion = self.motion
        changed = list(self._frozen_segments)
        for motion_id, segments in self._frozen_segments.items():
            start = int(motion.motion_end_idx[motion_id]) - segments["_joint_pos"].shape[0]
            for name, original in segments.items():
                getattr(motion, name)[start : start + original.shape[0]] = original
        self._frozen_segments = {}

        num_motions = motion.num_motions
        lengths = motion.motion_end_idx - motion.motion_start_idx
        selected = torch.nonzero(torch.rand(num_motions, device=self.device) < probability).flatten()
        offsets = (torch.rand(selected.numel(), device=self.device) * lengths[selected]).long()
        for motion_id, offset in zip(selected.tolist(), offsets.tolist(), strict=True):
            freeze = int(motion.motion_start_idx[motion_id]) + offset
            end = int(motion.motion_end_idx[motion_id])
            segments = {}
            for name in ("_joint_pos", "_body_pos_w", "_body_quat_w"):
                values = getattr(motion, name)
                segments[name] = values[freeze:end].clone()
                values[freeze:end] = values[freeze].unsqueeze(0)
            self._frozen_segments[motion_id] = segments
            changed.append(motion_id)
        self._recompute_velocities(sorted(set(changed)))

    def reset(self, env_ids: torch.Tensor | None) -> None:
        env_ids = self._ensure_index_tensor(env_ids)
        if env_ids.numel() == 0:
            return
        failed = torch.zeros(env_ids.numel(), dtype=torch.bool, device=self.device)
        if not self._env.is_evaluating:
            had_episode = self._env._pending_episode_lengths[env_ids] > 0
            failed = self._env.termination_manager.terminated[env_ids] & had_episode
        failed_env_ids = env_ids[failed]
        self._failed_motion_ids = self.motion_ids[failed_env_ids].clone()
        self._failed_time_steps = self.time_steps[failed_env_ids].clone()
        self._failed_env_ids: torch.Tensor | None = failed_env_ids

        sampler_cfg = self.motion_cfg.failure_adaptive_sampler
        if self.sampler is not None and failed_env_ids.numel() > 0:
            assert sampler_cfg is not None
            # credit_failure_at_failed_frame=True, the only setting the release keeps.
            local = self._failed_time_steps - self.motion.motion_start_idx[self._failed_motion_ids]
            self.sampler.record(self._failed_motion_ids, local, torch.ones_like(failed_env_ids, dtype=torch.bool))

        super().reset(env_ids)

        if self._env.is_evaluating:
            self._time_warp_scale[env_ids] = 1.0
        else:
            low, high = self.motion_cfg.time_warp_range
            self._time_warp_scale[env_ids] = low + (high - low) * torch.rand(env_ids.numel(), device=self.device)
        self._time_warp_residual[env_ids] = 0.0

    def init_buffers(self) -> None:
        super().init_buffers()
        self._pending_failures = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    def _sample_motion_frames(self, env_ids: torch.Tensor) -> None:
        if self.sampler is None or self._env.is_evaluating:
            super()._sample_motion_frames(env_ids)
        else:
            motion_ids, local_frames = self.sampler.sample(env_ids.numel())
            self.motion_ids[env_ids] = motion_ids
            start_idx = self.motion.motion_start_idx[motion_ids]
            end_idx = self.motion.motion_end_idx[motion_ids]
            self.time_steps[env_ids] = torch.minimum(start_idx + local_frames, end_idx - 2).clamp_min(start_idx)
        self._restart_near_failures()

    def _restart_near_failures(self) -> None:
        probability = self.motion_cfg.restart_near_failure_prob
        failed_env_ids = getattr(self, "_failed_env_ids", None)
        self._failed_env_ids = None
        if probability == 0.0 or failed_env_ids is None or failed_env_ids.numel() == 0:
            return
        keep = torch.rand(failed_env_ids.numel(), device=self.device) < probability
        env_ids = failed_env_ids[keep]
        motion_ids = self._failed_motion_ids[keep]
        start_idx = self.motion.motion_start_idx[motion_ids]
        end_idx = self.motion.motion_end_idx[motion_ids]
        frames = self._failed_time_steps[keep] - self.motion_cfg.restart_near_failure_backoff_frames
        self.motion_ids[env_ids] = motion_ids
        self.time_steps[env_ids] = torch.minimum(frames.clamp_min(0).maximum(start_idx), end_idx - 2)

    def step(self) -> None:
        if self.sampler is not None and not self._env.is_evaluating:
            local = self.time_steps - self.motion.motion_start_idx[self.motion_ids]
            self.sampler.record(self.motion_ids, local, self._pending_failures)
            self._pending_failures.zero_()
            pool_before = self.sampler.steps // self.sampler.cfg.pool_resample_interval_steps
            self.sampler.step()
            if self.sampler.steps // self.sampler.cfg.pool_resample_interval_steps != pool_before:
                self._redraw_frozen_frames()
        super().step()

    def _advance_time_steps(self, advance_mask: torch.Tensor) -> None:
        if self._env.is_evaluating or self.motion_cfg.time_warp_range == (1.0, 1.0):
            super()._advance_time_steps(advance_mask)
            return
        residual = self._time_warp_residual + torch.where(
            advance_mask, self._time_warp_scale - 1.0, torch.zeros_like(self._time_warp_scale)
        )
        extra = torch.floor(residual).long()
        self._time_warp_residual.copy_(residual - extra.float())
        start_idx = self.motion.motion_start_idx[self.motion_ids]
        last_idx = self.motion.motion_end_idx[self.motion_ids] - 1
        warped = torch.minimum(torch.maximum(self.time_steps + extra, start_idx), last_idx)
        self.time_steps.copy_(torch.where(advance_mask, warped, self.time_steps) + advance_mask.long())

    def state_dict(self) -> dict[str, Any]:
        return {} if self.sampler is None else {"failure_adaptive_sampler": self.sampler.state_dict()}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if self.sampler is not None and "failure_adaptive_sampler" in state:
            self.sampler.load_state_dict(state["failure_adaptive_sampler"])


# ---------------------------------------------------------------------------------------------------- corpus


def _unit(values: np.ndarray) -> np.ndarray:
    return values / np.linalg.norm(values, axis=-1, keepdims=True)


def _write_corpus(root: Path, num_clips: int = NUM_CLIPS, seed: int = 0) -> int:
    """Smooth random clips of 2 to 260 frames; every 7th is a low clip. Returns the number of low clips."""
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    low = 0
    for index in range(num_clips):
        frames = int(rng.integers(2, 261))
        is_low = index % 7 == 0
        low += is_low
        time = np.arange(frames, dtype=np.float64)[:, None] / FPS

        def wave(*shape: int, time: np.ndarray = time) -> np.ndarray:
            amplitude = rng.uniform(0.1, 1.0, shape)
            frequency = rng.uniform(0.2, 3.0, shape)
            phase = rng.uniform(0.0, 2 * np.pi, shape)
            return amplitude * np.sin(frequency * time.reshape(-1, *([1] * len(shape))) + phase)

        root_pos = wave(3)
        root_quat = _unit(np.concatenate((np.ones((frames, 1)), 0.3 * wave(3)), axis=1))
        joint_pos = np.concatenate((root_pos, root_quat, wave(len(CLIP_JOINTS))), axis=1)
        body_pos = wave(len(CLIP_BODIES), 3)
        body_quat = _unit(np.concatenate((np.ones((frames, len(CLIP_BODIES), 1)), 0.5 * wave(len(CLIP_BODIES), 3)), -1))
        np.savez(
            root / f"{'low' if is_low else 'clip'}_{index:03d}.npz",
            fps=np.float64(FPS),
            joint_pos=joint_pos.astype(np.float32),
            joint_vel=rng.normal(size=(frames, 6 + len(CLIP_JOINTS))).astype(np.float32),
            body_pos_w=body_pos.astype(np.float32),
            body_quat_w=body_quat.astype(np.float32),
            body_lin_vel_w=rng.normal(size=body_pos.shape).astype(np.float32),
            body_ang_vel_w=rng.normal(size=body_pos.shape).astype(np.float32),
            body_names=np.array(CLIP_BODIES),
            joint_names=np.array(CLIP_JOINTS),
        )
    return low


def _configs(tmp_path: Path, **overrides: Any) -> tuple[GlobalMotionConfig, GlobalMotionConfig]:
    """The reference and pooled motion configs of one recipe (the prior as patterns and as a spec)."""
    motion_dir = tmp_path / "clips"
    low = _write_corpus(motion_dir)
    spec = tmp_path / "low_spec.json"
    spec.write_text(
        json.dumps(
            {
                "catalog_count": NUM_CLIPS,
                "categories": {"low": {"regex": LOW_PATTERN, "factor": LOW_FACTOR, "count": low}},
            }
        ),
        encoding="utf-8",
    )
    sampler = FailureAdaptiveSamplerConfig(
        bin_size_frames=10,
        pre_failure_window_frames=8,
        active_pool_size=POOL_SIZE,
        pool_resample_interval_steps=POOL_INTERVAL,
        probability_refresh_interval_steps=6,
        counter_sync_interval_steps=12,
    )
    options: dict[str, Any] = {
        "motion_file": "",
        "motion_dir": str(motion_dir),
        "body_names_to_track": list(ROBOT_BODIES),
        "body_name_ref": ["pelvis"],
        "failure_adaptive_sampler": sampler,
        "restart_near_failure_prob": 0.5,
        "restart_near_failure_backoff_frames": 5,
        "time_warp_range": (1.0, 1.35),
        "freeze_frame_prob": 0.3,
        "recompute_velocities": True,
        "motion_load_workers": 1,
    }
    options.update(overrides)
    reference = GlobalMotionConfig(**options)
    return reference, GlobalMotionConfig(**{**options, "oversample_spec": str(spec)})


# ---------------------------------------------------------------------------------------------------- environment


class _Simulator:
    """The simulator state a motion command reads and writes; bodies follow the root as on a forward pass."""

    def __init__(self, num_envs: int) -> None:
        bodies, dofs = len(ROBOT_BODIES), len(ROBOT_JOINTS)
        self.body_names = list(ROBOT_BODIES)
        self.root_body_name = ROBOT_BODIES[0]
        self.dof_names = list(ROBOT_JOINTS)
        self.dof_pos = torch.zeros(num_envs, dofs)
        self.dof_vel = torch.zeros(num_envs, dofs)
        self.dof_pos_limits = torch.tensor([[-0.8, 0.8]] * dofs)
        self.simulator_config = SimpleNamespace(sim=SimpleNamespace(num_rerenders_on_reset=0))
        self.sensor_manager = SimpleNamespace(reset_contacts=lambda _env_ids: None)
        self.robot_root_states = torch.zeros(num_envs, 13)
        self.robot_root_states[:, 6] = 1.0
        self.rigid_body_pos_w = torch.zeros(num_envs, bodies, 3)
        self.rigid_body_quat_w = torch.zeros(num_envs, bodies, 4)
        self.rigid_body_quat_w[..., 3] = 1.0
        self.rigid_body_lin_vel_w = torch.zeros(num_envs, bodies, 3)
        self.rigid_body_ang_vel_w = torch.zeros(num_envs, bodies, 3)
        self.scene = SimpleNamespace(env_origins=torch.arange(num_envs * 3, dtype=torch.float32).view(num_envs, 3))

    def get_dof_limits_properties(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.dof_pos_limits, torch.full((len(ROBOT_JOINTS),), 20.0), torch.full((len(ROBOT_JOINTS),), 100.0)

    def render_sensors(self, env_ids: torch.Tensor, repeats: int) -> None:
        pass

    def forward_kinematics(self) -> None:
        offsets = torch.linspace(0.0, 0.3, len(ROBOT_BODIES)).view(1, -1, 1)
        self.rigid_body_pos_w.copy_(self.robot_root_states[:, None, :3] + offsets)
        self.rigid_body_quat_w.copy_(self.robot_root_states[:, None, 3:7].expand_as(self.rigid_body_quat_w))
        self.rigid_body_lin_vel_w.copy_(self.robot_root_states[:, None, 7:10].expand_as(self.rigid_body_lin_vel_w))
        self.rigid_body_ang_vel_w.copy_(self.robot_root_states[:, None, 10:13].expand_as(self.rigid_body_ang_vel_w))


def _environment() -> SimpleNamespace:
    return SimpleNamespace(
        num_envs=NUM_ENVS,
        device="cpu",
        dt=1.0 / FPS,
        viewer=None,
        is_evaluating=False,
        simulator=_Simulator(NUM_ENVS),
        robot_config=SimpleNamespace(
            init_state=SimpleNamespace(orientation_xyzw=[0.0, 0.0, 0.0, 1.0], position=[0.0, 0.0, 0.8]),
            asset=SimpleNamespace(fix_base_link=False),
            body_tags={},
        ),
        termination_manager=SimpleNamespace(
            terminated=torch.zeros(NUM_ENVS, dtype=torch.bool), cfg=SimpleNamespace(terms={})
        ),
        randomization_manager=SimpleNamespace(get_state=lambda _name: None),
        observation_manager=SimpleNamespace(reset=lambda _env_ids: None),
        _pending_episode_lengths=torch.zeros(NUM_ENVS, dtype=torch.long),
        episode_length_buf=torch.zeros(NUM_ENVS, dtype=torch.long),
        log_dict={},
    )


class _Arm:
    """One command on its own environment and its own copy of the global random stream."""

    def __init__(
        self, command_cls: type[TrackerMotionCommandBase], config: GlobalMotionConfig, rng_state: torch.Tensor
    ) -> None:
        self.rng_state = rng_state.clone()
        self.in_use_at_redraw: torch.Tensor | None = None
        self.env: Any = _environment()
        self.command: Any = command_cls(CommandTermCfg(func="", params={"motion_config": config}), self.env)
        self.run(self.command.setup)

    def run(self, call: Callable[..., None], *args: Any) -> None:
        torch.set_rng_state(self.rng_state)
        try:
            call(*args)
        finally:
            self.rng_state = torch.get_rng_state()

    def reset(self, env_ids: torch.Tensor) -> None:
        env = self.env
        env._pending_episode_lengths[env_ids] = env.episode_length_buf[env_ids]
        self.run(self.command.reset, env_ids)
        env.episode_length_buf[env_ids] = 0
        env.simulator.forward_kinematics()

    def step(self, failed: torch.Tensor) -> None:
        env = self.env
        env.termination_manager.terminated = failed.clone()
        self.reset(torch.nonzero(failed | (env.episode_length_buf >= EPISODE_STEPS)).flatten())
        # A pool redraw happens before the step advances the clips, so it holds the clips in use at this point.
        self.in_use_at_redraw = _corpus_clips(self.command)
        self.run(self.command.step)
        env.episode_length_buf += 1


def _corpus_clips(command: Any) -> torch.Tensor:
    clip_ids = getattr(command, "clip_ids", None)
    return command.motion_ids.clone() if clip_ids is None else clip_ids[command.motion_ids]


def _snapshot(arm: _Arm) -> dict[str, torch.Tensor]:
    command, simulator = arm.command, arm.env.simulator
    motion = command.motion
    start = motion.motion_start_idx[command.motion_ids]
    end = motion.motion_end_idx[command.motion_ids]
    current = torch.minimum(command.time_steps, end - 1)
    offsets = torch.tensor(FUTURE_OFFSETS)
    future = torch.minimum(current[:, None] + offsets, (end - 1)[:, None]).reshape(-1)
    sampler = command.sampler
    snapshot = {
        "clip": _corpus_clips(command),
        "local_frame": command.time_steps - start,
        "clip_length": end - start,
        "clip_end": motion.motion_ends[current],
        **{f"current{name}": getattr(motion, name)[current] for name in FRAME_FIELDS},
        **{f"future{name}": getattr(motion, name)[future] for name in FRAME_FIELDS},
        "joint_pos": command.joint_pos,
        "joint_vel": command.joint_vel,
        "body_pos_w": command.body_pos_w,
        "body_quat_w": command.body_quat_w,
        "body_lin_vel_w": command.body_lin_vel_w,
        "body_ang_vel_w": command.body_ang_vel_w,
        "ref_pos_w": command.ref_pos_w,
        "body_pos_relative_w": command.body_pos_relative_w,
        "body_quat_relative_w": command.body_quat_relative_w,
        "running_ref_root_height": command.running_ref_root_height,
        "time_warp_scale": command._time_warp_scale,
        "time_warp_residual": command._time_warp_residual,
        "dof_pos": simulator.dof_pos,
        "dof_vel": simulator.dof_vel,
        "root_states": simulator.robot_root_states,
        "sampler_steps": torch.tensor(sampler.steps),
        "bin_exposures": sampler.bin_exposures,
        "bin_failures": sampler.bin_failures,
        "pool": sampler.pool_motion_ids,
        "pool_bin_probabilities": sampler.pool_bin_probabilities,
        "motion_probabilities": sampler.motion_probabilities,
        "rng_state": arm.rng_state,
    }
    metrics = {name: value for name, value in arm.env.log_dict.items() if isinstance(value, torch.Tensor)}
    snapshot.update({f"metric:{name}": value for name, value in metrics.items()})
    return {name: value.clone() for name, value in snapshot.items()}


SAMPLER_STATE = (
    "sampler_steps",
    "bin_exposures",
    "bin_failures",
    "pool",
    "pool_bin_probabilities",
    "motion_probabilities",
    "rng_state",
)


def _assert_identical(reference: _Arm, pooled: _Arm, when: str, *, environments: bool = True) -> None:
    """Snapshots are equal; before the first reset environments have no clip yet, so only the sampler is compared."""
    expected, actual = _snapshot(reference), _snapshot(pooled)
    assert expected.keys() == actual.keys(), when
    for name, value in expected.items():
        if environments or name in SAMPLER_STATE:
            assert torch.equal(value, actual[name]), f"{when}: {name} differs"


def _assert_held_clips_match(reference: _Arm, pooled: _Arm, when: str) -> None:
    """Every clip the pooled command holds has the reference's frames, freezes and velocities included."""
    held, full = pooled.command.motion, reference.command.motion
    for slot, clip in enumerate(pooled.command.clip_ids.tolist()):
        mine = slice(int(held.motion_start_idx[slot]), int(held.motion_end_idx[slot]))
        theirs = slice(int(full.motion_start_idx[clip]), int(full.motion_end_idx[clip]))
        for name in (*FRAME_FIELDS, "motion_ends"):
            assert torch.equal(getattr(held, name)[mine], getattr(full, name)[theirs]), f"{when}: clip {clip} {name}"


class _Reads:
    """Records the clip files the commands read."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.files: list[str] = []
        original = TrackerMultiMotionLoader.from_files.__func__  # type: ignore[attr-defined]

        def from_files(cls: type[TrackerMultiMotionLoader], motion_files: list[str], *args: Any, **kwargs: Any) -> Any:
            self.files.extend(Path(path).stem for path in motion_files)
            return original(cls, motion_files, *args, **kwargs)

        monkeypatch.setattr(TrackerMultiMotionLoader, "from_files", classmethod(from_files))

    def take(self) -> list[str]:
        files, self.files = self.files, []
        return files


def _held(arm: _Arm) -> set[int]:
    return set(arm.command.clip_ids.tolist())


def _wanted(arm: _Arm, in_use: torch.Tensor | None = None) -> set[int]:
    command = arm.command
    in_use = _corpus_clips(command) if in_use is None else in_use
    return set(command.sampler.pool_motion_ids.tolist()) | set(in_use.tolist())


def _check_memory(pooled: _Arm, held_before: set[int], reads: list[str], pool_changed: bool, when: str) -> None:
    """Hold the pool and the clips in use, nothing else; read only the clips that enter."""
    command = pooled.command
    held = _held(pooled)
    in_use = set(_corpus_clips(command).tolist())
    names = [Path(path).stem for path in command.corpus.names]
    assert in_use <= held, when
    if pool_changed:
        assert held == _wanted(pooled, pooled.in_use_at_redraw), when
    else:
        assert held == held_before, when
    assert sorted(reads) == sorted(names[clip] for clip in held - held_before), when
    lengths = command.clip_lengths
    assert command.motion.time_step_total == int(lengths[sorted(held)].sum()), when
    assert len(held) <= command.sampler.cfg.active_pool_size + NUM_ENVS, when


def _failures(rng: np.random.Generator) -> torch.Tensor:
    return torch.from_numpy(rng.random(NUM_ENVS) < FAILURE_PROB)


def _start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **overrides: Any) -> tuple[_Arm, _Arm, _Reads]:
    reference_config, pooled_config = _configs(tmp_path, **overrides)
    monkeypatch.setattr(InMemoryMotionCommand, "motion_weight_patterns", {LOW_PATTERN: LOW_FACTOR})
    torch.manual_seed(0)
    seed_state = torch.get_rng_state()
    reference = _Arm(InMemoryMotionCommand, reference_config, seed_state)
    reads = _Reads(monkeypatch)
    pooled = _Arm(GlobalMotionCommand, pooled_config, seed_state)
    names = [Path(name).stem for name in pooled.command.corpus.names]
    assert sorted(reads.take()) == sorted(names[clip] for clip in _held(pooled))
    assert _held(pooled) == _wanted(pooled)
    _assert_identical(reference, pooled, "setup", environments=False)
    _assert_held_clips_match(reference, pooled, "setup")

    every_env = torch.arange(NUM_ENVS)
    reference.reset(every_env)
    pooled.reset(every_env)
    _assert_identical(reference, pooled, "initial reset")
    assert reads.take() == []
    return reference, pooled, reads


def _run(reference: _Arm, pooled: _Arm, reads: _Reads, steps: int, rng: np.random.Generator, label: str) -> int:
    """Lockstep steps with every check; returns the number of pool redraws."""
    redraws = 0
    for index in range(steps):
        failed = _failures(rng)
        held_before = _held(pooled)
        pool_before = pooled.command.sampler.steps // POOL_INTERVAL
        reference.step(failed)
        pooled.step(failed)
        pool_changed = pooled.command.sampler.steps // POOL_INTERVAL != pool_before
        redraws += pool_changed
        when = f"{label} step {index}"
        _assert_identical(reference, pooled, when)
        _check_memory(pooled, held_before, reads.take(), pool_changed, when)
        if pool_changed or index % 10 == 0:
            _assert_held_clips_match(reference, pooled, when)
    return redraws


# ---------------------------------------------------------------------------------------------------- tests


RECIPES: dict[str, dict[str, Any]] = {
    "global_recipe": {},
    "file_velocities": {
        "recompute_velocities": False,
        "freeze_frame_prob": 0.0,
        "recompute_velocities_from_positions": True,
    },
    "no_warp_no_restart": {
        "time_warp_range": (1.0, 1.0),
        "restart_near_failure_prob": 0.0,
        "failure_adaptive_sampler": FailureAdaptiveSamplerConfig(
            bin_size_frames=25,
            pre_failure_window_frames=1,
            active_pool_size=POOL_SIZE,
            pool_resample_interval_steps=POOL_INTERVAL,
            probability_refresh_interval_steps=POOL_INTERVAL,
        ),
    },
}


@pytest.mark.parametrize("recipe", sorted(RECIPES))
def test_pooled_command_draws_and_reads_what_the_in_memory_command_does(
    recipe: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reference, pooled, reads = _start(tmp_path, monkeypatch, **RECIPES[recipe])
    rng = np.random.default_rng(1)
    redraws = _run(reference, pooled, reads, 12 * POOL_INTERVAL, rng, "train")
    assert redraws == 12
    # The reference holds the whole corpus; the pooled command a small part of it.
    assert pooled.command.motion.time_step_total * 3 < reference.command.motion.time_step_total


def test_pooled_command_resumes_like_the_in_memory_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    reference, pooled, reads = _start(tmp_path, monkeypatch)
    rng = np.random.default_rng(2)
    _run(reference, pooled, reads, 5 * POOL_INTERVAL + 7, rng, "before resume")

    states = [copy.deepcopy(arm.command.state_dict()) for arm in (reference, pooled)]
    torch.manual_seed(1)
    seed_state = torch.get_rng_state()
    reference_config = reference.command.motion_cfg
    pooled_config = pooled.command.motion_cfg
    reference = _Arm(InMemoryMotionCommand, reference_config, seed_state)
    pooled = _Arm(GlobalMotionCommand, pooled_config, seed_state)
    reads.take()
    reference.run(reference.command.load_state_dict, states[0])
    held_before = _held(pooled)
    pooled.run(pooled.command.load_state_dict, states[1])
    _assert_identical(reference, pooled, "resume", environments=False)
    _assert_held_clips_match(reference, pooled, "resume")
    pooled.in_use_at_redraw = None
    _check_memory(pooled, held_before, reads.take(), True, "resume")

    every_env = torch.arange(NUM_ENVS)
    reference.reset(every_env)
    pooled.reset(every_env)
    _assert_identical(reference, pooled, "reset after resume")
    _run(reference, pooled, reads, 4 * POOL_INTERVAL, rng, "after resume")


def test_pooled_command_evaluates_like_the_in_memory_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    reference, pooled, reads = _start(tmp_path, monkeypatch)
    every_env = torch.arange(NUM_ENVS)
    rng = np.random.default_rng(3)
    _run(reference, pooled, reads, 2 * POOL_INTERVAL + 3, rng, "train")

    for arm in (reference, pooled):
        arm.env.is_evaluating = True
        arm.reset(every_env)
    _assert_identical(reference, pooled, "eval reset")
    _assert_held_clips_match(reference, pooled, "eval reset")
    evaluated = set(range(NUM_ENVS))
    assert set(_corpus_clips(pooled.command).tolist()) == evaluated
    assert evaluated <= _held(pooled)
    reads.take()
    for index in range(3 * EPISODE_STEPS):
        failed = _failures(rng)
        reference.step(failed)
        pooled.step(failed)
        _assert_identical(reference, pooled, f"eval step {index}")
    assert set(_corpus_clips(pooled.command).tolist()) == evaluated
    assert reads.take() == []


def test_a_bad_clip_fails_at_startup(tmp_path: Path) -> None:
    _, pooled_config = _configs(tmp_path)
    path = tmp_path / "clips" / "clip_001.npz"
    clip = dict(np.load(path))
    clip["body_names"] = np.array([name.replace("left_wrist_yaw_link", "neck_link") for name in CLIP_BODIES])
    np.savez(path, **clip)
    with pytest.raises(ValueError, match="clip_001.npz: the clip lacks the robot's"):
        _Arm(GlobalMotionCommand, pooled_config, torch.get_rng_state())
