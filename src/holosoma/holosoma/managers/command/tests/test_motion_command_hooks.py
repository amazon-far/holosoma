"""``MotionCommand`` and motion-loader hooks: the one-frame-clip reset, the motion-side anchor, the step and reset seams
and the loaders' ``_post_load`` (no sim)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from holosoma.config_types.command import NoiseToInitialPoseConfig
from holosoma.managers.command.terms.wbt import MotionCommand, MotionLoader, MultiMotionLoader, concat_motion_frames

pytestmark = pytest.mark.no_sim

NUM_ENVS = 2


def _command(starts: list[int], ends: list[int], *, adaptive: bool = False) -> Any:
    """A ``MotionCommand`` over clips ``[starts[i], ends[i])`` of a two-body motion, its reset state set by hand."""
    frames = ends[-1]
    term: Any = MotionCommand.__new__(MotionCommand)
    term.motion_cfg = SimpleNamespace(
        use_adaptive_timesteps_sampler=adaptive,
        start_at_timestep_zero_prob=0.0,
        freeze_at_timestep_zero_prob=0.0,
        body_names_to_track=["root", "tip"],
    )
    term.init_pose_cfg = NoiseToInitialPoseConfig(overall_noise_scale=0.0)
    term._soft_dof_pos_limits = torch.tensor([[-10.0, 10.0]])
    term._stepping = False
    term.num_envs, term.device = NUM_ENVS, "cpu"
    term.root_body_index, term.ref_body_index = 0, 1
    term._motion_root_body_index, term._motion_ref_body_index = 0, 1
    term.tracked_body_indexes = term._motion_tracked_body_indexes = torch.arange(2)
    term._joint_indexes_in_motion = torch.arange(1)
    for name in ("_root_pos_noise", "_root_rot_noise_rpy", "_root_vel_noise", "_root_ang_vel_noise_rpy"):
        setattr(term, name, torch.zeros(3))
    term.time_steps = torch.zeros(NUM_ENVS, dtype=torch.long)
    term.motion_ids = torch.zeros(NUM_ENVS, dtype=torch.long)
    body_pos = torch.zeros(frames, 2, 3)
    body_pos[:, 1, 0] = 1.0  # the reference body sits 1 m from the root along x
    quat = torch.tensor([0.0, 0.0, 0.0, 1.0]).repeat(frames, 2, 1)
    term.motion = SimpleNamespace(
        num_motions=len(starts),
        motion_start_idx=torch.tensor(starts),
        motion_end_idx=torch.tensor(ends),
        has_object=False,
        _joint_pos=torch.zeros(frames, 1),
        _joint_vel=torch.zeros(frames, 1),
        _body_pos_w=body_pos,
        _body_quat_w=quat,
        _body_lin_vel_w=torch.zeros(frames, 2, 3),
        _body_ang_vel_w=torch.zeros(frames, 2, 3),
    )
    simulator = SimpleNamespace(
        dof_pos=torch.zeros(NUM_ENVS, 1),
        dof_vel=torch.zeros(NUM_ENVS, 1),
        robot_root_states=torch.zeros(NUM_ENVS, 13),
        rigid_body_pos_w=torch.zeros(NUM_ENVS, 2, 3),
        rigid_body_quat_w=torch.tensor([0.0, 0.0, 0.0, 1.0]).repeat(NUM_ENVS, 2, 1),
        scene=SimpleNamespace(env_origins=torch.zeros(NUM_ENVS, 3)),
    )
    term._env = SimpleNamespace(
        simulator=simulator,
        is_evaluating=False,
        episode_length_buf=torch.zeros(NUM_ENVS, dtype=torch.long),
        log_dict={},
    )
    return term


def test_a_one_frame_clip_resets_onto_its_only_frame() -> None:
    term = _command([0, 5], [5, 6])  # clip 1 is the single frame 5
    torch.manual_seed(0)
    for _ in range(20):
        term.reset(torch.arange(NUM_ENVS))
        for env in range(NUM_ENVS):
            clip = int(term.motion_ids[env])
            start, end = int(term.motion.motion_start_idx[clip]), int(term.motion.motion_end_idx[clip])
            assert start <= int(term.time_steps[env]) <= max(start, end - 2)


def test_the_motion_side_anchor_follows_the_flag() -> None:
    term = _command([0], [4])
    term.reset(torch.arange(NUM_ENVS))
    # Episode start: the robot side is anchored at its root (at the origin), as is the motion side by default.
    torch.testing.assert_close(term.body_pos_relative_w[:, 1], torch.tensor([[1.0, 0.0, 0.0]] * NUM_ENVS))
    term.motion_root_anchor_on_episode_start = False
    term.update_relative_body_targets()
    # Anchored at the reference body (x = 1) instead, the reference body lands on the robot's root.
    torch.testing.assert_close(term.body_pos_relative_w[:, 1], torch.zeros(NUM_ENVS, 3))


def test_resets_refresh_the_targets_unless_turned_off() -> None:
    term = _command([0], [4])
    refreshed: list[bool] = []
    term.update_relative_body_targets = lambda: refreshed.append(True)
    term.reset(torch.arange(NUM_ENVS))
    assert refreshed == [True]
    term.refresh_targets_on_reset = False
    term.reset(torch.arange(NUM_ENVS))
    assert refreshed == [True]


class _HookedCommand(MotionCommand):
    """Holds the first environment's frame and records the end-of-step hook."""

    calls: list[str]

    def _advance_time_steps(self, advance_mask: torch.Tensor) -> None:
        self.calls.append("advance")
        super()._advance_time_steps(advance_mask & (torch.arange(advance_mask.numel()) > 0))

    def _post_step(self) -> None:
        self.calls.append("post")


def test_step_advances_through_the_hook_and_ends_with_the_post_step_hook() -> None:
    term = _command([0], [4])
    term.__class__ = _HookedCommand
    term.calls = []
    term.update_metrics = lambda: term.metrics.clear()
    term.metrics = {}
    term.update_relative_body_targets = lambda: term.calls.append("targets")
    term.step()
    assert term.calls == ["advance", "targets", "post"]
    assert term.time_steps.tolist() == [0, 1]


def _write_motion(path: Path, frames: int) -> None:
    np.savez(
        path,
        fps=np.array(50.0),
        joint_pos=np.zeros((frames, 8), dtype=np.float32),
        joint_vel=np.zeros((frames, 7), dtype=np.float32),
        body_pos_w=np.zeros((frames, 1, 3), dtype=np.float32),
        body_quat_w=np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (frames, 1, 1)),
        body_lin_vel_w=np.zeros((frames, 1, 3), dtype=np.float32),
        body_ang_vel_w=np.zeros((frames, 1, 3), dtype=np.float32),
        body_names=np.array(["pelvis"]),
        joint_names=np.array(["joint"]),
    )


class _RecordingLoader(MotionLoader):
    def _post_load(self, data: Any, motion_file: str, device: str) -> None:
        self.post_loaded = (Path(motion_file).name, sorted(data.files), self._joint_pos.shape)


class _RecordingMultiLoader(MultiMotionLoader):
    def _load_clip(
        self, motion_file: str, robot_body_names: list[str], robot_joint_names: list[str], device: str
    ) -> MotionLoader:
        return _RecordingLoader(motion_file, robot_body_names, robot_joint_names, device=device)

    def _post_load(self, loaders: Any) -> None:
        self.clip_files = [loader.post_loaded[0] for loader in loaders]


def test_loaders_call_their_post_load_hooks(tmp_path: Path) -> None:
    _write_motion(tmp_path / "a.npz", 3)
    _write_motion(tmp_path / "b.npz", 2)
    single = _RecordingLoader(str(tmp_path / "a.npz"), ["pelvis"], ["joint"])
    assert single.post_loaded[0] == "a.npz" and single.post_loaded[2] == (3, 1)
    assert "body_quat_w" in single.post_loaded[1]
    multi = _RecordingMultiLoader(str(tmp_path), ["pelvis"], ["joint"])
    assert multi.clip_files == ["a.npz", "b.npz"]
    assert multi.time_step_total == 5 and multi.motion_end_idx.tolist() == [3, 5]


def test_concat_motion_frames_matches_torch_cat_and_releases_sources() -> None:
    parts = [torch.randn(3, 2, 3), torch.randn(1, 2, 3), torch.randn(4, 2, 3)]
    loaders = [SimpleNamespace(_body_pos_w=part.clone()) for part in parts]

    out = concat_motion_frames(loaders, "_body_pos_w", 8)

    assert torch.equal(out, torch.cat(parts, dim=0))
    assert out.is_contiguous()
    assert all(not hasattr(loader, "_body_pos_w") for loader in loaders)
