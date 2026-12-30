"""``MotionCommand`` and motion-loader hooks: the one-frame-clip reset, the motion-side anchor, the step and reset
seams, ``concat_frames`` and ``MultiMotionLoader.from_files`` (no sim)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from holosoma.config_types.command import NoiseToInitialPoseConfig
from holosoma.managers.command.terms.wbt import MotionCommand, MultiMotionLoader, concat_frames

pytestmark = pytest.mark.no_sim

NUM_ENVS = 2


def _command(starts: list[int], ends: list[int]) -> Any:
    """A ``MotionCommand`` over clips ``[starts[i], ends[i])`` of a two-body motion, its reset state set by hand."""
    frames = ends[-1]
    term: Any = MotionCommand.__new__(MotionCommand)
    term.motion_cfg = SimpleNamespace(
        use_adaptive_timesteps_sampler=False,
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
        term.on_episode_start(torch.arange(NUM_ENVS))
        for env in range(NUM_ENVS):
            clip = int(term.motion_ids[env])
            start, end = int(term.motion.motion_start_idx[clip]), int(term.motion.motion_end_idx[clip])
            assert start <= int(term.time_steps[env]) <= max(start, end - 2)


def test_the_motion_side_anchor_goes_through_the_hook() -> None:
    term = _command([0], [4])
    term.on_episode_start(torch.arange(NUM_ENVS))
    # Episode start: the robot side is anchored at its root (at the origin), as is the motion side by default.
    torch.testing.assert_close(term.body_pos_relative_w[:, 1], torch.tensor([[1.0, 0.0, 0.0]] * NUM_ENVS))
    term._motion_anchor = lambda _: (term.ref_pos_w, term.ref_quat_w)
    term.update_relative_body_targets()
    # Anchored at the reference body (x = 1) instead, the reference body lands on the robot's root.
    torch.testing.assert_close(term.body_pos_relative_w[:, 1], torch.zeros(NUM_ENVS, 3))


def test_resets_refresh_the_targets_through_the_hook() -> None:
    term = _command([0], [4])
    refreshed: list[bool] = []
    term.update_relative_body_targets = lambda: refreshed.append(True)
    term.on_episode_start(torch.arange(NUM_ENVS))
    assert refreshed == [True]
    term._refresh_targets_on_reset = lambda: None
    term.on_episode_start(torch.arange(NUM_ENVS))
    assert refreshed == [True]


class _HookedCommand(MotionCommand):
    """Holds the first environment's frame."""

    def _advance_time_steps(self, advance_mask: torch.Tensor) -> None:
        super()._advance_time_steps(advance_mask & (torch.arange(advance_mask.numel()) > 0))


def test_step_advances_through_the_hook() -> None:
    term = _command([0], [4])
    term.__class__ = _HookedCommand
    term.update_metrics = lambda: term.metrics.clear()
    term.metrics = {}
    term.update_relative_body_targets = lambda: None
    term.step()
    assert term.time_steps.tolist() == [0, 1]


def _write_motion(path: Path, frames: int, *, joint: str = "joint") -> None:
    np.savez(
        path,
        fps=np.array(50.0),
        joint_pos=np.arange(frames * 8, dtype=np.float32).reshape(frames, 8),
        joint_vel=np.zeros((frames, 7), dtype=np.float32),
        body_pos_w=np.zeros((frames, 1, 3), dtype=np.float32),
        body_quat_w=np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (frames, 1, 1)),
        body_lin_vel_w=np.zeros((frames, 1, 3), dtype=np.float32),
        body_ang_vel_w=np.zeros((frames, 1, 3), dtype=np.float32),
        body_names=np.array(["pelvis"]),
        joint_names=np.array([joint]),
    )


def test_concat_frames_matches_torch_cat() -> None:
    parts = [torch.randn(3, 2, 3), torch.randn(1, 2, 3), torch.randn(4, 2, 3)]
    assert torch.equal(concat_frames(iter(parts), 8), torch.cat(parts, dim=0))
    with pytest.raises(ValueError, match="torch.float64"):
        concat_frames([parts[0], parts[1].double()], 4)


def test_from_files_loads_the_files_in_order_and_raises_on_a_bad_one(tmp_path: Path) -> None:
    _write_motion(tmp_path / "a.npz", 3)
    _write_motion(tmp_path / "b.npz", 2)
    _write_motion(tmp_path / "other_joint.npz", 2, joint="other")
    files = [str(tmp_path / name) for name in ("b.npz", "a.npz", "b.npz")]
    loader = MultiMotionLoader.from_files(files, ["pelvis"], ["joint"])
    assert loader.motion_end_idx.tolist() == [2, 5, 7]
    torch.testing.assert_close(loader.joint_pos[:, 0], torch.tensor([7.0, 15.0, 7.0, 15.0, 23.0, 7.0, 15.0]))
    # A directory load skips the file it cannot load; from_files raises.
    assert MultiMotionLoader(str(tmp_path), ["pelvis"], ["joint"]).motion_end_idx.tolist() == [3, 5]
    with pytest.raises(ValueError, match="cannot load"):
        MultiMotionLoader.from_files([*files, str(tmp_path / "other_joint.npz")], ["pelvis"], ["joint"])
    for motion_dir, motion_files in ((str(tmp_path), files), (None, None)):
        with pytest.raises(ValueError, match="exactly one"):
            MultiMotionLoader(motion_dir, ["pelvis"], ["joint"], motion_files=motion_files)
