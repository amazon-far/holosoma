from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import torch

from holosoma_tracker.command.base import TrackerMotionCommandBase
from holosoma_tracker.command.loader import TrackerMotionLoader, TrackerMultiMotionLoader, _concat_motion_frames
from holosoma_tracker.terms.termination import motion_ends_per_clip

pytestmark = pytest.mark.no_sim


def _write_motion(
    path: Path,
    joint_positions: list[float],
    *,
    fps: float = 10.0,
    motion_ends: list[bool] | None = None,
    motion_idxs: list[int] | None = None,
) -> None:
    num_frames = len(joint_positions)
    joint_pos = np.zeros((num_frames, 8), dtype=np.float32)
    joint_pos[:, 7] = joint_positions
    joint_vel = np.zeros((num_frames, 7), dtype=np.float32)
    body_pos_w = np.zeros((num_frames, 1, 3), dtype=np.float32)
    body_pos_w[:, 0, 0] = joint_positions
    body_quat_w = np.zeros((num_frames, 1, 4), dtype=np.float32)
    body_quat_w[:, 0, 0] = 1.0
    arrays: dict[str, Any] = {
        "fps": fps,
        "joint_pos": joint_pos,
        "joint_vel": joint_vel,
        "body_pos_w": body_pos_w,
        "body_quat_w": body_quat_w,
        "body_lin_vel_w": np.zeros_like(body_pos_w),
        "body_ang_vel_w": np.zeros_like(body_pos_w),
        "body_names": np.array(["pelvis"]),
        "joint_names": np.array(["joint"]),
    }
    if motion_ends is not None:
        arrays["motion_ends"] = np.asarray(motion_ends)
    if motion_idxs is not None:
        arrays["motion_idxs"] = np.asarray(motion_idxs)
    np.savez(path, **arrays)


def _load(path: Path, *, recompute: bool = False) -> TrackerMotionLoader:
    return TrackerMotionLoader(
        str(path),
        robot_body_names=["pelvis"],
        robot_joint_names=["joint"],
        recompute_velocities_from_positions=recompute,
    )


def test_motion_loader_validates_boundary_metadata(tmp_path: Path) -> None:
    motion_file = tmp_path / "bad_ends.npz"
    _write_motion(motion_file, [0.0, 1.0], motion_ends=[True, False])

    with pytest.raises(ValueError, match="mark the final frame"):
        _load(motion_file)


def test_motion_loader_rejects_source_id_changes_inside_a_clip(tmp_path: Path) -> None:
    motion_file = tmp_path / "bad_ids.npz"
    _write_motion(
        motion_file,
        [0.0, 1.0, 2.0],
        motion_ends=[False, False, True],
        motion_idxs=[0, 1, 1],
    )

    with pytest.raises(ValueError, match="change only after"):
        _load(motion_file)


def test_velocity_recomputation_stays_within_source_clips(tmp_path: Path) -> None:
    motion_file = tmp_path / "combined_motion.npz"
    _write_motion(
        motion_file,
        [0.0, 1.0, 100.0, 101.0, 999.0],
        motion_ends=[False, True, False, True, True],
        motion_idxs=[0, 0, 1, 1, 2],
    )

    loader = _load(motion_file, recompute=True)

    torch.testing.assert_close(loader._joint_vel[:, 0], torch.tensor([10.0, 10.0, 10.0, 10.0, 0.0]))
    torch.testing.assert_close(loader._body_lin_vel_w[:, 0, 0], torch.tensor([10.0, 10.0, 10.0, 10.0, 0.0]))
    assert torch.count_nonzero(loader._body_ang_vel_w) == 0
    assert loader.motion_ends.tolist() == [False, True, False, True, True]
    assert loader.motion_idxs.tolist() == [0, 0, 1, 1, 2]
    assert loader.motion_filenames == ["combined_motion"]


def test_velocity_recomputation_returns_the_reference_angular_velocity(tmp_path: Path) -> None:
    # A constant 2 rad/s yaw spin. quat_to_angle_axis already returns the rotation vector, so scaling it
    # by the angle again gave angle^2 * fps (0.08 rad/s here).
    motion_file = tmp_path / "spin.npz"
    _write_motion(motion_file, [0.0] * 6, fps=50.0)
    arrays = dict(np.load(motion_file))
    yaw = 2.0 * np.arange(6) / 50.0
    arrays["body_quat_w"][:, 0, 0] = np.cos(yaw / 2.0)
    arrays["body_quat_w"][:, 0, 3] = np.sin(yaw / 2.0)
    np.savez(motion_file, **arrays)

    loader = _load(motion_file, recompute=True)

    expected = torch.zeros(6, 3)
    expected[:, 2] = 2.0
    torch.testing.assert_close(loader._body_ang_vel_w[:, 0], expected, rtol=1e-4, atol=1e-4)


def test_multi_motion_loader_rejects_mixed_frame_rates(tmp_path: Path) -> None:
    _write_motion(tmp_path / "a.npz", [0.0, 1.0], fps=30.0)
    _write_motion(tmp_path / "b.npz", [0.0, 1.0], fps=60.0)

    with pytest.raises(ValueError, match="same fps"):
        TrackerMultiMotionLoader(str(tmp_path), ["pelvis"], ["joint"])


def test_multi_motion_loader_from_files_keeps_order_and_repeats(tmp_path: Path) -> None:
    _write_motion(tmp_path / "a.npz", [0.0, 1.0])
    _write_motion(tmp_path / "b.npz", [5.0, 6.0, 7.0])
    files = [str(tmp_path / "b.npz"), str(tmp_path / "a.npz"), str(tmp_path / "b.npz")]

    loader = TrackerMultiMotionLoader.from_files(files, ["pelvis"], ["joint"])

    assert loader.num_motions == 3
    assert loader.motion_filenames == ["b", "a", "b"]
    assert loader.motion_start_idx.tolist() == [0, 3, 5]
    assert loader.motion_end_idx.tolist() == [3, 5, 8]
    assert loader.motion_idxs.tolist() == [0, 0, 0, 1, 1, 2, 2, 2]
    torch.testing.assert_close(loader._body_pos_w[:, 0, 0], torch.tensor([5.0, 6.0, 7.0, 0.0, 1.0, 5.0, 6.0, 7.0]))


def test_multi_motion_loader_from_files_raises_on_an_unloadable_file(tmp_path: Path) -> None:
    _write_motion(tmp_path / "a.npz", [0.0, 1.0], motion_ends=[True, False])

    with pytest.raises(ValueError, match="cannot load"):
        TrackerMultiMotionLoader.from_files([str(tmp_path / "a.npz")], ["pelvis"], ["joint"])


def test_motion_command_properties_respect_raw_body_order() -> None:
    command = cast("Any", TrackerMotionCommandBase.__new__(TrackerMotionCommandBase))
    command.time_steps = torch.tensor([0])
    command._motion_root_body_index = 1
    command._motion_ref_body_index = 0
    command.motion = SimpleNamespace(
        _body_pos_w=torch.tensor([[[10.0, 0.0, 0.0], [20.0, 0.0, 0.0]]]),
        _body_quat_w=torch.tensor([[[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 0.0]]]),
        _body_lin_vel_w=torch.tensor([[[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]]),
        _body_ang_vel_w=torch.tensor([[[3.0, 0.0, 0.0], [4.0, 0.0, 0.0]]]),
    )
    command._env = SimpleNamespace(
        simulator=SimpleNamespace(scene=SimpleNamespace(env_origins=torch.tensor([[100.0, 0.0, 0.0]])))
    )

    torch.testing.assert_close(command.ref_pos_w, torch.tensor([[110.0, 0.0, 0.0]]))
    torch.testing.assert_close(command.root_pos_w, torch.tensor([[120.0, 0.0, 0.0]]))
    torch.testing.assert_close(command.ref_lin_vel_w, torch.tensor([[1.0, 0.0, 0.0]]))
    torch.testing.assert_close(command.root_ang_vel_w, torch.tensor([[4.0, 0.0, 0.0]]))


def _command_with_terms(terms: dict[str, Any]) -> Any:
    command = cast("Any", TrackerMotionCommandBase.__new__(TrackerMotionCommandBase))
    command._env = SimpleNamespace(termination_manager=SimpleNamespace(cfg=SimpleNamespace(terms=terms)))
    return command


def test_motion_end_termination_is_detected_from_the_termination_config() -> None:
    func = "holosoma_tracker.terms.termination:motion_ends_per_clip"
    assert _command_with_terms({"motion_end": SimpleNamespace(func=func)})._motion_end_terminates
    assert _command_with_terms({"motion_end": SimpleNamespace(func=motion_ends_per_clip)})._motion_end_terminates
    for other in (
        "holosoma.managers.termination.terms.wbt:motion_ends",
        "holosoma_tracker.terms.termination:motion_clip_ends",
    ):
        assert not _command_with_terms({"motion_end": SimpleNamespace(func=other)})._motion_end_terminates
    assert not _command_with_terms({})._motion_end_terminates


def _ends_env(time_steps: list[int], motion_ids: list[int], motion: SimpleNamespace) -> SimpleNamespace:
    command = SimpleNamespace(time_steps=torch.tensor(time_steps), motion_ids=torch.tensor(motion_ids), motion=motion)
    return SimpleNamespace(command_manager=SimpleNamespace(get_state=lambda _name: command))


def test_motion_ends_per_clip_times_out_at_each_clip_end_and_each_source_clip_end() -> None:
    clip_ends = torch.zeros(20, dtype=torch.bool)
    clip_ends[[9, 19]] = True
    per_clip = SimpleNamespace(motion_end_idx=torch.tensor([10, 20]), motion_ends=clip_ends)
    assert motion_ends_per_clip(_ends_env([8, 9, 18, 19], [0, 0, 1, 1], per_clip)).tolist() == [
        False,
        True,
        False,
        True,
    ]

    source_ends = torch.zeros(10, dtype=torch.bool)
    source_ends[[4, 9]] = True
    combined = SimpleNamespace(motion_end_idx=torch.tensor([10]), motion_ends=source_ends)
    assert motion_ends_per_clip(_ends_env([3, 4, 8, 9], [0, 0, 0, 0], combined)).tolist() == [False, True, False, True]


def test_reference_height_buffer_survives_inference_rollout_then_normal_reset() -> None:
    command = cast("Any", TrackerMotionCommandBase.__new__(TrackerMotionCommandBase))
    command.time_steps = torch.tensor([0, 1])
    command._motion_root_body_index = 0
    command.motion = SimpleNamespace(
        _body_pos_w=torch.tensor(
            [
                [[0.0, 0.0, 0.2]],
                [[0.0, 0.0, 0.4]],
            ]
        )
    )
    command.running_ref_root_height = torch.tensor([1.0, 1.0])

    with torch.inference_mode():
        command._update_running_ref_root_height()

    assert not torch.is_inference(command.running_ref_root_height)
    torch.testing.assert_close(command.running_ref_root_height, torch.tensor([0.92, 0.94]))

    command.running_ref_root_height[torch.tensor([0])] = 0.5
    torch.testing.assert_close(command.running_ref_root_height, torch.tensor([0.5, 0.94]))


_MOTION_TENSOR_ATTRS = ("_joint_pos", "_joint_vel", "_body_pos_w", "_body_quat_w", "_body_lin_vel_w", "_body_ang_vel_w")


def _write_random_motion(path: Path, num_frames: int, *, seed: int, fps: float = 10.0) -> None:
    rng = np.random.default_rng(seed)
    np.savez(
        path,
        fps=fps,
        joint_pos=rng.standard_normal((num_frames, 7 + 3)).astype(np.float32),
        joint_vel=rng.standard_normal((num_frames, 6 + 3)).astype(np.float32),
        body_pos_w=rng.standard_normal((num_frames, 2, 3)).astype(np.float32),
        body_quat_w=rng.standard_normal((num_frames, 2, 4)).astype(np.float32),
        body_lin_vel_w=rng.standard_normal((num_frames, 2, 3)).astype(np.float32),
        body_ang_vel_w=rng.standard_normal((num_frames, 2, 3)).astype(np.float32),
        body_names=np.array(["pelvis", "torso"]),
        joint_names=np.array(["j0", "j1", "j2"]),
    )


def test_multi_motion_loader_threaded_load_matches_serial_and_torch_cat(tmp_path: Path) -> None:
    lengths = [3, 5, 2, 4]
    for index, num_frames in enumerate(lengths):
        _write_random_motion(tmp_path / f"m{index}.npz", num_frames, seed=index)
    np.savez(tmp_path / "bad.npz", fps=10.0)  # missing keys -> skipped, must not disturb ordering
    body_names = ["torso", "pelvis"]
    joint_names = ["j2", "j0", "j1"]

    reference = [TrackerMotionLoader(str(tmp_path / f"m{index}.npz"), body_names, joint_names) for index in range(4)]
    # Each clip is normalized to the requested robot order before the concatenation.
    expected = {
        attr: torch.cat([getattr(ld, attr.removeprefix("_")) for ld in reference], dim=0)
        for attr in _MOTION_TENSOR_ATTRS
    }

    loaders = {}
    for workers in (1, 4):
        loaders[workers] = TrackerMultiMotionLoader(str(tmp_path), body_names, joint_names, load_workers=workers)

    for loader in loaders.values():
        assert loader.motion_filenames == ["m0", "m1", "m2", "m3"]
        assert loader.motion_start_idx.tolist() == [0, 3, 8, 10]
        assert loader.motion_end_idx.tolist() == [3, 8, 10, 14]
        assert loader.motion_idxs.tolist() == [0] * 3 + [1] * 5 + [2] * 2 + [3] * 4
        assert loader.motion_ends.tolist() == [False, False, True] + [False] * 4 + [True] + [False, True] + [
            False
        ] * 3 + [True]
        assert loader._joint_indexes.tolist() == [0, 1, 2]
        assert loader._body_indexes.tolist() == [0, 1]
        for attr in _MOTION_TENSOR_ATTRS:
            assert torch.equal(getattr(loader, attr), expected[attr]), attr


def test_concat_motion_frames_matches_torch_cat_and_releases_sources() -> None:
    parts = [torch.randn(3, 2, 3), torch.randn(1, 2, 3), torch.randn(4, 2, 3)]
    loaders = [SimpleNamespace(_body_pos_w=part.clone()) for part in parts]

    out = _concat_motion_frames(loaders, "_body_pos_w", 8)

    assert torch.equal(out, torch.cat(parts, dim=0))
    assert out.is_contiguous()
    assert all(not hasattr(loader, "_body_pos_w") for loader in loaders)
    with pytest.raises(RuntimeError, match="Sizes of tensors must match"):
        _concat_motion_frames(
            [SimpleNamespace(x=torch.zeros(2, 2, 3)), SimpleNamespace(x=torch.zeros(2, 1, 3))], "x", 4
        )


_GATHER_PROPERTIES = (
    "body_pos_w",
    "body_quat_w",
    "body_lin_vel_w",
    "body_ang_vel_w",
    "ref_pos_w",
    "ref_quat_w",
    "ref_lin_vel_w",
    "ref_ang_vel_w",
    "root_pos_w",
    "root_quat_w",
    "root_lin_vel_w",
    "root_ang_vel_w",
)


def _make_gather_command(num_envs: int = 4, num_frames: int = 12, num_bodies: int = 5) -> Any:
    torch.manual_seed(0)
    command = cast("Any", TrackerMotionCommandBase.__new__(TrackerMotionCommandBase))
    command.time_steps = torch.tensor([0, 3, 8, 3])
    command._motion_tracked_body_indexes = torch.tensor([4, 0, 2])
    command._motion_root_body_index = 1
    command._motion_ref_body_index = 3
    command.motion = SimpleNamespace(
        _body_pos_w=torch.randn(num_frames, num_bodies, 3),
        _body_quat_w=torch.randn(num_frames, num_bodies, 4),
        _body_lin_vel_w=torch.randn(num_frames, num_bodies, 3),
        _body_ang_vel_w=torch.randn(num_frames, num_bodies, 3),
    )
    command._env = SimpleNamespace(
        simulator=SimpleNamespace(scene=SimpleNamespace(env_origins=torch.randn(num_envs, 3)))
    )
    return command


def _uncached_gathers(command: Any) -> dict[str, torch.Tensor]:
    """The pre-cache property expressions: full-frame gather, then slice to tracked bodies."""
    motion, ts, tracked = command.motion, command.time_steps, command._motion_tracked_body_indexes
    ref, root = command._motion_ref_body_index, command._motion_root_body_index
    origins = command._env.simulator.scene.env_origins
    return {
        "body_pos_w": motion._body_pos_w[ts][:, tracked] + origins[:, None, :],
        "body_quat_w": motion._body_quat_w[ts][:, tracked],
        "body_lin_vel_w": motion._body_lin_vel_w[ts][:, tracked],
        "body_ang_vel_w": motion._body_ang_vel_w[ts][:, tracked],
        "ref_pos_w": motion._body_pos_w[ts, ref] + origins,
        "ref_quat_w": motion._body_quat_w[ts, ref],
        "ref_lin_vel_w": motion._body_lin_vel_w[ts, ref],
        "ref_ang_vel_w": motion._body_ang_vel_w[ts, ref],
        "root_pos_w": motion._body_pos_w[ts, root] + origins,
        "root_quat_w": motion._body_quat_w[ts, root],
        "root_lin_vel_w": motion._body_lin_vel_w[ts, root],
        "root_ang_vel_w": motion._body_ang_vel_w[ts, root],
    }


def _assert_fresh_and_identical(command: Any, previous: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    expected = _uncached_gathers(command)
    current = {}
    for name in _GATHER_PROPERTIES:
        value = getattr(command, name)
        assert value is not previous[name], f"{name} served a stale cache entry"
        assert torch.equal(value, expected[name]), name
        current[name] = value
    return current


def test_motion_command_cached_gathers_are_bit_identical_and_reused() -> None:
    command = _make_gather_command()
    expected = _uncached_gathers(command)

    for name in _GATHER_PROPERTIES:
        value = getattr(command, name)
        assert torch.equal(value, expected[name]), name
        assert value.dtype == expected[name].dtype and value.shape == expected[name].shape
        assert getattr(command, name) is value, f"{name} was recomputed although nothing changed"


def test_motion_command_cached_gathers_invalidate_on_every_mutation_path() -> None:
    command = _make_gather_command()
    current = {name: getattr(command, name) for name in _GATHER_PROPERTIES}

    command.time_steps[1] = 7  # reset(): time_steps[env_ids] = ...
    current = _assert_fresh_and_identical(command, current)

    command.time_steps += 1  # step(): time_steps += advance_mask
    current = _assert_fresh_and_identical(command, current)

    command.motion._body_pos_w[0] += 1.0  # in-place edit of motion storage, as a load-time augmentation does
    command.motion._body_quat_w.mul_(2.0)
    command.motion._body_lin_vel_w.zero_()
    command.motion._body_ang_vel_w.fill_(0.5)
    current = _assert_fresh_and_identical(command, current)

    command.motion = SimpleNamespace(  # physical pool reload swaps the loader object
        _body_pos_w=torch.randn(12, 5, 3),
        _body_quat_w=torch.randn(12, 5, 4),
        _body_lin_vel_w=torch.randn(12, 5, 3),
        _body_ang_vel_w=torch.randn(12, 5, 3),
    )
    current = _assert_fresh_and_identical(command, current)

    command._motion_tracked_body_indexes = torch.tensor([1, 2])  # _refresh_holosoma_motion_caches
    command._motion_ref_body_index = 0
    command._motion_root_body_index = 4
    current = _assert_fresh_and_identical(command, current)
    assert command.body_pos_w.shape == (4, 2, 3)

    command.time_steps = torch.tensor([1, 2, 3, 4])  # init_buffers() allocates a new buffer
    current = _assert_fresh_and_identical(command, current)

    command._env.simulator.scene.env_origins[:] = 0.0  # only the origin-shifted positions depend on it
    expected = _uncached_gathers(command)
    for name in _GATHER_PROPERTIES:
        value = getattr(command, name)
        assert torch.equal(value, expected[name]), name
        assert (value is current[name]) == (not name.endswith("_pos_w")), name


def test_motion_command_cached_gathers_under_inference_mode() -> None:
    command = _make_gather_command()
    with torch.inference_mode():
        first = command.body_pos_w
        assert torch.is_inference(first)
        assert command.body_pos_w is first
        command.time_steps[0] = 5
        assert torch.equal(command.body_pos_w, _uncached_gathers(command)["body_pos_w"])
    assert torch.equal(command.ref_quat_w, _uncached_gathers(command)["ref_quat_w"])

    # An inference-tensor time_steps cannot report versions, so the cache is bypassed rather than trusted.
    with torch.inference_mode():
        command.time_steps = torch.tensor([1, 2, 3, 4])
    first = command.body_quat_w
    assert first is not command.body_quat_w
    assert torch.equal(first, _uncached_gathers(command)["body_quat_w"])
