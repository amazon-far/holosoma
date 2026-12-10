"""Holosoma trackers on the native engine: the tracker contract, joint order, the host-side reference runner and,
for Holosoma-Global, the world root pose."""

from __future__ import annotations

import os
import runpy
import signal
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import holosoma_inference as inference
from holosoma_inference.inputs.api.commands import StateCommand
from holosoma_inference.tracking.tests.helpers import (
    ROBOT_DOF_NAMES,
    make_clip,
    release_contract,
    robot_state,
    write_tracker_onnx,
)

START = 3
FRAMES = 16


@pytest.fixture
def contract():
    return release_contract("local")


@pytest.fixture
def checkpoint(tmp_path, contract):
    path = tmp_path / "holosoma_local_stub.onnx"
    write_tracker_onnx(path, contract.to_metadata(), contract.observation_dim)
    return str(path)


def _config(checkpoint, clip_path, preset="g1-29dof-holosoma-local", **task):
    config = inference.get_config(preset)
    task = replace(
        config.task,
        model_path=checkpoint,
        ref_motion_path=str(clip_path),
        motion_start_timestep=START,
        init_ramp_steps=5,
        skip_stiff_prompt=True,
        **task,
    )
    return replace(config, task=task, secondary=None)


class _Interface:
    kp_level = kd_level = 1.0

    def __init__(self):
        self.state = None
        self.sent = []

    def get_low_state(self):
        return self.state

    def send_low_command(self, cmd_q, cmd_dq, cmd_tau, dof_pos_latest=None, kp_override=None, kd_override=None):
        self.sent.append((np.array(cmd_q, copy=True), np.array(kp_override), np.array(kd_override)))


class _Inputs:
    def poll_velocity(self):
        return None

    def poll_commands(self):
        return []

    def zero(self):
        pass


def _runner(config, root=None):
    from holosoma_inference.policies.tracker import NativeTrackerRunner

    interface, inputs = _Interface(), _Inputs()
    runner = NativeTrackerRunner(
        config, interface=interface, velocity_input=inputs, command_provider=inputs, root_pose_source=root
    )
    return runner, interface


def test_contract_joints_and_gains_are_matched_to_the_robot_by_name(checkpoint, contract):
    policy = inference.Policy.from_live_model(checkpoint)
    assert tuple(policy.dof_names) == ROBOT_DOF_NAMES
    order = [contract.dof_names.index(name) for name in ROBOT_DOF_NAMES]
    np.testing.assert_array_equal(policy.joint_kp, np.asarray(contract.kp)[order])
    np.testing.assert_array_equal(policy.joint_kd, np.asarray(contract.kd)[order])
    assert policy.tracker_contract["kind"] == "local"
    assert policy.tracker_contract["observation_dim"] == contract.observation_dim


def test_runner_plays_the_clip_through_the_stiff_hold_init_start_stop_and_restart(
    request, tmp_path, checkpoint, contract
):
    clip = make_clip(FRAMES, walking=False)
    np.savez(tmp_path / "clip.npz", **clip)
    config = _config(checkpoint, tmp_path / "clip.npz")
    runner, interface = _runner(config)
    request.addfinalizer(runner.close)
    script = {1: StateCommand.INIT, 9: StateCommand.START, 11: StateCommand.START, 12: StateCommand.STOP}
    script[14] = StateCommand.START
    script[16] = StateCommand.START_MOTION_CLIP
    rng = np.random.default_rng(3)
    frames = []
    for tick in range(40):
        interface.state = robot_state(rng, pos=np.array([0.0, 0.0, 0.78]))
        if tick in script:
            runner._dispatch_command(script[tick])
        frames.append(runner.frame)
        runner.policy_action()
    assert frames[:9] == [START] * 9, "the clip waits through the hold and the init ramp"
    assert frames[9:13] == [START, START + 1, START + 2, START], "a repeated start keeps the clip playing"
    assert frames[14:18] == [START, START + 1, START, START + 1]
    assert frames[-1] == FRAMES - 1  # the absorbing final frame
    observation = runner.native.last_observation
    reference = 9 * 93  # the reference joint positions follow the 9-frame proprioceptive history
    robot_index = [ROBOT_DOF_NAMES.index(name) for name in contract.dof_names]
    np.testing.assert_array_equal(
        observation[reference : reference + 29], clip["joint_pos"][FRAMES - 1, 7:].astype(np.float32)[robot_index]
    )


def test_runner_rejects_checkpoints_without_a_contract(tmp_path, checkpoint):
    np.savez(tmp_path / "clip.npz", **make_clip(FRAMES, walking=False))
    generator = Path(__file__).parents[1] / "holosoma_cpp/tests/gen_live_stub_models.py"
    uncontracted = tmp_path / "experiment_config.onnx"
    runpy.run_path(str(generator))["_write_model"](uncontracted, history=9, lookahead_layout="flat_0p2s")
    with pytest.raises(Exception, match="robot.dof_names|tracker contract"):
        _runner(_config(str(uncontracted), tmp_path / "clip.npz"))
    with pytest.raises(ValueError, match="motion_end_timestep"):
        _runner(_config(checkpoint, tmp_path / "clip.npz", motion_end_timestep=5))


class _Scripted(_Inputs):
    """Operator commands by loop tick; a callable at a tick runs there instead (a signal, a broken state)."""

    def __init__(self, script):
        self.script = script
        self.tick = 0

    def poll_commands(self):
        action = self.script.get(self.tick)
        self.tick += 1
        if callable(action):
            action()
            return []
        return [action] if action is not None else []


def _run_until(tmp_path, checkpoint, end):
    """Run the tracker's own loop: start at tick 1, ``end`` at tick 5. Returns the commands sent and the outcome."""
    from holosoma_inference.policies.tracker import NativeTrackerRunner

    np.savez(tmp_path / "clip.npz", **make_clip(FRAMES, walking=False))
    interface = _Interface()
    interface.state = robot_state(np.random.default_rng(4), pos=np.array([0.0, 0.0, 0.78]))
    inputs = _Scripted({1: StateCommand.START, 5: end(interface)})
    runner = NativeTrackerRunner(
        _config(checkpoint, tmp_path / "clip.npz"), interface=interface, velocity_input=inputs, command_provider=inputs
    )
    try:
        runner.run()
        outcome = "returned"
    except SystemExit as exc:
        outcome = f"exit {exc.code}"
    except Exception as exc:
        outcome = type(exc).__name__
    return interface.sent, outcome


def _assert_exit_damping(sent, kd=5.0):
    zero_kp = [i for i, command in enumerate(sent) if not command[1].any()]
    assert zero_kp == list(range(len(sent) - 25, len(sent))), (
        "the last 25 commands (0.5 s at 50 Hz), and only they, damp"
    )
    assert sent[-26][1].any(), "the tracker was commanding before the exit"
    for q, _kp, damping in sent[-25:]:
        np.testing.assert_array_equal(damping, np.full(29, kd))
        assert np.isfinite(q).all()


@pytest.mark.parametrize(
    ("name", "end", "outcome"),
    [
        ("kill command", lambda _interface: StateCommand.KILL, "exit 0"),
        ("exception", lambda interface: lambda: setattr(interface, "state", interface.state * np.nan), "ValueError"),
        ("SIGINT", lambda _interface: lambda: os.kill(os.getpid(), signal.SIGINT), "returned"),
        ("SIGTERM", lambda _interface: lambda: os.kill(os.getpid(), signal.SIGTERM), f"exit {128 + signal.SIGTERM}"),
    ],
)
def test_every_exit_path_holds_damping_before_the_runner_closes(tmp_path, checkpoint, name, end, outcome):
    before = signal.getsignal(signal.SIGTERM)
    if name == "SIGTERM" and before != signal.SIG_DFL:
        pytest.skip("the test process already handles SIGTERM")
    # Ctrl-C reaches the runner as KeyboardInterrupt, from Python's default SIGINT handler; a process started with
    # SIGINT ignored (a CI job, a background shell) has none, and the signal would be dropped.
    sigint = signal.signal(signal.SIGINT, signal.default_int_handler) if name == "SIGINT" else None
    try:
        sent, result = _run_until(tmp_path, checkpoint, end)
    finally:
        if sigint is not None:
            signal.signal(signal.SIGINT, sigint)
    assert result == outcome
    _assert_exit_damping(sent)
    assert signal.getsignal(signal.SIGTERM) == before, "the runner restores the SIGTERM handler"


class _FakeTime:
    """A wall clock and a simulation clock (ms, as the bridge's clock subscriber reports it) the test advances."""

    def __init__(self):
        self.wall = 100.0
        self.sim_ms = 0.0

    def monotonic(self):
        return self.wall

    def get_clock(self):
        return int(self.sim_ms)

    def advance(self, factor, dt=0.02):
        self.wall += dt
        self.sim_ms += dt * 1000.0 * factor


class _Log:
    def __init__(self):
        self.warnings = []

    def warning(self, message, *args):
        self.warnings.append(message.format(*args))


def _drive(check, fake, factor, seconds):
    for _ in range(round(seconds / 0.02)):
        fake.advance(factor)
        check.update(fake.get_clock())


def test_the_real_time_check_stays_quiet_at_real_time_and_without_a_simulation_clock():
    from holosoma_inference.policies.tracker import RealTimeCheck

    fake, log = _FakeTime(), _Log()
    check = RealTimeCheck(log, monotonic=fake.monotonic)
    _drive(check, fake, 1.0, 60.0)
    assert not log.warnings
    assert check.factor == pytest.approx(1.0, abs=0.05)
    robot = RealTimeCheck(log, monotonic=fake.monotonic)  # a robot: the clock never advances
    for _ in range(3000):
        fake.wall += 0.02
        robot.update(0)
    assert not log.warnings


def test_the_real_time_check_warns_after_two_slow_seconds_and_repeats_every_30_seconds():
    from holosoma_inference.policies.tracker import RealTimeCheck

    fake, log = _FakeTime(), _Log()
    check = RealTimeCheck(log, monotonic=fake.monotonic)
    _drive(check, fake, 0.5, 1.8)
    assert not log.warnings, "not before 2 s below 0.9x"
    _drive(check, fake, 0.5, 1.0)
    assert len(log.warnings) == 1
    assert "0.50x real time" in log.warnings[0] and "transport-decimation" in log.warnings[0]
    _drive(check, fake, 0.5, 29.0)
    assert len(log.warnings) == 1, "at most one warning per 30 s"
    _drive(check, fake, 0.5, 2.0)
    assert len(log.warnings) == 2, "and again while it persists"
    _drive(check, fake, 1.0, 10.0)
    assert len(log.warnings) == 2


def test_the_tracker_runner_checks_the_simulation_clock_it_is_given(request, tmp_path, checkpoint):
    from holosoma_inference.policies.tracker import NativeTrackerRunner

    np.savez(tmp_path / "clip.npz", **make_clip(FRAMES, walking=False))
    fake, log, interface, inputs = _FakeTime(), _Log(), _Interface(), _Inputs()
    interface.state = robot_state(np.random.default_rng(6), pos=np.array([0.0, 0.0, 0.78]))
    runner = NativeTrackerRunner(
        _config(checkpoint, tmp_path / "clip.npz"),
        interface=interface,
        velocity_input=inputs,
        command_provider=inputs,
        clock=fake,
    )
    request.addfinalizer(runner.close)
    runner.real_time.monotonic, runner.real_time.logger = fake.monotonic, log
    for _ in range(150):  # 3 s of wall clock at 0.5x real time
        fake.advance(0.5)
        runner.policy_action()
    assert len(log.warnings) == 1
    assert runner.real_time.factor == pytest.approx(0.5, abs=0.02)


# Holosoma-Global: a world root pose from task.root_source, and the contract's zero-filled history.
ROOT_POS = 9 * 96 + 10 * 29  # the 15 root-translation values of the 1501/1502-D layouts


class _Root:
    """A root source the test drives: the newest sample, its age and, for motion capture, its orientation."""

    def __init__(self, position=None, lin_vel=(0.2, -0.1, 0.0), age=0.0, quat_wxyz=None):
        self.position = position
        self.lin_vel = None if lin_vel is None else np.asarray(lin_vel, dtype=np.float64)
        self.age = age
        self.quat_wxyz = quat_wxyz
        self.closed = False

    def sample(self):
        from holosoma_inference.tracking.root_source import RootPose

        if self.position is None:
            return None
        quat = None if self.quat_wxyz is None else np.asarray(self.quat_wxyz, dtype=np.float64)
        return RootPose(np.asarray(self.position, dtype=np.float64), self.lin_vel, quat)

    def sample_age_s(self):
        return None if self.position is None else self.age

    def close(self):
        self.closed = True


def _global_runner(request, tmp_path, kind="global-pose-validity", root=None, models=1, **task):
    contract = release_contract(kind)
    path = tmp_path / f"{kind}.onnx"
    write_tracker_onnx(path, contract.to_metadata(), contract.observation_dim)
    np.savez(tmp_path / "clip.npz", **make_clip(FRAMES, walking=True))
    model_path = str(path) if models == 1 else [str(path)] * models
    runner, interface = _runner(_config(model_path, tmp_path / "clip.npz", "g1-29dof-holosoma-global", **task), root)
    request.addfinalizer(runner.close)
    return runner, interface


def test_the_presets_select_the_tracker_runner_and_global_needs_a_root_source(request, tmp_path, checkpoint):
    from holosoma_inference.policies.dual_mode import _select_policy_class
    from holosoma_inference.policies.tracker import NativeTrackerRunner

    assert _select_policy_class(inference.get_config("g1-29dof-holosoma-local")) is NativeTrackerRunner
    config = inference.get_config("g1-29dof-holosoma-global")
    assert _select_policy_class(config) is NativeTrackerRunner
    assert config.task.root_source == "mocap"  # and the checkpoint's contract sets the zero-filled history
    with pytest.raises(ValueError, match="mocap_pose_topic"):
        _global_runner(request, tmp_path)
    with pytest.raises(ValueError, match="base odometry"):
        _global_runner(request, tmp_path, root_source="sim")  # the test interface has no odometry
    # Holosoma-Local reads no root pose.
    np.savez(tmp_path / "local_clip.npz", **make_clip(FRAMES, walking=False))
    with pytest.raises(ValueError, match="root_source must be 'local'"):
        _runner(_config(checkpoint, tmp_path / "local_clip.npz", root_source="mocap"))


def test_the_global_runner_tracks_the_root_pose_and_defers_its_start_to_the_first_sample(request, tmp_path):
    root = _Root()
    runner, interface = _global_runner(request, tmp_path, root=root)
    rng = np.random.default_rng(6)

    def tick(command=None):
        interface.state = robot_state(rng, pos=np.zeros(3))  # an SDK reports no root position
        if command is not None:
            runner._dispatch_command(command)
        runner.policy_action()

    tick(StateCommand.INIT)
    tick(StateCommand.START)
    assert not runner.use_policy_action, "no root sample yet: the start waits for one"
    root.position, root.age = (1.0, -2.0, 0.78), 0.8
    tick()
    assert not runner.use_policy_action, "a stale first sample refuses the deferred start"
    root.age = 0.0
    tick(StateCommand.START)
    assert runner.use_policy_action
    first = runner.native.last_observation
    assert first[-1] == 1.0, "pose validity"
    np.testing.assert_allclose(first[ROOT_POS : ROOT_POS + 3], 0.0, atol=1e-6)  # aligned onto the robot
    root.position = (1.3, -2.0, 0.78)
    tick()
    assert np.abs(runner.native.last_observation[ROOT_POS : ROOT_POS + 15]).max() > 0.1
    root.age = 0.6
    with pytest.raises(RuntimeError, match="stopped publishing"):
        tick()


def test_the_reference_is_checked_before_the_root_source_starts(monkeypatch, tmp_path):
    from holosoma_inference.policies import tracker

    started = []
    monkeypatch.setattr(tracker, "build_root_source", lambda task, _interface: started.append(task) or _Root())
    contract = release_contract("global")
    path = tmp_path / "global.onnx"
    write_tracker_onnx(path, contract.to_metadata(), contract.observation_dim)
    np.savez(tmp_path / "slow.npz", **{**make_clip(FRAMES, walking=True), "fps": np.array(30)})
    with pytest.raises(ValueError, match="resample"):
        _runner(_config(str(path), tmp_path / "slow.npz", "g1-29dof-holosoma-global"))
    assert not started, "no motion-capture node is left running"


def test_a_non_finite_root_sample_in_the_imu_frame_faults_the_tracker(request, tmp_path):
    root = _Root(position=(0.5, 0.1, 0.78), quat_wxyz=(np.nan, 0.0, 0.0, 0.0))
    runner, interface = _global_runner(request, tmp_path, root=root)
    interface.state = robot_state(np.random.default_rng(1), pos=np.zeros(3))
    runner._dispatch_command(StateCommand.START)
    with pytest.raises(RuntimeError, match="IMU's yaw frame"):
        runner.policy_action()


def test_a_deferred_start_engages_on_the_first_fresh_sample(request, tmp_path):
    root = _Root()
    runner, interface = _global_runner(request, tmp_path, root=root)
    interface.state = robot_state(np.random.default_rng(2), pos=np.zeros(3))
    runner.use_policy_action = True  # the headless transport's start, before the first state
    runner.policy_action()
    assert not runner.use_policy_action
    root.position = (0.5, 0.1, 0.78)
    runner.policy_action()
    assert runner.use_policy_action


def _yaw_quat(yaw):
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


def _quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])  # fmt: skip


def test_motion_capture_samples_are_rotated_into_the_imu_yaw_frame(request, tmp_path):
    """A mocap world frame at an arbitrary yaw to the IMU's gives the same observation as one aligned with it."""
    offset = 1.2  # the mocap room's x axis, in IMU yaw terms
    to_mocap = np.array([[np.cos(offset), np.sin(offset), 0.0], [-np.sin(offset), np.cos(offset), 0.0], [0, 0, 1]])
    aligned, mocap = _Root(lin_vel=None), _Root(lin_vel=None)
    runs = []
    for root in (aligned, mocap):
        runner, interface = _global_runner(request, tmp_path, root=root)
        rng = np.random.default_rng(9)
        observations = []
        for tick in range(6):
            interface.state = robot_state(rng, pos=np.zeros(3))
            position = np.array([0.4 + 0.1 * tick, -0.3, 0.78])
            root.position = to_mocap @ position if root is mocap else position
            if root is mocap:
                root.quat_wxyz = _quat_mul(_yaw_quat(-offset), interface.state[0, 3:7])
            if tick == 1:
                runner._dispatch_command(StateCommand.START)
            runner.policy_action()
            observations.append(runner.native.last_observation.copy())
        runs.append(observations)
    assert runs[1][-1][-1] == 1.0
    for a, b in zip(*runs, strict=False):
        np.testing.assert_allclose(a, b, atol=1e-5)


def test_a_model_switch_while_tracking_stops_the_tracker(request, tmp_path):
    root = _Root(position=(0.5, 0.1, 0.78))
    runner, interface = _global_runner(request, tmp_path, root=root, models=2)
    rng = np.random.default_rng(5)
    for command in (StateCommand.START, None, None, StateCommand.NEXT_POLICY, None):
        interface.state = robot_state(rng, pos=np.zeros(3))
        if command is not None:
            runner._dispatch_command(command)
        runner.policy_action()
    assert runner.active_policy_index == 1
    assert not runner.use_policy_action
    assert runner.frame == START


def test_without_a_root_source_the_global_root_terms_read_zero(request, tmp_path):
    runner, interface = _global_runner(request, tmp_path, root_source="local")
    rng = np.random.default_rng(8)
    for command in (StateCommand.START, None, None):
        interface.state = robot_state(rng, pos=np.array([0.5, 0.2, 0.78]))
        if command is not None:
            runner._dispatch_command(command)
        runner.policy_action()
    obs = runner.native.last_observation
    assert runner.use_policy_action and obs.shape == (1502,)
    assert obs[-1] == 0.0
    np.testing.assert_array_equal(obs[ROOT_POS : ROOT_POS + 15], 0.0)
    np.testing.assert_array_equal(obs[9 * 93 : 9 * 96], 0.0)  # the root linear velocity history
