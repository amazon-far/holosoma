"""Holosoma motion trackers (Local and Global) on the native engine, with the reference clip and the world root pose
(Holosoma-Global) supplied by the host. The native core parses the checkpoint's tracker contract, builds the
observation and runs inference; this runner plays the clip at the contract's lookahead offsets.
"""

from __future__ import annotations

import signal
import threading
import time

import numpy as np

from holosoma_inference import _native
from holosoma_inference.config.config_types.tracker import TrackerTaskConfig
from holosoma_inference.inputs.api.commands import StateCommand
from holosoma_inference.policies.native_runner import NativeWbtRunner
from holosoma_inference.tracking.reference import ReferenceMotion
from holosoma_inference.tracking.root_source import RootPose, RootSource, build_root_source, validate_root_pose
from holosoma_inference.utils.rate import RateLimiter

EXIT_DAMPING_S = 0.5
# Bridged sim2sim: warn when the simulation clock advances slower than real time.
REAL_TIME_MIN_FACTOR = 0.9
REAL_TIME_WARN_AFTER_S = 2.0
REAL_TIME_REPEAT_S = 30.0
REAL_TIME_SAMPLE_S = 0.5
BRIDGE_REMEDY = "--simulator.config.bridge.transport-decimation 4 --simulator.config.bridge.publish-odom False"
# A tracker that reads the bridge's odometry (root_source=sim) keeps it published.
ODOMETRY_BRIDGE_REMEDY = "--simulator.config.bridge.transport-decimation 4; keep publish-odom True for root_source=sim"


class RealTimeCheck:
    """Warns when a simulation clock advances slower than real time.

    The tracker ticks at its wall-clock rate and plays one reference frame per tick, so a simulator running at a
    real-time factor f sees the clip play 1/f times faster, and the policy act 1/f times as often, in sim time.
    The factor is measured over ``sample_s`` intervals; once it has stayed below ``min_factor`` for more than
    ``warn_after_s`` the check warns, and again every ``repeat_s`` while it persists. A clock that does not advance
    (a robot, which has no simulation clock) never warns.
    """

    def __init__(
        self,
        logger,
        *,
        min_factor=REAL_TIME_MIN_FACTOR,
        warn_after_s=REAL_TIME_WARN_AFTER_S,
        repeat_s=REAL_TIME_REPEAT_S,
        sample_s=REAL_TIME_SAMPLE_S,
        monotonic=time.monotonic,
        bridge_remedy=BRIDGE_REMEDY,
    ):
        self.logger = logger
        self.min_factor = min_factor
        self.warn_after_s = warn_after_s
        self.repeat_s = repeat_s
        self.sample_s = sample_s
        self.monotonic = monotonic
        self.bridge_remedy = bridge_remedy
        self.factor = None
        self._sample = None
        self._slow_since = None
        self._last_warning = None

    def update(self, sim_ms):
        now, sim = self.monotonic(), float(sim_ms) / 1000.0
        if self._sample is None or sim < self._sample[1]:  # the first sample, or the simulation was reset
            self._sample, self._slow_since = (now, sim), None
            return
        start, start_sim = self._sample
        if now - start < self.sample_s:
            return
        self._sample = (now, sim)
        if sim <= start_sim:  # no simulation clock, or a paused simulation
            self._slow_since = None
            return
        self.factor = (sim - start_sim) / (now - start)
        if self.factor >= self.min_factor:
            self._slow_since = None
            return
        if self._slow_since is None:
            self._slow_since = start
        slow_for = now - self._slow_since
        if slow_for > self.warn_after_s and (self._last_warning is None or now - self._last_warning >= self.repeat_s):
            self._last_warning = now
            self.logger.warning(
                "The simulator has run at {:.2f}x real time for {:.0f} s. The tracker ticks at its wall-clock rate, "
                "so in sim time the reference plays {:.1f}x faster and the robot may fall. Check the simulator's "
                "'Simulation performance: ...x real time' log line, and make it keep real time: lighten the bridge "
                "({}) or run the simulator on a faster CPU.",
                self.factor,
                slow_for,
                1.0 / self.factor,
                self.bridge_remedy,
            )


class NativeTrackerRunner(NativeWbtRunner):
    """Holosoma tracker: host-side reference clip and root pose, native observation and inference.

    Every control tick the engine gets the reference frames at the lookahead offsets from the frame cursor,
    which advances after each policy tick while the clip plays; the final frame is held with zero joint
    velocity. Holosoma-Global's states carry the root source's world pose. On exit the runner holds damping
    (kp = 0, kd = ``task.damping_kd``) for 0.5 s, as the C++ runner does. ``root_pose_source`` replaces the
    root source ``task.root_source`` would build (tests, replays).
    """

    def __init__(self, config, *, root_pose_source: RootSource | None = None, **kwargs):
        if not isinstance(config.task, TrackerTaskConfig):
            raise TypeError(f"{type(self).__name__} needs a TrackerTaskConfig task, got {type(config.task).__name__}")
        if config.task.motion_end_timestep is not None:
            raise ValueError("The tracker plays the reference to its end; trim the clip instead of motion_end_timestep")
        if not config.task.ref_motion_path:
            raise ValueError("The tracker needs a reference motion: set task.ref_motion_path")
        self._frame = 0
        self._progressing = False
        self._terminal_reached = False
        self._closed = False
        self._previous_sigterm = None
        self._root: RootSource | None = None
        # Yaw from a motion-capture world frame into the IMU's, captured once per engagement.
        self._mocap_yaw: float | None = None
        super().__init__(config, **kwargs)
        self.real_time = RealTimeCheck(
            self.logger, bridge_remedy=ODOMETRY_BRIDGE_REMEDY if config.task.root_source == "sim" else BRIDGE_REMEDY
        )
        self._contract = self._active_contract()
        self._offsets = [int(offset) for offset in self.native._engine.lookahead_offsets]
        self.reference = ReferenceMotion.load(
            config.task.ref_motion_path,
            dof_names=self.dof_names,
            anchor_body=self._contract["anchor_body"],
            joint_velocity=self._contract["reference_joint_velocity"],
            control_rate_hz=self._contract["control_rate_hz"],
            anchor_position=self._contract["uses_root_position"],
        )
        if not 0 <= config.task.motion_start_timestep < self.reference.num_frames:
            raise ValueError(
                f"task.motion_start_timestep={config.task.motion_start_timestep} is outside the "
                f"{self.reference.num_frames}-frame reference"
            )
        # After the reference checks, which can raise: a motion-capture source starts its node here.
        self._configure_root(root_pose_source)
        self._restart_clip()
        # SIGTERM ends the process without unwinding; turn it into SystemExit so the exit damping runs.
        if _main_thread() and signal.getsignal(signal.SIGTERM) == signal.SIG_DFL:
            self._previous_sigterm = signal.signal(signal.SIGTERM, _exit_on_sigterm)
        self.logger.info(
            "Holosoma tracker ({}): {}-D observation, lookahead {}; root source {}; reference {} ({} frames)",
            self._contract["kind"],
            self._contract["observation_dim"],
            self._offsets,
            config.task.root_source,
            config.task.ref_motion_path,
            self.reference.num_frames,
        )

    def _active_contract(self) -> dict:
        contract = self.native.tracker_contract
        if contract is None:
            raise ValueError(f"{self.active_model_path} carries no Holosoma tracker contract")
        return contract

    def _configure_root(self, injected: RootSource | None) -> None:
        task = self.config.task
        if self._contract["kind"] == "local" and task.root_source != "local":
            raise ValueError("Holosoma-Local reads no world root pose; task.root_source must be 'local'")
        if task.root_source == "local":
            if injected is not None:
                raise ValueError("A root pose source was given, but task.root_source is 'local'")
        else:
            self._root = injected if injected is not None else build_root_source(task, self.interface)
        self.native._engine.set_root_pose_valid(self._root is not None)
        if self._contract["kind"] == "global" and self._root is None and not self._contract["uses_pose_validity"]:
            self.logger.warning(
                "This checkpoint was trained with a world root pose; without one (task.root_source=local) it tracks "
                "the reference's joints and heading but not its translation"
            )

    def _root_state(self, state):
        """The state with the root source's world position and linear velocity; a fault while tracking without one."""
        pose = self._root.sample()
        state = np.array(state, dtype=np.float64, copy=True).reshape(1, -1)
        try:
            validate_root_pose(pose, self._root.sample_age_s(), self.config.task.root_state_max_age_s)
            position, lin_vel = self._in_imu_frame(pose, state[0, 3:7])
            lin_vel = np.zeros(3) if lin_vel is None else lin_vel
            if not (np.isfinite(position).all() and np.isfinite(lin_vel).all()):
                raise RuntimeError("The world root sample is not finite in the IMU's yaw frame; check the root source")
        except RuntimeError:
            if self.use_policy_action:
                raise
            return state  # not tracking: the engine reads no root pose
        n = self.num_dofs
        state[0, 0:3] = position
        state[0, 7 + n : 10 + n] = lin_vel
        return state

    def _in_imu_frame(self, pose: RootPose, imu_quat_wxyz: np.ndarray):
        """A motion-capture sample rotated into the IMU's yaw frame, with the yaw offset captured at engagement."""
        if pose.quat_wxyz is None:  # the source shares the IMU's world frame
            return pose.position, pose.lin_vel_w
        if self._mocap_yaw is None:
            self._mocap_yaw = _yaw(imu_quat_wxyz) - _yaw(pose.quat_wxyz)
        c, s = np.cos(self._mocap_yaw), np.sin(self._mocap_yaw)
        rotation = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        return rotation @ pose.position, None if pose.lin_vel_w is None else rotation @ pose.lin_vel_w

    @property
    def frame(self) -> int:
        """Reference frame the next policy tick is built at."""
        return self._frame

    def reference_window(self, frame: int):
        """The reference frames at the lookahead offsets from ``frame``, in the robot joint order."""
        frames = [frame + offset for offset in self._offsets]
        reference = self.reference
        window = _native.ReferenceWindow()
        window.q = np.concatenate([reference.joint_pos(f) for f in frames]).astype(np.float64).tolist()
        window.dq = np.concatenate([reference.joint_vel(f) for f in frames]).astype(np.float64).tolist()
        window.quat = [reference.anchor_quat_w(f).astype(np.float64).tolist() for f in frames]
        current = _native.PolicyReferenceFrame()
        current.q = reference.joint_pos(frame).astype(np.float64).tolist()
        current.dq = reference.joint_vel(frame).astype(np.float64).tolist()
        current.quat = reference.anchor_quat_w(frame).astype(np.float64).tolist()
        if self._contract["uses_root_position"]:
            window.pos = [reference.anchor_pos_w(f).astype(np.float64).tolist() for f in frames]
            current.pos = reference.anchor_pos_w(frame).astype(np.float64).tolist()
        window.current = current
        return window

    def _restart_clip(self) -> None:
        self._frame = self.reference.clamp(self.config.task.motion_start_timestep)
        self._terminal_reached = False

    def _advance(self) -> None:
        if self._frame >= self.reference.terminal_frame:
            if not self._terminal_reached:
                self.logger.info("Reference motion reached its final frame; holding it with zero joint velocity")
            self._terminal_reached = True
            return
        self._frame += 1

    def _step_native(self, state):
        if self._clock is not None:  # a simulation clock (task.use_sim_time, or an injected one)
            self.real_time.update(self._clock.get_clock())
        if self._start_pending and self._root is not None and self._root.sample() is not None:
            self._start_pending = False
            self._handle_start_policy()
        if self._root is not None:
            state = self._root_state(state)
        self.native.set_reference(self.reference_window(self._frame))
        command = super()._step_native(state)
        if self._progressing and self.use_policy_action and not self.get_ready_state:
            self._advance()
        return command

    def _handle_start_policy(self):
        if self.use_policy_action and not self.get_ready_state:
            return  # already tracking: a repeated start (a double press) keeps the clip and the episode
        if self._root is not None:
            if self._root.sample() is None:
                # Deferred, not refused: a start (headless, or the operator's) can come before the first sample.
                self._start_pending = True
                self.logger.info("Deferring start until the first world root sample arrives")
                return
            try:
                validate_root_pose(
                    self._root.sample(), self._root.sample_age_s(), self.config.task.root_state_max_age_s
                )
            except RuntimeError as exc:
                self.logger.error("Not starting the tracker: {}", exc)
                return
        super()._handle_start_policy()
        if self.use_policy_action:
            # The engine starts a fresh episode; the clip starts with it.
            self._restart_clip()
            self._progressing = True
            self._mocap_yaw = None

    def _handle_stop_policy(self):
        super()._handle_stop_policy()
        self._progressing = False
        self._restart_clip()

    def _dispatch_command(self, command):
        super()._dispatch_command(command)
        if command == StateCommand.START_MOTION_CLIP:
            self._restart_clip()
            self._progressing = True
            self._mocap_yaw = None
            self.logger.info("Reference motion restarted from frame {}", self._frame)

    def send_damping(self):
        """One damping command: kp = 0 and kd = ``task.damping_kd`` at the measured joint positions."""
        n = self.num_dofs
        q = np.zeros(n)
        try:
            joints = np.asarray(self.interface.get_low_state(), dtype=np.float64).reshape(-1)[7 : 7 + n]
            if joints.shape == (n,):
                q = np.where(np.isfinite(joints), joints, 0.0)
        except Exception as exc:  # a broken state read must not prevent damping
            self.logger.error("Damping without a robot state: {}", exc)
        zeros = np.zeros(n)
        kd = np.full(n, float(self.config.task.damping_kd))
        self.interface.send_low_command(q, zeros, zeros, q, kp_override=zeros, kd_override=kd)

    def close(self):
        if not self._closed:
            self._closed = True
            # A second Ctrl-C or SIGTERM must not cut the damping short.
            held = (
                {sig: signal.signal(sig, signal.SIG_IGN) for sig in (signal.SIGINT, signal.SIGTERM)}
                if _main_thread()
                else {}
            )
            try:
                if self._commands_sent:
                    self.logger.info("Holding damping for {:g} s before exit", EXIT_DAMPING_S)
                    rate = RateLimiter(self.rl_rate)
                    for _ in range(max(1, int(EXIT_DAMPING_S * self.rl_rate))):
                        self.send_damping()
                        rate.sleep()
            except Exception as exc:
                self.logger.error("Exit damping failed: {}", exc)
            finally:
                for sig, handler in held.items():
                    signal.signal(sig, handler)
                if self._previous_sigterm is not None:
                    signal.signal(signal.SIGTERM, self._previous_sigterm)
                    self._previous_sigterm = None
                if self._root is not None:
                    self._root.close()
        super().close()

    def _on_policy_switched(self, model_path):
        contract = self._active_contract()
        keys = ("kind", "control_rate_hz", "anchor_body", "reference_joint_velocity", "uses_root_position")
        if any(contract[key] != self._contract[key] for key in keys):
            raise ValueError(f"{model_path} reads the reference differently from the first checkpoint")
        self._offsets = [int(offset) for offset in self.native._engine.lookahead_offsets]
        if self.use_policy_action:
            # Like the WBT policy: hold rather than track the restarted clip's frozen first frame.
            self.logger.warning("Model switched while tracking; stopping the tracker (press start to resume)")
            self._handle_stop_policy()
        else:
            self._progressing = False
            self._restart_clip()


def _yaw(quat_wxyz: np.ndarray) -> float:
    w, x, y, z = quat_wxyz
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def _exit_on_sigterm(signum, _frame):
    raise SystemExit(128 + signum)


def _main_thread() -> bool:
    return threading.current_thread() is threading.main_thread()
