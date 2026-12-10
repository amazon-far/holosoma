"""World root-pose sources for Holosoma-Global (``task.root_source``).

- ``local``: no world root pose. The tracker follows the reference's joints and heading but not its
  translation; its root translation residual and root linear velocity read zero, and a pose-validity
  input reads 0.
- ``mocap``: a motion-capture rigid body on the pelvis, published as ROS 2 ``geometry_msgs/PoseStamped``
  on ``task.mocap_pose_topic``. The linear velocity is a finite difference of the recent positions. The
  mocap world frame differs from the IMU's by an arbitrary yaw, so the runner rotates the position and
  velocity into the IMU's yaw frame with the yaw offset between the two orientations.
- ``sim``: the simulator bridge's ground-truth base odometry (``BaseInterface.get_root_odometry``; run the
  simulator with ``--simulator.config.bridge.publish-odom True``), for sim-to-sim. Odometry and IMU share
  one world frame.

The root orientation stays the IMU's in every mode. A source keeps its newest sample: the tracker defers its
start until the first one, refuses to start on an invalid one, and faults (the runner then exits through its
damping hold) once the sample is invalid or older than ``task.root_state_max_age_s`` while it tracks.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Any, NamedTuple, Protocol

import numpy as np
from loguru import logger


class RootPose(NamedTuple):
    """A world root sample: the position and, once known, the world-frame linear velocity.

    ``quat_wxyz`` is the sample's orientation when its world frame is not the IMU's (motion capture).
    """

    position: np.ndarray
    lin_vel_w: np.ndarray | None
    quat_wxyz: np.ndarray | None = None


class RootSource(Protocol):
    def sample(self) -> RootPose | None:
        """The newest sample, or None before the first one."""

    def sample_age_s(self) -> float | None:
        """Seconds since the newest sample arrived, or None before the first one."""

    def close(self) -> None: ...


def validate_root_pose(pose: RootPose | None, age_s: float | None, max_age_s: float) -> None:
    """RuntimeError unless the pose is a live, finite world root sample; ``max_age_s <= 0`` skips the age."""
    if pose is None:
        raise RuntimeError("No world root sample yet; wait for the root source before starting the tracker")
    values = [pose.position] + ([] if pose.lin_vel_w is None else [pose.lin_vel_w])
    if not all(np.all(np.isfinite(value)) for value in values):
        raise RuntimeError("The world root sample is not finite; check the root source")
    age = float("inf") if age_s is None else age_s
    if max_age_s > 0 and not age <= max_age_s:
        raise RuntimeError(
            f"The world root sample is {age:.3f} s old (limit {max_age_s:g} s); the root source stopped publishing"
        )


class FiniteDifferenceVelocity:
    """Linear velocity from the oldest and newest of the last ``window`` timestamped positions."""

    def __init__(self, window: int = 5) -> None:
        self._positions: deque[np.ndarray] = deque(maxlen=window)
        self._stamps: deque[float] = deque(maxlen=window)

    def update(self, position: np.ndarray, stamp_s: float) -> np.ndarray | None:
        self._positions.append(np.asarray(position, dtype=np.float64).copy())
        self._stamps.append(float(stamp_s))
        if len(self._stamps) < 2:
            return None
        elapsed = self._stamps[-1] - self._stamps[0]
        if elapsed <= 1e-6:
            return None
        return (self._positions[-1] - self._positions[0]) / elapsed


class MocapRootSource:
    """Pelvis pose from a ROS 2 ``geometry_msgs/PoseStamped`` topic, with a finite-difference velocity."""

    def __init__(self, topic: str, *, velocity_window: int = 5, monotonic=time.monotonic) -> None:
        self._topic = topic
        self._lock = threading.Lock()
        self._velocity = FiniteDifferenceVelocity(velocity_window)
        self._monotonic = monotonic
        self._sample: RootPose | None = None
        self._received_at = 0.0
        self._node: Any = None
        self._executor: Any = None

    def start(self) -> MocapRootSource:
        import rclpy
        from geometry_msgs.msg import PoseStamped
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import QoSProfile, ReliabilityPolicy

        from holosoma_inference.inputs.impl.ros2 import _ensure_ros2_init

        _ensure_ros2_init()
        self._node = rclpy.create_node("holosoma_tracker_mocap")
        qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
        self._node.create_subscription(PoseStamped, self._topic, self._on_message, qos)
        # Its own executor: the global one may already be spun by another thread (Ros2Input).
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self._node)
        threading.Thread(target=self._executor.spin, daemon=True).start()
        logger.info("Motion-capture root pose: subscribed to {}", self._topic)
        return self

    def _on_message(self, msg: Any) -> None:
        p, q = msg.pose.position, msg.pose.orientation
        self.update(
            np.array([p.x, p.y, p.z]),
            msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9,
            quat_wxyz=np.array([q.w, q.x, q.y, q.z]),
        )

    def update(self, position: np.ndarray, stamp_s: float, *, quat_wxyz: np.ndarray) -> None:
        quat = np.asarray(quat_wxyz, dtype=np.float64)
        if quat.shape != (4,) or not np.linalg.norm(quat) > 1e-6:
            return  # no orientation (a lost rigid body): keep the newest valid sample, which then ages
        with self._lock:
            velocity = self._velocity.update(position, stamp_s)
            self._sample = RootPose(
                np.asarray(position, dtype=np.float64).copy(), velocity, quat / np.linalg.norm(quat)
            )
            self._received_at = self._monotonic()

    def sample(self) -> RootPose | None:
        with self._lock:
            return self._sample

    def sample_age_s(self) -> float | None:
        with self._lock:
            return None if self._sample is None else self._monotonic() - self._received_at

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown()
            self._executor = None
        if self._node is not None:
            self._node.destroy_node()
            self._node = None


class SimOdometryRootSource:
    """The simulator bridge's base odometry, read through ``BaseInterface.get_root_odometry``.

    The bridge publishes the true base position and body-frame linear velocity; the velocity is rotated
    into the world frame with the odometry's orientation. A sample counts as new when any of its values
    changed, so a simulator that stops publishing goes stale.
    """

    def __init__(self, interface: Any, *, monotonic=time.monotonic) -> None:
        self._interface = interface
        self._monotonic = monotonic
        self._last: np.ndarray | None = None
        self._sample: RootPose | None = None
        self._changed_at = 0.0

    def sample(self) -> RootPose | None:
        odom = self._interface.get_root_odometry()
        if odom is None:
            return self._sample
        position, quat, lin_vel_body = (np.asarray(value, dtype=np.float64) for value in odom)
        if quat.shape != (4,) or not np.linalg.norm(quat) > 1e-6:
            return self._sample  # nothing published yet
        values = np.concatenate([position, quat, lin_vel_body])
        if self._last is None or not np.array_equal(values, self._last):
            self._last = values
            self._changed_at = self._monotonic()
            self._sample = RootPose(position, _rotate(quat / np.linalg.norm(quat), lin_vel_body))
        return self._sample

    def sample_age_s(self) -> float | None:
        return None if self._sample is None else self._monotonic() - self._changed_at

    def close(self) -> None:
        pass


def _rotate(quat_wxyz: np.ndarray, v: np.ndarray) -> np.ndarray:
    w, u = quat_wxyz[0], quat_wxyz[1:]
    return v * (2.0 * w * w - 1.0) + np.cross(u, v) * w * 2.0 + u * np.dot(u, v) * 2.0


def build_root_source(task, interface) -> RootSource | None:
    """The root source ``task.root_source`` selects; None for ``local``."""
    if task.root_source == "local":
        return None
    if task.root_source == "mocap":
        if not task.mocap_pose_topic:
            raise ValueError(
                "root_source='mocap' needs task.mocap_pose_topic, the pelvis rigid body's PoseStamped topic; "
                "in sim-to-sim use root_source='sim'"
            )
        return MocapRootSource(task.mocap_pose_topic).start()
    if not getattr(interface, "has_root_odometry", False):
        raise ValueError(f"root_source='sim' needs base odometry, which {type(interface).__name__} does not provide")
    return SimOdometryRootSource(interface)
