"""ROS2 image-publishing plugin: publishes rendered sim camera frames as sensor_msgs/Image or
CompressedImage (+ optional latched CameraInfo), one node fanning out to many camera routes.

rclpy and sensor_msgs are imported in ``start()``, so importing this module needs no ROS environment.
The ROS-free logic (encoding, K-matrix, drop-oldest queue) lives in ``encode``/``camera_info``/``worker``.

Per route: when ``async_publish`` the sim thread submits the encoded payload to a per-route
drop-oldest worker (no head-of-line blocking, sim never waits); otherwise it encodes+publishes
inline (lossless/every-frame). Timestamps come from the frame's sim_time, not wall-clock.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from loguru import logger

from holosoma.config_types.sensor import IsaacSimCameraConfig
from holosoma.simulator.plugins.camera_consumer import CameraConsumerPlugin, CameraIntrinsics
from holosoma.simulator.plugins.ros2.camera_info import camera_info_from_intrinsics
from holosoma.simulator.plugins.ros2.encode import EncodedImage, encode_frame
from holosoma.simulator.plugins.ros2.worker import PublishWorker
from holosoma.simulator.shared.ros2_lifecycle import (
    close_ros2_executor,
    get_ros2_runtime,
    spin_executor_until_stopped,
)
from holosoma.simulator.shared.ros2_plugins import _sim_time_to_stamp

if TYPE_CHECKING:
    from holosoma.config_types.plugin import ROS2ImagePluginConfig, ROS2ImageRoute
    from holosoma.envs.base_task.base_task import BaseTask
    from holosoma.simulator.plugins.camera_consumer import FramePacket, StreamKey


class ROS2ImagePlugin(CameraConsumerPlugin):
    """One ROS2 node publishing the configured camera routes (a camera-consumer plugin)."""

    config: ROS2ImagePluginConfig

    def __init__(self, config: ROS2ImagePluginConfig, task: BaseTask) -> None:
        # rclpy/sensor_msgs objects are typed Any: their stubs are absent in non-ROS envs (e.g. the
        # mujoco venv), and these are only populated in start() under a real ROS environment.
        self._node: Any = None
        self._executor: Any = None
        self._spin_thread: Any = None
        self._spin_stop = threading.Event()
        self._publishers: dict[str, Any] = {}  # topic -> rclpy publisher
        self._info_publishers: dict[str, Any] = {}  # camera -> CameraInfo publisher (latched)
        self._workers: dict[str, PublishWorker[FramePacket]] = {}  # topic -> worker (async only)
        self._ros2_runtime = get_ros2_runtime(task)
        # Validates routes against the configured cameras and registers the publish/close callbacks.
        # Stop publishing before the shared context goes down.
        super().__init__(config, task, close_before=self._ros2_runtime.close_hook)

    def wanted_streams(self) -> set[StreamKey]:
        # One env per node (config.env_id; default 0 = the single real-time robot).
        return {(r.camera, r.modality, self.config.env_id) for r in self.config.routes.values()}

    # ----- lifecycle -----

    def start(self) -> None:
        """Create ROS resources, rolling back partial startup on failure."""
        self._spin_stop = threading.Event()
        try:
            self._start()
        except BaseException:
            try:
                self.stop()
            except Exception:
                logger.exception("ROS2 image cleanup failed while preserving the startup error")
            raise

    def _start(self) -> None:
        from rclpy.node import Node
        from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
        from sensor_msgs.msg import CameraInfo, CompressedImage, Image

        context = self._ros2_runtime.start()
        self._node = Node(self.config.node_name, context=context)
        self._Image = Image
        self._CompressedImage = CompressedImage
        self._CameraInfo = CameraInfo

        reliability = ReliabilityPolicy.RELIABLE if self.config.qos == "reliable" else ReliabilityPolicy.BEST_EFFORT
        qos = QoSProfile(reliability=reliability, history=HistoryPolicy.KEEP_LAST, depth=1)

        for route in self.config.routes.values():
            msg_type = self._CompressedImage if route.format in ("jpeg", "png") else self._Image
            # The configured topic is published verbatim (no ``/compressed`` suffix is added).
            self._publishers[route.topic] = self._node.create_publisher(msg_type, route.topic, qos)
            if self.config.async_publish:
                worker = PublishWorker(
                    self._make_route_sender(route),
                    maxlen=self.config.queue_maxlen,
                    name=f"egress:{self.config.node_name}:{route.topic}",
                )
                self._workers[route.topic] = worker
                worker.start()

        if self.config.publish_camera_info:
            self._start_camera_info()

        # Spin in a daemon thread so subscriptions/QoS handshakes progress without a sim-side spin.
        from rclpy.executors import SingleThreadedExecutor

        self._executor = SingleThreadedExecutor(context=context)
        self._executor.add_node(self._node)
        self._spin_thread = threading.Thread(
            target=self._spin,
            name=f"egress-spin:{self.config.node_name}",
            daemon=True,
        )
        self._spin_thread.start()
        logger.info(f"ROS2 image egress '{self.config.node_name}' up: {len(self.config.routes)} route(s)")

    def _spin(self) -> None:
        spin_executor_until_stopped(self._executor, self._spin_stop)

    def _start_camera_info(self) -> None:
        from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

        # Static CameraInfo, published once per camera on a latched topic: the image topic's last
        # segment replaced by ``camera_info`` (``/cam/head/compressed`` -> ``/cam/head/camera_info``).
        latched = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        seen: set[str] = set()
        for route in self.config.routes.values():
            if route.camera in seen:
                continue
            seen.add(route.camera)
            intr = self._intrinsics_of(route.camera)
            backend_config = intr.backend_config
            if isinstance(backend_config, IsaacSimCameraConfig) and backend_config.projection_type != "pinhole":
                logger.warning(
                    "Publishing an approximate ROS equidistant CameraInfo for camera '{}' because "
                    "native projection '{}' has no lossless ROS distortion mapping.",
                    route.camera,
                    backend_config.projection_type,
                )
            info_topic = f"{route.topic.rsplit('/', 1)[0]}/camera_info"
            pub = self._node.create_publisher(self._CameraInfo, info_topic, latched)
            self._info_publishers[route.camera] = pub
            pub.publish(self._build_camera_info_msg(route.camera, intr))

    # ----- per-frame publish -----

    def publish(self, frames: dict[StreamKey, FramePacket]) -> None:
        # Async routes encode on their worker thread; inline routes encode on the sim thread.
        for route in self.config.routes.values():
            packet = frames.get((route.camera, route.modality, self.config.env_id))
            if packet is None:
                continue
            if self.config.async_publish:
                self._workers[route.topic].submit(packet)
            else:
                self._publish_encoded(route, packet, self._encode(route, packet))

    def _encode(self, route: ROS2ImageRoute, packet: FramePacket) -> EncodedImage:
        """Encode a packet for ``route``, colorizing a depth frame when the format is an rgb one."""
        return encode_frame(
            packet.array,
            route.format,
            modality=route.modality,
            jpeg_quality=self.config.jpeg_quality,
            depth_colormap=route.depth_colormap,
            depth_range=(route.depth_range[0], route.depth_range[1]) if route.depth_range is not None else None,
        )

    def _make_route_sender(self, route: ROS2ImageRoute) -> Callable[[FramePacket], None]:
        """Return a worker callback that encodes a FramePacket and publishes it for ``route``."""

        def _send(packet: FramePacket) -> None:
            self._publish_encoded(route, packet, self._encode(route, packet))

        return _send

    def _publish_encoded(self, route: ROS2ImageRoute, packet: FramePacket, enc: EncodedImage) -> None:
        pub = self._publishers.get(route.topic)
        if pub is None:
            return
        stamp = _sim_time_to_stamp(packet.sim_time)
        if enc.compressed:
            msg = self._CompressedImage()
            msg.header.stamp = stamp
            msg.header.frame_id = packet.camera
            msg.format = enc.compressed_format
            msg.data = enc.data
        else:
            msg = self._Image()
            msg.header.stamp = stamp
            msg.header.frame_id = packet.camera
            msg.height = enc.height
            msg.width = enc.width
            msg.encoding = enc.encoding
            msg.is_bigendian = 0
            msg.step = enc.step
            msg.data = enc.data
        pub.publish(msg)

    def _build_camera_info_msg(self, camera: str, intr: CameraIntrinsics) -> Any:
        """Build a static CameraInfo message for ``camera`` (published once, latched, in start())."""
        info = camera_info_from_intrinsics(intr)
        msg = self._CameraInfo()
        msg.header.frame_id = camera  # static: no per-frame stamp
        msg.height = info.height
        msg.width = info.width
        msg.distortion_model = info.distortion_model
        msg.d = info.d
        msg.k = info.k
        msg.r = info.r
        msg.p = info.p
        return msg

    # ----- teardown -----

    def stop(self) -> None:
        failures: list[str] = []
        for worker in self._workers.values():
            try:
                worker.stop()
            except Exception as exc:  # noqa: PERF203 - stop every worker before reporting failures.
                failures.append(str(exc))
        if failures:
            raise RuntimeError("; ".join(failures))

        self._workers.clear()
        try:
            close_ros2_executor(
                executor=self._executor,
                node=self._node,
                spin_thread=self._spin_thread,
                stop_event=self._spin_stop,
                label=f"ROS2 image egress {self.config.node_name!r}",
            )
        except Exception as exc:
            failures.append(str(exc))
        self._executor = None
        self._spin_thread = None
        self._node = None
        self._publishers.clear()
        self._info_publishers.clear()
        if failures:
            raise RuntimeError("; ".join(failures))
