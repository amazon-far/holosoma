"""Offline tests for ROS2ImagePlugin message construction against fake ROS modules (no DDS, no spin).

They assert the messages ``start()`` and ``publish()`` build (topic, type, encoding, frame_id, stamp, K).
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import numpy.typing as npt
import pytest

from holosoma.config_types.plugin import ROS2ImagePluginConfig, ROS2ImageRoute
from holosoma.config_types.sensor import (
    CameraSensorConfig,
    SensorMountConfig,
)
from holosoma.hooks import HookRegistry, Phase
from holosoma.simulator.plugins.camera_consumer import CameraIntrinsics, FramePacket
from holosoma.simulator.plugins.tests._fake_ros2 import FakeNode, FakePublisher, Time, install_fake_ros2
from holosoma.simulator.plugins.tests._task import FakeSimulatorConfig, plugin_task
from holosoma.utils.simulator_config import SimulatorType

if TYPE_CHECKING:
    from holosoma.simulator.plugins.ros2.ros2_image_plugin import ROS2ImagePlugin

pytestmark = pytest.mark.no_sim

_MOUNT = SensorMountConfig(target_kind="robot_link", target="torso_link")


class _FakeSimulator:
    """Minimal stand-in exposing what the egress hook reads/registers on (no backend, no DDS)."""

    def __init__(self, *cams: tuple[str, CameraSensorConfig]) -> None:
        self.hooks = HookRegistry()
        self.sensor_render_hook = self.hooks.add(Phase.FRAME_END, lambda: None, name="sensors.render")
        self.sensor_config = dict(cams)
        self.num_envs = 1
        self.simulator_config = FakeSimulatorConfig()
        self.sensor_manager = None
        self.simulator_type = SimulatorType.MUJOCO

    def get_simulator_type(self) -> SimulatorType:
        return self.simulator_type


class _Msg:
    def __init__(self) -> None:
        self.header = SimpleNamespace(stamp=Time(), frame_id="")


class Image(_Msg):
    pass


class CompressedImage(_Msg):
    pass


class CameraInfo(_Msg):
    pass


@pytest.fixture
def fake_ros(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Install fake ROS modules so ``start()`` builds a :class:`FakeNode` and spins nothing."""
    import holosoma.simulator.plugins.ros2.ros2_image_plugin as image_plugin

    return install_fake_ros2(
        monkeypatch, image_plugin, Image=Image, CompressedImage=CompressedImage, CameraInfo=CameraInfo
    )


def _make(cfg: ROS2ImagePluginConfig, *cams: tuple[str, CameraSensorConfig]) -> ROS2ImagePlugin:
    """Construct the egress hook with a fake simulator built from the given cameras."""
    return cast("ROS2ImagePlugin", cfg.get_cls()(cfg, plugin_task(_FakeSimulator(*cams))))


def _cam(name: str, **kw: Any) -> tuple[str, CameraSensorConfig]:
    """Return a ``(name, CameraSensorConfig)`` pair for building the fake sim's cameras dict."""
    return name, CameraSensorConfig(mount=_MOUNT, **kw)


def _rgb_packet(camera: str, h: int = 8, w: int = 8, sim_time: float = 1.5) -> FramePacket:
    arr: npt.NDArray[np.uint8] = np.zeros((h, w, 3), dtype=np.uint8)
    arr[..., 0] = 200  # distinctive R so we can tell the decode apart
    intr = CameraIntrinsics(width=w, height=h, vertical_fov=45.0, near=0.01, far=100.0)
    return FramePacket(camera=camera, modality="rgb", env_id=0, array=arr, sim_time=sim_time, intrinsics=intr)


def _depth_packet(camera: str, h: int = 8, w: int = 8, sim_time: float = 1.5) -> FramePacket:
    arr: npt.NDArray[np.float32] = np.full(
        (h, w, 1), 1.0, dtype=np.float32
    )  # [H,W,1] float meters, as get_camera_data gives
    intr = CameraIntrinsics(width=w, height=h, vertical_fov=45.0, near=0.01, far=100.0)
    return FramePacket(camera=camera, modality="depth", env_id=0, array=arr, sim_time=sim_time, intrinsics=intr)


def _publish(egress: ROS2ImagePlugin, packet: FramePacket) -> None:
    """Hand the egress a single-packet batch (publish always takes a StreamKey->packet dict)."""
    egress.publish({packet.key: packet})


def _start(egress: ROS2ImagePlugin, fake_ros: dict[str, Any]) -> FakeNode:
    """Start the egress under the monkeypatched rclpy; return the captured fake node."""
    egress.start()
    return cast("FakeNode", fake_ros["node"])


def _pub_for(node: FakeNode, topic: str) -> FakePublisher:
    for p in node.publishers:
        if p.topic == topic:
            return p
    raise AssertionError(f"no publisher created for topic {topic}; have {[p.topic for p in node.publishers]}")


# ----- topic + type wiring -----


def test_jpeg_route_publishes_compressedimage_on_verbatim_topic(fake_ros: dict[str, Any]) -> None:
    cfg = ROS2ImagePluginConfig(
        async_publish=False,
        publish_camera_info=False,
        routes={"head": ROS2ImageRoute(camera="head", topic="/cam/head/compressed", modality="rgb", format="jpeg")},
    )
    egress = _make(cfg, _cam("head"))
    node = _start(egress, fake_ros)
    # jpeg => CompressedImage on the VERBATIM configured topic (no auto-suffixing).
    pub = _pub_for(node, "/cam/head/compressed")
    assert pub.msg_type is CompressedImage

    _publish(egress, _rgb_packet("head"))
    assert len(pub.published) == 1
    msg = pub.published[0]
    assert msg.format == "jpeg"
    assert msg.header.frame_id == "head"
    assert len(msg.data) > 0
    egress.stop()


def test_raw_rgb8_route_publishes_image_with_dimensions(fake_ros: dict[str, Any]) -> None:
    cfg = ROS2ImagePluginConfig(
        async_publish=False,
        publish_camera_info=False,
        routes={"head": ROS2ImageRoute(camera="head", topic="/cam/head/image_raw", modality="rgb", format="rgb8")},
    )
    egress = _make(cfg, _cam("head"))
    node = _start(egress, fake_ros)
    # rgb8 => raw Image on the un-suffixed topic.
    pub = _pub_for(node, "/cam/head/image_raw")
    assert pub.msg_type is Image

    _publish(egress, _rgb_packet("head", h=8, w=8))
    msg = pub.published[0]
    assert msg.encoding == "rgb8"
    assert (msg.height, msg.width, msg.step) == (8, 8, 24)  # step = 3*w
    assert msg.is_bigendian == 0
    assert len(msg.data) == 8 * 8 * 3
    egress.stop()


def test_sim_time_becomes_message_stamp(fake_ros: dict[str, Any]) -> None:
    cfg = ROS2ImagePluginConfig(
        async_publish=False,
        publish_camera_info=False,
        routes={"head": ROS2ImageRoute(camera="head", topic="/cam/head/compressed", modality="rgb", format="jpeg")},
    )
    egress = _make(cfg, _cam("head"))
    node = _start(egress, fake_ros)
    _publish(egress, _rgb_packet("head", sim_time=2.25))
    stamp = _pub_for(node, "/cam/head/compressed").published[0].header.stamp
    # 2.25 s -> sec=2, nanosec=0.25e9. Stamp is built from sim_time, NOT wall-clock.
    assert stamp.sec == 2
    assert stamp.nanosec == 250_000_000
    egress.stop()


def test_publish_routes_only_matching_camera_modality(fake_ros: dict[str, Any]) -> None:
    cfg = ROS2ImagePluginConfig(
        async_publish=False,
        publish_camera_info=False,
        routes={
            "head": ROS2ImageRoute(camera="head", topic="/cam/head/compressed", modality="rgb", format="jpeg"),
            "wrist": ROS2ImageRoute(camera="wrist", topic="/cam/wrist/compressed", modality="rgb", format="jpeg"),
        },
    )
    egress = _make(cfg, _cam("head"), _cam("wrist"))
    node = _start(egress, fake_ros)
    _publish(egress, _rgb_packet("head"))  # only the head packet
    assert len(_pub_for(node, "/cam/head/compressed").published) == 1
    assert len(_pub_for(node, "/cam/wrist/compressed").published) == 0
    egress.stop()


# ----- colorized depth (depth modality + rgb format) -----


def test_depth_route_raw_still_publishes_float_image(fake_ros: dict[str, Any]) -> None:
    # A depth route on a depth format (32FC1) is unchanged: raw float32-meter Image, not colorized.
    cfg = ROS2ImagePluginConfig(
        async_publish=False,
        publish_camera_info=False,
        routes={"waist": ROS2ImageRoute(camera="waist", topic="/cam/waist/depth", modality="depth", format="32FC1")},
    )
    egress = _make(cfg, _cam("waist", data_types=["depth"]))
    node = _start(egress, fake_ros)
    pub = _pub_for(node, "/cam/waist/depth")
    assert pub.msg_type is Image

    egress.publish({("waist", "depth", 0): _depth_packet("waist", h=8, w=8)})
    msg = pub.published[0]
    assert msg.encoding == "32FC1"
    assert (msg.height, msg.width, msg.step) == (8, 8, 32)  # 4 bytes * w
    assert len(msg.data) == 8 * 8 * 4
    egress.stop()


# ----- latched CameraInfo (published once at start, not per-frame) -----


def test_camera_info_published_once_at_start_with_correct_k(fake_ros: dict[str, Any]) -> None:
    import math

    cfg = ROS2ImagePluginConfig(
        async_publish=False,
        publish_camera_info=True,
        routes={"head": ROS2ImageRoute(camera="head", topic="/cam/head/image", modality="rgb", format="rgb8")},
    )
    egress = _make(cfg, _cam("head", width=320, height=240, vertical_fov=60.0))
    node = _start(egress, fake_ros)
    # CameraInfo topic is the ROS-conventional sibling of the image topic (last segment -> camera_info).
    info_pub = _pub_for(node, "/cam/head/camera_info")
    # Published exactly once, during start() — before any frame.
    assert len(info_pub.published) == 1
    info = info_pub.published[0]
    assert (info.width, info.height) == (320, 240)
    f = (240 / 2.0) / math.tan(math.radians(60.0) / 2.0)
    assert info.k[0] == pytest.approx(f) and info.k[4] == pytest.approx(f)
    assert info.k[2] == pytest.approx(159.5) and info.k[5] == pytest.approx(119.5)

    # A frame must NOT add another CameraInfo (it is static/latched, off the per-frame path).
    _publish(egress, _rgb_packet("head", h=240, w=320))
    assert len(info_pub.published) == 1
    egress.stop()


# ----- teardown -----


def test_stop_tears_down_cleanly(fake_ros: dict[str, Any]) -> None:
    cfg = ROS2ImagePluginConfig(
        async_publish=False,
        publish_camera_info=False,
        routes={"head": ROS2ImageRoute(camera="head", topic="/cam/head", modality="rgb", format="jpeg")},
    )
    egress = _make(cfg, _cam("head"))
    node = _start(egress, fake_ros)
    executor = egress._executor
    egress.stop()  # must not raise; clears node/executor/publishers
    assert executor.shutdown_count == 1
    assert executor.node is None
    assert node.destroy_count == 1
    assert egress._node is None
    assert egress._publishers == {}
