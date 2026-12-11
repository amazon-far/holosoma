# mypy: disable-error-code="attr-defined,possibly-undefined"
"""ROS2 PointCloud2 message tests using isolated fake ROS modules."""

from __future__ import annotations

import os
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest

from holosoma.config_types.plugin import ROS2PointCloudPluginConfig, ROS2PointCloudRoute
from holosoma.config_types.sensor import GridLidarRayPatternConfig, LidarSensorConfig, SensorMountConfig
from holosoma.hooks import Phase
from holosoma.simulator.plugins.lidar_consumer import PointCloudPacket
from holosoma.simulator.plugins.ros2 import ros2_pointcloud_plugin
from holosoma.simulator.plugins.ros2.ros2_pointcloud_plugin import ROS2PointCloudPlugin
from holosoma.simulator.plugins.tests._fake_ros2 import (
    FakeNode,
    FakePublisher,
    NoopExecutor,
    NoopThread,
    Time,
    install_fake_ros2,
)
from holosoma.simulator.plugins.tests._task import FakeLidarSimulator, plugin_task
from holosoma.utils.safe_torch_import import torch

pytestmark = pytest.mark.no_sim


def _make_simulator(*, include_rear_lidar: bool = False) -> FakeLidarSimulator:
    lidars = {
        "lidar": LidarSensorConfig(
            mount=SensorMountConfig(target_kind="robot_link", target="pelvis"),
            pattern=GridLidarRayPatternConfig(horizontal_angles=[0.0, 90.0]),
            update_decimation=2,
        )
    }
    if include_rear_lidar:
        lidars["rear_lidar"] = LidarSensorConfig(
            mount=SensorMountConfig(target_kind="robot_link", target="pelvis"),
            pattern=GridLidarRayPatternConfig(horizontal_angles=[180.0]),
            update_decimation=2,
        )
    return FakeLidarSimulator(lidars)


class _PointField:
    FLOAT32 = 7

    def __init__(self, *, name: str, offset: int, datatype: int, count: int) -> None:
        self.name = name
        self.offset = offset
        self.datatype = datatype
        self.count = count


class _PointCloud2:
    def __init__(self) -> None:
        self.header = SimpleNamespace(stamp=Time(), frame_id="")
        self.height = 0
        self.width = 0
        self.fields: list[_PointField] = []
        self.is_bigendian = False
        self.point_step = 0
        self.row_step = 0
        self.data = b""
        self.is_dense = False


@pytest.fixture
def fake_ros(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    holder = install_fake_ros2(monkeypatch, ros2_pointcloud_plugin, PointCloud2=_PointCloud2, PointField=_PointField)
    holder["PointCloud2"] = _PointCloud2
    return holder


def _start_plugin(
    fake_ros: dict[str, Any],
    *,
    frame_id: str | None = "lidar_link",
    qos: str = "best_effort",
    async_publish: bool | None = False,
) -> tuple[ROS2PointCloudPlugin, FakePublisher]:
    route = ROS2PointCloudRoute(lidar="lidar", topic="/scan", frame_id=frame_id)
    kwargs: dict[str, Any] = {} if async_publish is None else {"async_publish": async_publish}
    config = ROS2PointCloudPluginConfig(qos=qos, routes={"scan": route}, **kwargs)
    plugin = cast("ROS2PointCloudPlugin", config.get_cls()(config, plugin_task(_make_simulator())))
    plugin.start()
    publisher = cast("FakeNode", fake_ros["node"]).publishers[0]
    return plugin, publisher


def _assert_finite_and_nan_cloud(msg: Any, points: np.ndarray[Any, Any], float32: int) -> None:
    """Assert ``msg`` is the 1x2 xyz cloud of ``points`` (one finite row, one NaN row) stamped 2.25 s."""
    assert (msg.header.stamp.sec, msg.header.stamp.nanosec) == (2, 250_000_000)
    assert (msg.height, msg.width, msg.point_step, msg.row_step) == (1, 2, 12, 24)
    assert [(field.name, field.offset, field.datatype, field.count) for field in msg.fields] == [
        ("x", 0, float32, 1),
        ("y", 4, float32, 1),
        ("z", 8, float32, 1),
    ]
    decoded = np.frombuffer(msg.data, dtype="<f4").reshape(2, 3)
    assert np.array_equal(decoded[0], points[0])
    assert np.isnan(decoded[1]).all()
    assert not msg.is_dense


def test_node_teardown_is_ordered_before_the_shared_context_shutdown(fake_ros: dict[str, Any]) -> None:
    route = ROS2PointCloudRoute(lidar="lidar", topic="/scan", frame_id="lidar_link")
    config = ROS2PointCloudPluginConfig(routes={"scan": route})
    simulator = _make_simulator()
    plugin = cast("ROS2PointCloudPlugin", config.get_cls()(config, plugin_task(simulator)))

    order = simulator.hooks.names(Phase.CLOSE)

    assert order.index(f"{type(plugin).__name__}.stop") < order.index("ros2.runtime.close")


def test_publishes_xyz_cloud_with_sim_stamp_and_field_metadata(fake_ros: dict[str, Any]) -> None:
    plugin, publisher = _start_plugin(fake_ros)
    assert publisher.msg_type is fake_ros["PointCloud2"]
    assert publisher.topic == "/scan"

    points = np.array(
        [[1.0, 2.0, 3.0], [float("nan"), float("nan"), float("nan")]],
        dtype=np.float32,
    )
    packet = PointCloudPacket(
        lidar="lidar",
        env_id=0,
        points=points,
        sim_time=2.25,
        height=1,
        width=2,
    )
    plugin.publish({packet.key: packet})

    msg = publisher.published[0]
    _assert_finite_and_nan_cloud(msg, points, _PointField.FLOAT32)
    assert msg.header.frame_id == "lidar_link"
    assert not msg.is_bigendian
    plugin.stop()


def test_constructs_real_sensor_msgs_pointcloud2_when_ros_is_installed() -> None:
    """Exercise the real generated ROS message classes without starting DDS or a simulator."""
    try:
        from builtin_interfaces import msg as builtin_interfaces
        from sensor_msgs import msg as sensor_msgs
    except ImportError:
        if os.environ.get("HOLOSOMA_REQUIRE_ROS2_POINTCLOUD_TEST") == "1":
            pytest.fail("strict ROS2 PointCloud2 test requires builtin_interfaces.msg and sensor_msgs.msg")
        pytest.skip("ROS2 generated Python message packages are not installed")
    publisher = FakePublisher(sensor_msgs.PointCloud2, "/scan", qos=None)
    plugin = object.__new__(ROS2PointCloudPlugin)
    plugin._PointCloud2 = sensor_msgs.PointCloud2
    plugin._PointField = sensor_msgs.PointField
    plugin._publishers = {"/scan": publisher}
    route = ROS2PointCloudRoute(lidar="lidar", topic="/scan", frame_id="lidar_link")
    packet = PointCloudPacket(
        lidar="lidar",
        env_id=0,
        points=np.array([[1.0, 2.0, 3.0], [np.nan, np.nan, np.nan]], dtype=np.float32),
        sim_time=2.25,
        height=1,
        width=2,
    )

    plugin._publish_encoded(route, packet, plugin._encode(route, packet))

    assert len(publisher.published) == 1
    msg = publisher.published[0]
    assert isinstance(msg, sensor_msgs.PointCloud2)
    assert isinstance(msg.header.stamp, builtin_interfaces.Time)
    _assert_finite_and_nan_cloud(msg, packet.points, sensor_msgs.PointField.FLOAT32)


def test_route_transform_rotates_and_translates_points_into_frame(fake_ros: dict[str, Any]) -> None:
    route = ROS2PointCloudRoute(
        lidar="lidar",
        topic="/scan",
        frame_id="mid360_link",
        point_rotation=[0.5000005, 0.5000005, -0.5000005, -0.5000005],
        point_translation=[1.0, 2.0, 3.0],
    )
    config = ROS2PointCloudPluginConfig(async_publish=False, routes={"scan": route})
    plugin = cast("ROS2PointCloudPlugin", config.get_cls()(config, plugin_task(_make_simulator())))
    plugin.start()
    packet = PointCloudPacket(
        lidar="lidar",
        env_id=0,
        points=np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [np.nan, np.nan, np.nan],
            ],
            dtype=np.float32,
        ),
        sim_time=2.25,
        height=1,
        width=4,
    )

    plugin.publish({packet.key: packet})

    msg = cast("FakeNode", fake_ros["node"]).publishers[0].published[0]
    points = np.frombuffer(msg.data, dtype="<f4").reshape(4, 3)
    np.testing.assert_allclose(
        points[:3],
        [
            [1.0, 1.0, 3.0],
            [1.0, 2.0, 4.0],
            [0.0, 2.0, 3.0],
        ],
        atol=1e-6,
    )
    assert np.isnan(points[3]).all()
    assert msg.header.frame_id == "mid360_link"
    assert not msg.is_dense
    plugin.stop()


def test_fans_out_one_fresh_scan_to_every_configured_route(fake_ros: dict[str, Any]) -> None:
    routes = {
        "primary": ROS2PointCloudRoute(lidar="lidar", topic="/lidar/points", frame_id="lidar"),
        "debug": ROS2PointCloudRoute(lidar="lidar", topic="/debug/lidar/points", frame_id="lidar_debug"),
    }
    config = ROS2PointCloudPluginConfig(async_publish=False, routes=routes)
    plugin = cast("ROS2PointCloudPlugin", config.get_cls()(config, plugin_task(_make_simulator())))
    plugin.start()
    packet = PointCloudPacket(
        lidar="lidar",
        env_id=0,
        points=np.array([[1.0, 2.0, 3.0]], dtype=np.float32),
        sim_time=4.5,
        height=1,
        width=1,
    )

    plugin.publish({packet.key: packet})

    publishers = {publisher.topic: publisher for publisher in cast("FakeNode", fake_ros["node"]).publishers}
    assert set(publishers) == {"/lidar/points", "/debug/lidar/points"}
    for topic, frame_id in (("/lidar/points", "lidar"), ("/debug/lidar/points", "lidar_debug")):
        published = publishers[topic].published
        assert len(published) == 1
        assert published[0].header.frame_id == frame_id
        assert np.array_equal(np.frombuffer(published[0].data, dtype="<f4").reshape(1, 3), packet.points)
    plugin.stop()


def test_async_fanout_routes_each_lidar_packet_to_its_configured_topics(
    fake_ros: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    workers: list[Any] = []

    class _ImmediateWorker:
        def __init__(self, publish_fn: Any, *, maxlen: int, name: str) -> None:
            self.publish_fn = publish_fn
            self.started = False
            self.submitted: list[PointCloudPacket] = []
            workers.append(self)

        def start(self) -> None:
            self.started = True

        def submit(self, packet: PointCloudPacket) -> None:
            self.submitted.append(packet)
            self.publish_fn(packet)

        def stop(self) -> None:
            pass

    monkeypatch.setattr(ros2_pointcloud_plugin, "PublishWorker", _ImmediateWorker)
    routes = {
        "front": ROS2PointCloudRoute(
            lidar="lidar",
            topic="/front/points",
            frame_id="front_lidar",
            point_rotation=[0.5, 0.5, -0.5, -0.5],
        ),
        "front_debug": ROS2PointCloudRoute(lidar="lidar", topic="/front/debug", frame_id="front_debug"),
        "rear": ROS2PointCloudRoute(lidar="rear_lidar", topic="/rear/points", frame_id="rear_lidar"),
    }
    config = ROS2PointCloudPluginConfig(async_publish=True, routes=routes)
    plugin = cast(
        "ROS2PointCloudPlugin", config.get_cls()(config, plugin_task(_make_simulator(include_rear_lidar=True)))
    )
    plugin.start()
    front_packet = PointCloudPacket(
        lidar="lidar",
        env_id=0,
        points=np.array([[1.0, 2.0, 3.0]], dtype=np.float32),
        sim_time=4.5,
        height=1,
        width=1,
    )
    rear_packet = PointCloudPacket(
        lidar="rear_lidar",
        env_id=0,
        points=np.array([[-4.0, 5.0, -6.0]], dtype=np.float32),
        sim_time=4.5,
        height=1,
        width=1,
    )

    plugin.publish({front_packet.key: front_packet, rear_packet.key: rear_packet})

    assert len(workers) == 3
    assert all(worker.started for worker in workers)
    publishers = {publisher.topic: publisher for publisher in cast("FakeNode", fake_ros["node"]).publishers}
    expected = {
        "/front/points": (np.array([[-3.0, -1.0, 2.0]], dtype=np.float32), "front_lidar"),
        "/front/debug": (front_packet.points, "front_debug"),
        "/rear/points": (rear_packet.points, "rear_lidar"),
    }
    assert set(publishers) == set(expected)
    for topic, (points, frame_id) in expected.items():
        published = publishers[topic].published
        assert len(published) == 1
        assert published[0].header.frame_id == frame_id
        assert np.array_equal(np.frombuffer(published[0].data, dtype="<f4").reshape(1, 3), points)
    plugin.stop()


def test_default_frame_dense_cloud_timestamp_carry_and_idempotent_stop(fake_ros: dict[str, Any]) -> None:
    plugin, publisher = _start_plugin(fake_ros, frame_id=None, qos="reliable")
    packet = PointCloudPacket(
        lidar="lidar",
        env_id=0,
        points=np.array([[1.0, 2.0, 3.0]], dtype=np.float32),
        sim_time=1.999_999_999_6,
        height=1,
        width=1,
    )
    plugin.publish({packet.key: packet})

    msg = publisher.published[0]
    assert msg.header.frame_id == "lidar"
    assert (msg.header.stamp.sec, msg.header.stamp.nanosec) == (2, 0)
    assert msg.is_dense
    assert publisher.qos.reliability == "reliable"
    node = cast("FakeNode", fake_ros["node"])
    plugin.stop()
    plugin.stop()
    assert node.destroy_count == 1
    assert NoopExecutor.instances[0].shutdown_count == 1
    assert NoopThread.instances[0].join_count == 1


def test_frame_end_drives_lazy_start_publish_and_skips_non_due_scan(fake_ros: dict[str, Any]) -> None:
    route = ROS2PointCloudRoute(lidar="lidar", topic="/scan")
    config = ROS2PointCloudPluginConfig(async_publish=False, routes={"scan": route})
    sim = _make_simulator()
    points = torch.tensor([[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]])

    def _render_sensor() -> None:
        due = sim.sensor_manager.collect_lidars_due()
        if due:
            sim.sensor_manager.get_lidar("lidar").set_buffer("points", points)

    # Publish follows this handle, so replace the fake's placeholder rather than adding a second.
    sim.sensor_render_hook.remove()
    sim.sensor_render_hook = sim.hooks.add(Phase.FRAME_END, _render_sensor, name="sensors.render")
    plugin = cast("ROS2PointCloudPlugin", config.get_cls()(config, plugin_task(sim)))
    sim.hooks.emit(Phase.FRAME_END)
    publisher_node = cast("FakeNode", fake_ros["node"])
    publisher = publisher_node.publishers[0]
    assert len(publisher.published) == 1
    assert np.array_equal(
        np.frombuffer(publisher.published[0].data, dtype="<f4").reshape(2, 3),
        points[0].numpy(),
    )

    sim._time = 1.27
    sim.hooks.emit(Phase.FRAME_END)
    assert len(publisher.published) == 1

    sim._time = 1.29
    sim.hooks.emit(Phase.FRAME_END)
    assert fake_ros["node"] is publisher_node
    assert fake_ros["node_count"] == 1
    assert len(publisher.published) == 2
    plugin.stop()


def test_default_sync_route_encodes_and_publishes_without_worker(
    fake_ros: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    def reject_worker(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("synchronous publication must not create a worker")

    monkeypatch.setattr(ros2_pointcloud_plugin, "PublishWorker", reject_worker)
    plugin, publisher = _start_plugin(fake_ros, async_publish=None)
    assert not plugin.config.async_publish
    packet = PointCloudPacket(
        lidar="lidar",
        env_id=0,
        points=np.array([[7.0, 8.0, 9.0]], dtype=np.float32),
        sim_time=3.5,
        height=1,
        width=1,
    )
    plugin.publish({packet.key: packet})

    assert len(publisher.published) == 1
    assert np.array_equal(np.frombuffer(publisher.published[0].data, dtype="<f4"), packet.points.reshape(-1))
    plugin.stop()


def test_stop_retains_ros_resources_until_publish_workers_terminate(
    fake_ros: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    workers = []

    class _DelayedWorker:
        def __init__(self, publish_fn: Any, *, maxlen: int, name: str) -> None:
            self.allow_stop = False
            self.stop_calls = 0
            workers.append(self)

        def start(self) -> None:
            pass

        def submit(self, packet: PointCloudPacket) -> None:
            pass

        def stop(self) -> None:
            self.stop_calls += 1
            if not self.allow_stop:
                raise RuntimeError("worker did not stop")

    monkeypatch.setattr(ros2_pointcloud_plugin, "PublishWorker", _DelayedWorker)
    plugin, _ = _start_plugin(fake_ros, async_publish=True)
    node = cast("FakeNode", fake_ros["node"])
    executor = NoopExecutor.instances[0]
    spin_thread = NoopThread.instances[0]
    worker = workers[0]

    with pytest.raises(RuntimeError, match="worker did not stop"):
        plugin.stop()
    assert worker.stop_calls == 1
    assert cast("dict[str, Any]", plugin._workers) == {"/scan": worker}
    assert plugin._node is node
    assert plugin._executor is executor
    assert executor.shutdown_count == 0
    assert node.destroy_count == 0
    assert spin_thread.join_count == 0

    worker.allow_stop = True
    plugin.stop()
    assert worker.stop_calls == 2
    assert plugin._workers == {}
    assert plugin._node is None
    assert plugin._executor is None
    assert executor.shutdown_count == 1
    assert node.destroy_count == 1
    assert spin_thread.join_count == 1
