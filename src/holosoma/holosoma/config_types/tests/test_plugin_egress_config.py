"""Unit tests for camera-egress plugin config validators (pure, no simulator, no ROS).

Construction-time validation checks on the frozen pydantic dataclasses in
``config_types/plugin.py``. No rclpy is imported; ``get_cls`` is never touched.
Runtime behavior is covered by the consumer-hook/ROS tests in ``simulator/plugins/tests/``.
"""

from __future__ import annotations

from typing import Any

import pytest

from holosoma.config_types.plugin import (
    LidarVizPluginConfig,
    ROS2ImagePluginConfig,
    ROS2ImageRoute,
    ROS2OdometryPluginConfig,
    ROS2PointCloudPluginConfig,
    ROS2PointCloudRoute,
)

pytestmark = pytest.mark.no_sim


@pytest.mark.parametrize(
    ("field", "value"),
    [("jpeg_quality", 0), ("jpeg_quality", 101), ("queue_maxlen", 0), ("qos", "bogus"), ("env_id", -1)],
)
def test_image_plugin_fields_validated(field: str, value: Any) -> None:
    with pytest.raises(ValueError, match=field):
        ROS2ImagePluginConfig(routes={}, **{field: value})


def test_duplicate_topics_rejected() -> None:
    with pytest.raises(ValueError, match="duplicate topics"):
        ROS2ImagePluginConfig(
            routes={
                "a": ROS2ImageRoute(camera="a", topic="/same", modality="rgb", format="jpeg"),
                "b": ROS2ImageRoute(camera="b", topic="/same", modality="rgb", format="jpeg"),
            }
        )


def test_route_format_modality_mismatch_rejected() -> None:
    # rgb modality still requires an rgb format (a depth format has nothing to colorize).
    with pytest.raises(ValueError, match="needs an rgb format"):
        ROS2ImageRoute(camera="a", topic="/t", modality="rgb", format="32FC1")


def test_depth_route_accepts_rgb_format_for_colorization() -> None:
    # A depth route MAY pick an rgb format: it is colorized to RGB before encoding. Both a raw depth
    # format and a colorizing rgb format must construct cleanly.
    ROS2ImageRoute(camera="a", topic="/t", modality="depth", format="32FC1")
    ROS2ImageRoute(camera="a", topic="/t", modality="depth", format="jpeg", depth_colormap="turbo")


def test_route_depth_colormap_validated() -> None:
    with pytest.raises(ValueError, match="depth_colormap"):
        ROS2ImageRoute(camera="a", topic="/t", modality="depth", format="jpeg", depth_colormap="bogus")


def test_route_depth_range_validated() -> None:
    with pytest.raises(ValueError, match="depth_range"):
        ROS2ImageRoute(camera="a", topic="/t", modality="depth", format="jpeg", depth_range=[5.0, 1.0])
    with pytest.raises(ValueError, match="depth_range"):
        ROS2ImageRoute(camera="a", topic="/t", modality="depth", format="jpeg", depth_range=[1.0])


def test_route_requires_camera_and_topic() -> None:
    with pytest.raises(ValueError, match="non-empty camera"):
        ROS2ImageRoute(camera="", topic="/t", modality="rgb", format="jpeg")
    with pytest.raises(ValueError, match="non-empty topic"):
        ROS2ImageRoute(camera="a", topic="", modality="rgb", format="jpeg")


@pytest.mark.parametrize("value", [True, False, 2.0, b"50Hz", 0, "50"])
def test_odometry_rejects_invalid_rates_before_coercion(value: Any) -> None:
    with pytest.raises(ValueError, match="publish_every"):
        ROS2OdometryPluginConfig(publish_every=value)


@pytest.mark.parametrize(
    "value",
    [
        [0.0, float("nan"), 0.0],
        [0.0, float("inf"), 0.0],
    ],
)
def test_odometry_frame_transform_rejects_non_finite_position(value: list[float]) -> None:
    with pytest.raises(ValueError, match=r"position must contain .* finite values"):
        ROS2OdometryPluginConfig(position=value)


def test_pointcloud_route_and_plugin_validation() -> None:
    route = ROS2PointCloudRoute(lidar="scan", topic="/scan/points", frame_id="scan_link")
    assert route.frame_id == "scan_link"
    assert route.point_translation == [0.0, 0.0, 0.0]
    assert route.point_rotation == [1.0, 0.0, 0.0, 0.0]

    with pytest.raises(ValueError, match="non-empty sensor"):
        ROS2PointCloudRoute(lidar="", topic="/scan")
    with pytest.raises(ValueError, match="non-empty topic"):
        ROS2PointCloudRoute(lidar="scan", topic="")
    with pytest.raises(ValueError, match="point_translation"):
        ROS2PointCloudRoute(lidar="scan", topic="/scan", point_translation=[0.0, 0.0])
    with pytest.raises(ValueError, match="queue_maxlen"):
        ROS2PointCloudPluginConfig(queue_maxlen=0)
    with pytest.raises(ValueError, match="node_name"):
        ROS2PointCloudPluginConfig(node_name=" ")
    with pytest.raises(ValueError, match="duplicate topics"):
        ROS2PointCloudPluginConfig(
            routes={
                "a": ROS2PointCloudRoute(lidar="a", topic="/same"),
                "b": ROS2PointCloudRoute(lidar="b", topic="/same"),
            }
        )


@pytest.mark.parametrize("value", [[0.0, float("nan"), 0.0], [0.0, float("inf"), 0.0]])
def test_pointcloud_route_rejects_non_finite_translation(value: list[float]) -> None:
    with pytest.raises(ValueError, match="point_translation"):
        ROS2PointCloudRoute(lidar="scan", topic="/scan", point_translation=value)


def test_lidar_viz_validation() -> None:
    config = LidarVizPluginConfig(
        live_window=True,
        save_scans=True,
        env_ids=[0, 2],
        lidars=["front_scan"],
        point_size=3.0,
        max_points=None,
        view_elevation=15.0,
        view_azimuth=-45.0,
        save_dir="logs/scans",
    )
    assert config.lidars == ["front_scan"]

    with pytest.raises(ValueError, match="env_ids must be non-empty"):
        LidarVizPluginConfig(env_ids=[])
    with pytest.raises(ValueError, match="env_ids"):
        LidarVizPluginConfig(env_ids=[-1])
    with pytest.raises(ValueError, match="point_size"):
        LidarVizPluginConfig(point_size=0.0)
    with pytest.raises(ValueError, match="max_points"):
        LidarVizPluginConfig(max_points=0)
    with pytest.raises(ValueError, match="save_dir"):
        LidarVizPluginConfig(save_dir="")


@pytest.mark.parametrize("field", ["point_size", "view_elevation", "view_azimuth"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_lidar_viz_rejects_nonfinite_draw_options(field: str, value: float) -> None:
    with pytest.raises(ValueError, match=field):
        LidarVizPluginConfig(**{field: value})  # type: ignore[arg-type]
