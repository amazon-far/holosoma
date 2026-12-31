# Copyright 2026 Amazon.com, Inc. or its affiliates. All Rights Reserved.

"""Unit tests for camera-config validators (pure, no simulator).

Per-camera checks run at ``CameraSensorConfig`` construction; the cross-camera Warp render-flag
check is :func:`validate_camera_dict`, called at the CLI boundary that assembles the ``--sensor``
dict.
"""

from __future__ import annotations

import math
from dataclasses import asdict, replace
from typing import Any

import pytest

from holosoma.config_types.sensor import (
    ISAACSIM_FISHEYE_PROJECTION_TYPES,
    CameraIntrinsicsConfig,
    CameraSensorConfig,
    CustomLidarRayPatternConfig,
    GridLidarRayPatternConfig,
    IsaacSimCameraConfig,
    IsaacSimFisheyeConfig,
    IsaacSimLidarConfig,
    LidarBodyFilterConfig,
    LidarRayPatternConfig,
    LidarSensorConfig,
    MountKind,
    MujocoCameraConfig,
    MujocoLidarConfig,
    RaycastTargetsConfig,
    SensorMountConfig,
    validate_camera_dict,
)
from holosoma.simulator.shared.lidar_sensor import (
    CustomLidarPatternProvider,
    GridLidarPatternProvider,
)
from holosoma.utils.simulator_config import SimulatorType

pytestmark = pytest.mark.no_sim


def _cam(
    *,
    target_kind: MountKind = "robot_link",
    target: str = "pelvis",
    mujoco: MujocoCameraConfig | None = None,
) -> CameraSensorConfig:
    backend_config: dict[str, Any] = {} if mujoco is None else {"mujoco": mujoco}
    return CameraSensorConfig(
        mount=SensorMountConfig(target_kind=target_kind, target=target),
        data_types=["rgb"],
        **backend_config,
    )


def test_actor_mount_named_robot_rejected() -> None:
    # The robot is addressed via target_kind="robot_link", never as an actor named "robot".
    with pytest.raises(ValueError, match="use target_kind='robot_link'"):
        _cam(target_kind="actor", target="robot")


def test_actor_mount_other_name_allowed() -> None:
    _cam(target_kind="actor", target="panel")  # must not raise


def test_conflicting_warp_render_flag_rejected() -> None:
    # use_shadows is global to the shared Warp render context; cameras setting it differently are
    # rejected.
    a = _cam(mujoco=MujocoCameraConfig(use_shadows=True))
    b = _cam(mujoco=MujocoCameraConfig(use_shadows=False))
    with pytest.raises(ValueError, match="render flag 'use_shadows'"):
        validate_camera_dict({"a": a, "b": b})


def test_agreeing_warp_render_flag_allowed() -> None:
    a = _cam(mujoco=MujocoCameraConfig(use_shadows=True))
    b = _cam(mujoco=MujocoCameraConfig(use_shadows=True))
    validate_camera_dict({"a": a, "b": b})  # agreement is fine


def test_none_warp_render_flag_imposes_no_constraint() -> None:
    # One camera sets the flag, the other leaves it None: no conflict.
    a = _cam(mujoco=MujocoCameraConfig(use_textures=False))
    b = _cam()  # default sub-config leaves use_textures unset
    validate_camera_dict({"a": a, "b": b})  # must not raise


def test_isaacsim_defaults_match_native_lens_defaults() -> None:
    config = IsaacSimCameraConfig()
    assert config.focal_length == 24.0
    assert config.f_stop == 0.0
    assert config.focus_distance == 400.0
    assert config.fisheye.nominal_width == 1936.0
    assert config.fisheye.nominal_height == 1216.0
    assert config.fisheye.optical_centre_x == 970.94244
    assert config.fisheye.optical_centre_y == 600.37482
    assert config.fisheye.max_fov == 200.0
    assert config.fisheye.polynomial_b == 0.00245


def test_camera_backend_configs_reject_none() -> None:
    mount = SensorMountConfig(target_kind="robot_link", target="pelvis")
    with pytest.raises(ValueError, match="isaacsim"):
        CameraSensorConfig(mount=mount, isaacsim=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="mujoco"):
        CameraSensorConfig(mount=mount, mujoco=None)  # type: ignore[arg-type]


@pytest.mark.parametrize("projection_type", ISAACSIM_FISHEYE_PROJECTION_TYPES)
def test_isaacsim_fisheye_projection_and_calibration_allowed(projection_type: str) -> None:
    config = IsaacSimCameraConfig(
        projection_type=projection_type,  # type: ignore[arg-type]
        fisheye=IsaacSimFisheyeConfig(
            nominal_width=1920.0,
            nominal_height=1080.0,
            optical_centre_x=960.0,
            optical_centre_y=540.0,
            max_fov=220.0,
            polynomial_a=0.01,
            polynomial_b=0.002,
        ),
    )
    assert config.projection_type == projection_type
    assert config.fisheye.max_fov == 220.0


def test_isaacsim_pinhole_allows_dormant_fisheye_calibration() -> None:
    config = IsaacSimCameraConfig(fisheye=IsaacSimFisheyeConfig(max_fov=180.0, polynomial_b=0.25))
    assert config.projection_type == "pinhole"
    assert config.fisheye.max_fov == 180.0
    assert config.fisheye.polynomial_b == 0.25


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("focal_length", 0.0),
        ("focus_distance", math.inf),
        ("f_stop", -1.0),
    ],
)
def test_isaacsim_lens_values_must_be_valid(field: str, value: float) -> None:
    kwargs: dict[str, Any] = {field: value}
    with pytest.raises(ValueError, match=field):
        IsaacSimCameraConfig(**kwargs)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("nominal_width", -1.0),
        ("nominal_height", 0.0),
        ("optical_centre_x", math.nan),
        ("max_fov", 361.0),
        ("polynomial_f", math.inf),
    ],
)
def test_isaacsim_fisheye_values_must_be_valid(field: str, value: float) -> None:
    kwargs: dict[str, Any] = {field: value}
    with pytest.raises(ValueError, match=field):
        IsaacSimFisheyeConfig(**kwargs)


def test_lidar_range_and_pattern_validation() -> None:
    mount = SensorMountConfig(target_kind="robot_link", target="pelvis")
    assert CameraSensorConfig(mount=mount).depth_clipping_behavior == "none"
    assert CameraSensorConfig(mount=mount, depth_clipping_behavior="max").depth_clipping_behavior == "max"
    assert CameraSensorConfig(mount=mount, depth_clipping_behavior="zero").depth_clipping_behavior == "zero"
    assert LidarSensorConfig(mount=mount).range_clipping_behavior == "none"
    lidar = LidarSensorConfig(
        mount=mount,
        near=0.2,
        far=20.0,
        range_clipping_behavior="max",
        pattern=GridLidarRayPatternConfig(
            horizontal_angles=[-90.0, 0.0, 90.0],
            vertical_angles=[-10.0, 10.0],
        ),
    )
    validate_camera_dict({"camera": _cam()})
    assert lidar.range_clipping_behavior == "max"
    assert LidarSensorConfig(mount=mount, range_clipping_behavior="zero").range_clipping_behavior == "zero"

    with pytest.raises(ValueError, match="far"):
        LidarSensorConfig(mount=mount, near=1.0, far=1.0)
    with pytest.raises(ValueError, match="range_clipping_behavior"):
        LidarSensorConfig(mount=mount, range_clipping_behavior="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="depth_clipping_behavior"):
        CameraSensorConfig(mount=mount, depth_clipping_behavior="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="horizontal_fov"):
        GridLidarRayPatternConfig(horizontal_fov=[0.0, 361.0])
    with pytest.raises(ValueError, match="zero vector"):
        CustomLidarRayPatternConfig(ray_directions=[[0.0, 0.0, 0.0]])


def test_isaacsim_depth_clipping_must_use_backend_independent_field() -> None:
    mount = SensorMountConfig(target_kind="robot_link", target="pelvis")
    with pytest.raises(ValueError, match="depth_clipping_behavior"):
        CameraSensorConfig(
            mount=mount,
            data_types=["depth"],
            isaacsim={"depth_clipping_behavior": "max"},  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    ("near", "far"),
    [
        (-0.1, 1.0),
        (1.0, 1.0),
        (2.0, 1.0),
        (math.nan, 1.0),
        (0.1, math.inf),
    ],
)
def test_camera_range_bounds_must_be_finite_and_ordered(near: float, far: float) -> None:
    with pytest.raises(ValueError, match="near|far"):
        CameraSensorConfig(mount=SensorMountConfig(target_kind="robot_link", target="pelvis"), near=near, far=far)


@pytest.mark.parametrize(
    ("near", "far"),
    [
        (-0.1, 1.0),
        (1.0, 1.0),
        (2.0, 1.0),
        (math.nan, 1.0),
        (0.1, math.inf),
    ],
)
def test_lidar_range_bounds_must_be_finite_and_ordered(near: float, far: float) -> None:
    # Load-bearing for clip_sensor_ranges, which dropped its own isfinite pass on the grounds that
    # these bounds are finite: with far=inf the bare interval test reports a +inf miss as a hit.
    # The camera half of that guarantee is covered above; this is the LiDAR half.
    with pytest.raises(ValueError, match="near|far"):
        LidarSensorConfig(mount=SensorMountConfig(target_kind="robot_link", target="pelvis"), near=near, far=far)


@pytest.mark.parametrize(
    ("intrinsics", "expected"),
    [
        (None, (100.0, 100.0, 99.5, 49.5)),
        (CameraIntrinsicsConfig(fx=90.0, fy=110.0, cx=96.0, cy=55.0), (90.0, 110.0, 96.0, 55.0)),
    ],
)
def test_camera_intrinsics_override_vertical_fov(
    intrinsics: CameraIntrinsicsConfig | None, expected: tuple[float, float, float, float]
) -> None:
    fov = 2.0 * math.degrees(math.atan(0.5))  # (height / 2) / tan(fov / 2) == 100 px
    camera = CameraSensorConfig(
        mount=SensorMountConfig(target_kind="world"), width=200, height=100, vertical_fov=fov, intrinsics=intrinsics
    )
    assert camera.pinhole_intrinsics() == pytest.approx(expected)
    assert camera.vertical_fov == pytest.approx(math.degrees(2.0 * math.atan(50.0 / expected[1])))


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"isaacsim": IsaacSimCameraConfig(projection_type="fisheyePolynomial")}, "projection_type='pinhole'"),
        ({"width": 64}, "outside the 64x128 image"),
    ],
)
def test_camera_intrinsics_need_pinhole_projection_at_render_size(overrides: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        CameraSensorConfig(
            mount=SensorMountConfig(target_kind="world"),
            intrinsics=CameraIntrinsicsConfig(fx=90.0, fy=90.0, cx=100.0, cy=64.0),
            **overrides,
        )


@pytest.mark.parametrize("values", [(0.0, 90.0, 64.0, 64.0), (90.0, -1.0, 64.0, 64.0), (90.0, 90.0, math.nan, 64.0)])
def test_camera_intrinsics_values_must_be_valid(values: tuple[float, float, float, float]) -> None:
    fx, fy, cx, cy = values
    with pytest.raises(ValueError, match="CameraIntrinsicsConfig"):
        CameraIntrinsicsConfig(fx=fx, fy=fy, cx=cx, cy=cy)


@pytest.mark.parametrize("vertical_fov", [0.0, 180.0, -1.0, math.nan, math.inf])
def test_camera_vertical_fov_must_be_finite_and_perspective_safe(vertical_fov: float) -> None:
    with pytest.raises(ValueError, match="vertical_fov"):
        CameraSensorConfig(
            mount=SensorMountConfig(target_kind="robot_link", target="pelvis"),
            vertical_fov=vertical_fov,
        )


def test_explicit_lidar_pattern_organized_shape_validation() -> None:
    pattern = CustomLidarRayPatternConfig(
        ray_directions=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        organized_shape=[1, 2],
    )
    assert pattern.organized_shape == [1, 2]
    with pytest.raises(ValueError, match="organized_shape"):
        CustomLidarRayPatternConfig(
            ray_directions=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            organized_shape=[2, 2],
        )


@pytest.mark.parametrize(
    ("pattern", "provider_cls", "publish_hz", "expected_shape"),
    [
        (
            GridLidarRayPatternConfig(horizontal_angles=[0.0, 90.0], vertical_angles=[-10.0, 10.0]),
            GridLidarPatternProvider,
            20.0,
            (2, 2),
        ),
        (
            CustomLidarRayPatternConfig(ray_directions=[[0.0, 0.0, -1.0]], organized_shape=[1, 1]),
            CustomLidarPatternProvider,
            20.0,
            (1, 1),
        ),
    ],
)
def test_lidar_pattern_config_selects_its_runtime_provider(
    pattern: LidarRayPatternConfig,
    provider_cls: Any,
    publish_hz: float,
    expected_shape: tuple[int, int],
) -> None:
    selected_cls = pattern.get_provider_cls()
    assert selected_cls is provider_cls
    provider = selected_cls(pattern, device="cpu", publish_hz=publish_hz)
    assert provider.pattern_at(0.0).directions.shape == (expected_shape[0] * expected_shape[1], 3)
    assert (provider.height, provider.width) == expected_shape


def test_isaacsim_lidar_mesh_paths_must_not_be_empty() -> None:
    assert IsaacSimLidarConfig().mesh_prim_paths is None
    with pytest.raises(ValueError, match="mesh_prim_paths"):
        IsaacSimLidarConfig(mesh_prim_paths=[])
    explicit = LidarSensorConfig(
        mount=SensorMountConfig(target_kind="world"),
        body_filter=LidarBodyFilterConfig(target_kind="actor", target="shell"),
        isaacsim=IsaacSimLidarConfig(mesh_prim_paths=["/World/ground"]),
    )
    assert explicit.targets is not None
    assert explicit.targets.isaacsim is not None
    assert explicit.targets.isaacsim.include_prim_paths == ("/World/ground",)
    assert {"body_filter", "isaacsim", "mujoco"}.isdisjoint(asdict(explicit))


def test_mujoco_lidar_query_filters_are_validated() -> None:
    assert MujocoLidarConfig().geom_groups == [True, True, True, False, False, False]
    with pytest.raises(ValueError, match="six group"):
        MujocoLidarConfig(geom_groups=[True] * 5)


def test_lidar_body_filter_is_backend_neutral_and_validated() -> None:
    mount = SensorMountConfig(target_kind="world")
    assert LidarSensorConfig(mount=mount).ray_targets("mujoco").exclude == ("mount",)
    assert LidarBodyFilterConfig(target_kind="none").target == ""
    robot = LidarBodyFilterConfig(target_kind="robot")
    assert LidarSensorConfig(mount=mount, body_filter=robot).ray_targets("mujoco").exclude == ("robot",)
    explicit = LidarBodyFilterConfig(target_kind="robot_link", target="head_link")
    assert LidarSensorConfig(mount=mount, body_filter=explicit).ray_targets("mujoco").exclude == (
        "robot_link:head_link",
    )
    with pytest.raises(ValueError, match="must be empty"):
        LidarBodyFilterConfig(target_kind="mount", target="head_link")
    with pytest.raises(ValueError, match="must be empty"):
        LidarBodyFilterConfig(target_kind="robot", target="head_link")
    with pytest.raises(ValueError, match="non-empty name"):
        LidarBodyFilterConfig(target_kind="actor", target=" ")


@pytest.mark.parametrize(
    ("camera_kwargs", "isaacsim_kwargs", "match"),
    [
        ({"data_types": ["rgb", "depth"]}, {"renderer": "raycast"}, "data_types"),
        ({"mount": SensorMountConfig(target_kind="world")}, {"renderer": "raycast"}, "robot links"),
        ({}, {"renderer": "raycast", "projection_type": "fisheyePolynomial"}, "projection_type"),
        ({}, {"renderer": "raycast", "f_stop": 1.0}, "f_stop"),
        ({}, {"renderer": "raycast", "mesh_prim_paths": []}, "mesh_prim_paths"),
    ],
)
def test_isaacsim_raycast_camera_rejects_unsupported_settings(
    camera_kwargs: dict[str, Any], isaacsim_kwargs: dict[str, Any], match: str
) -> None:
    fields: dict[str, Any] = {
        "mount": SensorMountConfig(target_kind="robot_link", target="pelvis"),
        "data_types": ["depth"],
        **camera_kwargs,
    }
    with pytest.raises(ValueError, match=match):
        CameraSensorConfig(isaacsim=IsaacSimCameraConfig(**isaacsim_kwargs), **fields)


# The camera-frame sink fields (cameras/modalities/record_video/...) live on CameraVizPluginConfig;
# their validation is covered in config_types/tests/test_plugin_egress_config.py.


def test_camera_intrinsics_from_mujoco_invert_the_compiled_calibration() -> None:
    mujoco = pytest.importorskip("mujoco")
    spec = mujoco.MjSpec()
    spec.worldbody.add_camera(
        resolution=[640, 400], sensor_size=[0.0096, 0.006], focal_pixel=[224.0, 236.0], principal_pixel=[12.0, -7.5]
    )
    model = spec.compile()

    intrinsics = CameraIntrinsicsConfig.from_mujoco(
        model.cam_intrinsic[0][:2], model.cam_intrinsic[0][2:], model.cam_sensorsize[0], 640, 400
    )
    assert (intrinsics.fx, intrinsics.fy, intrinsics.cx, intrinsics.cy) == pytest.approx(
        (224.0, 236.0, 319.5 - 12.0, 199.5 + 7.5)
    )


def test_camera_intrinsics_mujoco_round_trip() -> None:
    intrinsics = CameraIntrinsicsConfig(fx=224.0, fy=236.0, cx=307.5, cy=207.0)
    assert CameraIntrinsicsConfig.from_mujoco(*intrinsics.to_mujoco(640, 400), 640, 400) == intrinsics


@pytest.mark.parametrize(
    ("simulator_type", "isaacsim"),
    [
        (SimulatorType.MUJOCO, IsaacSimCameraConfig()),
        (SimulatorType.ISAACSIM, IsaacSimCameraConfig(renderer="raycast")),
    ],
)
def test_rendered_pinhole_intrinsics_are_configured_ones_off_isaac_rtx(
    simulator_type: SimulatorType, isaacsim: IsaacSimCameraConfig
) -> None:
    camera = CameraSensorConfig(
        mount=SensorMountConfig(target_kind="robot_link", target="pelvis"),
        width=320,
        height=240,
        data_types=["depth"],
        intrinsics=CameraIntrinsicsConfig(fx=300.0, fy=260.0, cx=150.0, cy=110.0),
        isaacsim=isaacsim,
    )
    assert camera.rendered_pinhole_intrinsics(simulator_type) == (300.0, 260.0, 150.0, 110.0)


def test_ray_targets_expand_mount_and_remove_exclusions_before_casting() -> None:
    targets = RaycastTargetsConfig(include=("robot", "actor:floor"), exclude=("mount", "actor:screen"))
    attached = targets.for_mount(SensorMountConfig(target="pelvis"))
    geometry = {"robot": (0, 1), "robot_link:pelvis": (0,), "actor:screen": (2,), "actor:floor": (3,)}
    assert attached.select(lambda: range(4), geometry.__getitem__) == (1, 3)
    on_actor = targets.for_mount(SensorMountConfig(target_kind="actor", target="fixture"))
    assert on_actor.exclude == ("actor_root:fixture", "actor:screen")
    assert targets.for_mount(SensorMountConfig(target_kind="world")).select(lambda: range(4), geometry.__getitem__) == (
        0,
        1,
        3,
    )
    with pytest.raises(ValueError, match="mounted sensor"):
        targets.select(lambda: range(4), geometry.__getitem__)


def test_legacy_lidar_targets_preserve_each_backend_selection() -> None:
    lidar = LidarSensorConfig(
        mount=SensorMountConfig(target_kind="actor", target="fixture"),
        body_filter=LidarBodyFilterConfig(target_kind="actor", target="cover"),
        isaacsim=IsaacSimLidarConfig(mesh_prim_paths=["/World/cover/mesh"]),
    )
    assert lidar.ray_targets("mujoco").exclude == ("actor_root:cover",)
    isaacsim = lidar.ray_targets("isaacsim")
    assert isaacsim.exclude == ()
    assert isaacsim.isaacsim is not None and isaacsim.isaacsim.include_prim_paths == ("/World/cover/mesh",)

    updated = replace(lidar, body_filter=LidarBodyFilterConfig(target_kind="robot"))
    assert updated.ray_targets("mujoco").exclude == ("robot",)
    updated_isaacsim = updated.ray_targets("isaacsim")
    assert updated_isaacsim.exclude == () and updated_isaacsim.isaacsim == isaacsim.isaacsim
    assert replace(updated) == updated

    automatic = replace(lidar, isaacsim=IsaacSimLidarConfig())
    assert automatic.ray_targets("isaacsim").exclude == ("actor:cover",)
    assert automatic.ray_targets("isaacsim").isaacsim is None
    assert automatic.ray_targets("mujoco").exclude == ("actor_root:cover",)
