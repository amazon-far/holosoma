# Copyright 2026 Amazon.com, Inc. or its affiliates. All Rights Reserved.

"""Camera, LiDAR, and contact sensor configuration types.

A mounted sensor is a read-only producer mounted onto an existing body (a robot link or a
spawned scene actor) that it follows.

Every mounted sensor uses the OpenGL/USD/MuJoCo optical frame: ``-Z`` forward and ``+Y`` up.
Contact sensors select collision bodies and report forces in world coordinates.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Sequence
from dataclasses import InitVar, field, replace
from typing import TYPE_CHECKING, Literal, TypeGuard, TypeVar, cast, get_args

import tyro
from pydantic import ConfigDict, model_validator
from pydantic.dataclasses import dataclass

from holosoma.config_types.frequency import DecimationLike, validate_decimation_like
from holosoma.config_types.value_types import UnitQuaternionWXYZ

if TYPE_CHECKING:
    from holosoma.simulator.shared.lidar_sensor import LidarPatternProvider
    from holosoma.utils.simulator_config import SimulatorType

# Reject unknown fields on every sensor config (a typo'd field fails at construction).
_FORBID_EXTRA = ConfigDict(extra="forbid")
_FORBID_EXTRA_WITH_PATTERN = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

# Camera data types. "rgb" and "depth" are implemented.
CameraDataType = Literal["rgb", "depth"]
CAMERA_DATA_TYPES = cast("tuple[CameraDataType, ...]", get_args(CameraDataType))

# Isaac Sim camera projections exposed by Isaac Lab's PinholeCameraCfg/FisheyeCameraCfg.
IsaacSimCameraProjectionType = Literal[
    "pinhole",
    "fisheyePolynomial",
    "fisheyeSpherical",
    "fisheyeKannalaBrandtK3",
    "fisheyeRadTanThinPrism",
    "omniDirectionalStereo",
]
ISAACSIM_FISHEYE_PROJECTION_TYPES = cast(
    "tuple[IsaacSimCameraProjectionType, ...]",
    tuple(value for value in get_args(IsaacSimCameraProjectionType) if value != "pinhole"),
)
# Isaac Sim camera renderers: the native RTX TiledCamera, or the shared Warp ray-cast depth camera.
IsaacSimCameraRenderer = Literal["rtx", "raycast"]
# The square-pixel focal length Isaac Sim RTX renders a non-square pinhole with, or "raise" to reject it.
IsaacSimNonSquarePixels = Literal["raise", "fy", "fx", "mean"]

_ISAACSIM_FISHEYE_POLYNOMIAL_FIELDS = (
    "polynomial_a",
    "polynomial_b",
    "polynomial_c",
    "polynomial_d",
    "polynomial_e",
    "polynomial_f",
)
ISAACSIM_FISHEYE_CONFIG_FIELDS = (
    "nominal_width",
    "nominal_height",
    "optical_centre_x",
    "optical_centre_y",
    "max_fov",
    *_ISAACSIM_FISHEYE_POLYNOMIAL_FIELDS,
)

# How a sensor represents a miss or a return outside its configured range.
NoReturnClippingBehavior = Literal["none", "max", "zero"]
DepthClippingBehavior = NoReturnClippingBehavior
LidarRangeClippingBehavior = NoReturnClippingBehavior

# MuJoCo exposes a six-entry mask; default LiDAR queries include authored visual groups 0-2.
DEFAULT_MUJOCO_LIDAR_GEOM_GROUPS = (True, True, True, False, False, False)

# Which body a sensor mounts on:
#   - "robot_link" resolves through the robot-only body index (find_rigid_body_indice).
#   - "actor" resolves a spawned scene/individual actor through the ObjectRegistry.
#   - "world" is a free-floating sensor fixed in each env's frame (no body to follow); ``target``
#     is unused. position/orientation are the pose in the per-env frame (env origin + offset), so
#     every env gets its own fixed sensor at the same relative spot.
MountKind = Literal["robot_link", "actor", "world"]

# Pixel memory layout of a transformed image. ``get_camera_data`` returns HWC
# (row-major, channel-last); "CHW" emits channel-first for torch vision policies.
ImageLayout = Literal["HWC", "CHW"]

# Output dtype/range of a transformed image:
#   - "native"     : passthrough, no scaling (rgb uint8 [0,255]; depth float32 meters).
#   - "float01"    : float32 in [0,1]  (rgb /255; depth normalized via depth_range).
#   - "float_pm1"  : float32 in [-1,1] (rgb /127.5-1; depth normalized then mapped to [-1,1]).
ImageScale = Literal["native", "float01", "float_pm1"]


@dataclass(frozen=True, config=_FORBID_EXTRA)
class ImageTransformConfig:
    """Transform applied to a camera obs term's frame, for visual policies.

    Applied after the ``get_camera_data`` read by ``apply_image_transform``, in a fixed order
    (resize, scale, layout, flatten). All defaults are no-ops, leaving the ``[N, H, W, C]`` frame
    untouched.
    """

    resize: list[int] | None = None
    """Target ``[H, W]`` in pixels; ``None`` keeps the native resolution. RGB uses bilinear,
    depth uses nearest."""

    layout: ImageLayout = "HWC"
    """Axis order of the (un-flattened) output (see :data:`ImageLayout`). Defaults to HWC.
    ``CHW`` for torch vision policies; also the serialization order when ``flatten``."""

    scale: ImageScale = "native"
    """Output dtype/range (see :data:`ImageScale`). Defaults to passthrough (rgb uint8,
    depth float32 meters)."""

    flatten: bool = False
    """Flatten the per-env image to a 1-D ``[N, C*H*W]`` vector (consumed by ``CNNWrapper`` via
    ``view(N, C, H, W)``). Requires ``layout="CHW"`` to match that reshape; ``False`` keeps the
    4-D image."""

    depth_range: list[float] | None = None
    """For depth under a float ``scale``: ``[min_m, max_m]`` mapped to the output range (``+inf``
    no-hit maps to the far end). Required when scaling depth to float; ignored for rgb and ``native``."""

    @model_validator(mode="after")
    def validate_transform(self) -> ImageTransformConfig:
        if self.resize is not None and (len(self.resize) != 2 or self.resize[0] <= 0 or self.resize[1] <= 0):
            raise ValueError(f"ImageTransformConfig.resize must be positive [H, W], got {self.resize}.")
        if self.flatten and self.layout != "CHW":
            raise ValueError(
                f"ImageTransformConfig.flatten requires layout='CHW' (the order CNNWrapper reshapes "
                f"back via view(N, C, H, W)); got layout='{self.layout}'."
            )
        if self.depth_range is not None and (len(self.depth_range) != 2 or self.depth_range[0] >= self.depth_range[1]):
            raise ValueError(
                f"ImageTransformConfig.depth_range must be [min_m, max_m] with min<max, got {self.depth_range}."
            )
        return self


@dataclass(frozen=True, config=_FORBID_EXTRA)
class IsaacSimFisheyeConfig:
    r"""Native Isaac Sim f-theta lens calibration.

    ``nominal_width`` / ``nominal_height`` define the pixel coordinate system for the optical
    center and radial polynomial. The coefficients map nominal pixel radius :math:`r` to ray angle
    :math:`\theta` in radians:

    .. math::
        \theta(r) = a + br + cr^2 + dr^3 + er^4 + fr^5

    ``max_fov`` clips the rendered angular extent. The entire calibration is ignored when
    :attr:`IsaacSimCameraConfig.projection_type` is ``"pinhole"``.
    """

    nominal_width: float = 1936.0
    """F-theta calibration width in pixels. Defaults to Isaac Lab's 1936."""

    nominal_height: float = 1216.0
    """F-theta calibration height in pixels. Defaults to Isaac Lab's 1216."""

    optical_centre_x: float = 970.94244
    """F-theta optical center x-coordinate in nominal pixels. Defaults to Isaac Lab's 970.94244."""

    optical_centre_y: float = 600.37482
    """F-theta optical center y-coordinate in nominal pixels. Defaults to Isaac Lab's 600.37482."""

    max_fov: float = 200.0
    """Maximum fisheye field of view in degrees. Defaults to Isaac Lab's 200."""

    polynomial_a: float = 0.0
    """Constant native f-theta polynomial coefficient."""

    polynomial_b: float = 0.00245
    """Linear native f-theta polynomial coefficient. Defaults to Isaac Lab's 0.00245."""

    polynomial_c: float = 0.0
    """Quadratic native f-theta polynomial coefficient."""

    polynomial_d: float = 0.0
    """Cubic native f-theta polynomial coefficient."""

    polynomial_e: float = 0.0
    """Quartic native f-theta polynomial coefficient."""

    polynomial_f: float = 0.0
    """Quintic native f-theta polynomial coefficient."""

    @model_validator(mode="after")
    def validate_calibration(self) -> IsaacSimFisheyeConfig:
        """Validate the native f-theta calibration."""
        positive_fields = ("nominal_width", "nominal_height")
        for attr in positive_fields:
            value = getattr(self, attr)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"IsaacSimFisheyeConfig.{attr} must be finite and > 0, got {value}.")
        for attr in ("optical_centre_x", "optical_centre_y"):
            value = getattr(self, attr)
            if not math.isfinite(value):
                raise ValueError(f"IsaacSimFisheyeConfig.{attr} must be finite, got {value}.")
        if not math.isfinite(self.max_fov) or not 0.0 < self.max_fov <= 360.0:
            raise ValueError(f"IsaacSimFisheyeConfig.max_fov must be finite and in (0, 360], got {self.max_fov}.")
        for attr in _ISAACSIM_FISHEYE_POLYNOMIAL_FIELDS:
            value = getattr(self, attr)
            if not math.isfinite(value):
                raise ValueError(f"IsaacSimFisheyeConfig.{attr} must be finite, got {value}.")
        return self


@dataclass(frozen=True, config=_FORBID_EXTRA)
class IsaacSimCameraConfig:
    """Isaac Sim camera renderer, projection, and lens settings.

    With ``projection_type="pinhole"``, :meth:`CameraSensorConfig.rendered_pinhole_intrinsics` determines
    the aperture and its offsets. Native fisheye projections ignore ``CameraSensorConfig.vertical_fov`` and
    use :attr:`fisheye` for their angular calibration.
    """

    renderer: IsaacSimCameraRenderer = "rtx"
    """``"rtx"`` renders with an RTX ``TiledCamera``. ``"raycast"`` ray casts depth with Warp against
    loaded scene geometry selected by :meth:`ray_targets` at its current poses: depth only,
    pinhole only, mounted on a link in the robot config's ``body_names``, no RTX render pass, and
    with ``sim.num_rerenders_on_reset`` above 0 only the reset or teleported envs are re-cast.
    Other backends ignore it and render the camera natively. Defaults to ``"rtx"``."""

    # Legacy Python constructor argument for an exact path selection.
    mesh_prim_paths: InitVar[tyro.conf.Suppress[list[str] | None]] = None

    projection_type: IsaacSimCameraProjectionType = "pinhole"
    """Native USD/RTX camera projection. Defaults to ``"pinhole"``."""

    focal_length: float = 24.0
    """Lens focal length in Isaac Lab camera units (centimeters). For pinhole, the aperture pair is
    derived from it to hit :meth:`CameraSensorConfig.rendered_pinhole_intrinsics`. Defaults to Isaac Lab's
    24.0."""

    f_stop: float = 0.0
    """Aperture f-stop. ``0.0`` disables depth of field; ``>0`` enables defocus blur."""

    focus_distance: float = 400.0
    """Focus distance in meters (only meaningful when ``f_stop`` > 0). Defaults to Isaac Lab's 400."""

    fisheye: IsaacSimFisheyeConfig = field(default_factory=IsaacSimFisheyeConfig)
    """F-theta calibration used by native fisheye projections and ignored for ``"pinhole"``."""

    non_square_pixels: IsaacSimNonSquarePixels = "raise"
    """The focal length RTX, which renders square pixels, uses for a pinhole whose ``fx`` and ``fy`` differ:
    ``"fy"`` keeps the vertical field of view exact, ``"fx"`` the horizontal one, and ``"mean"`` uses
    ``sqrt(fx * fy)``, splitting the scale error between them. ``"raise"`` renders at ``fy`` when ``fx`` is
    within 0.1% of it and rejects the camera otherwise. The principal point is exact in every mode, and
    ``CameraIntrinsics.pinhole`` reports the rendered focal length for both. Applies to RTX pinholes only."""

    targets: RaycastTargetsConfig | None = None
    """Select geometry for the local ray-cast depth renderer.

    Without a selection, the camera discovers the ground, spawned scene objects, and the whole robot.
    The camera's :attr:`CameraSensorConfig.near` clips geometry close to the mount, as for RTX.
    """

    def __post_init__(self, mesh_prim_paths: list[str] | None) -> None:
        _validate_mesh_prim_paths(mesh_prim_paths, "IsaacSimCameraConfig")
        if mesh_prim_paths is not None:
            paths = IsaacSimRaycastTargetsConfig(include_prim_paths=tuple(mesh_prim_paths))
            object.__setattr__(self, "targets", RaycastTargetsConfig(isaacsim=paths))

    def ray_targets(self) -> RaycastTargetsConfig:
        return self.targets or RaycastTargetsConfig()

    @model_validator(mode="after")
    def validate_lens(self) -> IsaacSimCameraConfig:
        """Validate native lens values."""
        for attr in ("focal_length", "focus_distance"):
            value = getattr(self, attr)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"IsaacSimCameraConfig.{attr} must be finite and > 0, got {value}.")
        if not math.isfinite(self.f_stop) or self.f_stop < 0.0:
            raise ValueError(f"IsaacSimCameraConfig.f_stop must be finite and >= 0, got {self.f_stop}.")
        if self.renderer == "raycast":
            if self.projection_type != "pinhole":
                raise ValueError(
                    f"IsaacSimCameraConfig.renderer='raycast' needs projection_type='pinhole', "
                    f"got '{self.projection_type}'."
                )
            if self.f_stop != 0.0:
                raise ValueError("IsaacSimCameraConfig.renderer='raycast' has no depth of field; set f_stop=0.")
        return self


@dataclass(frozen=True, config=_FORBID_EXTRA)
class MujocoCameraConfig:
    """MuJoCo-only camera knobs (``<camera>`` + Warp render context) beyond the agnostic core.

    The three appearance flags below are global to the Warp render context, not per-camera; cameras
    that set a given flag must agree (validated in :func:`validate_camera_dict`).
    ``None`` is unset (renderer default)."""

    use_shadows: bool | None = None
    """(Warp, global) Render shadows; ``None`` keeps the renderer default (off). Ignored by classic."""

    use_textures: bool | None = None
    """(Warp, global) Apply textures; ``None`` keeps the renderer default (on). Ignored by classic."""

    use_precomputed_rays: bool | None = None
    """(Warp, global) Precompute camera rays; set ``False`` to allow per-step intrinsics
    domain-randomization. ``None`` keeps the renderer default (True). Ignored by classic."""


@dataclass(frozen=True, config=_FORBID_EXTRA)
class CameraIntrinsicsConfig:
    """Calibrated pinhole intrinsics in pixels at the camera's ``width`` x ``height``.

    Follows the OpenCV and ROS convention: pixel centres sit at integer coordinates, ``u`` right and
    ``v`` down, so a centred camera has ``cx = (width - 1) / 2`` and ``cy = (height - 1) / 2``. Give
    them at the render size; to scale a calibration by ``s``, use ``f * s`` and ``(c + 0.5) * s - 0.5``.

    Isaac Sim RTX renders square pixels, at the focal length ``isaacsim.non_square_pixels`` selects; by
    default it accepts ``fx`` within 0.1% of ``fy`` and renders both as ``fy``. Isaac Lab may log that
    aperture offsets are unsupported, but RTX applies them. Isaac Lab's
    ``TiledCamera.data.intrinsic_matrices`` keeps a centred principal point, so read the rendered
    projection from :meth:`CameraSensorConfig.rendered_pinhole_intrinsics` or ``CameraIntrinsics.pinhole``."""

    fx: float
    """Horizontal focal length in pixels."""

    fy: float
    """Vertical focal length in pixels."""

    cx: float
    """Principal point column in pixels."""

    cy: float
    """Principal point row in pixels."""

    @model_validator(mode="after")
    def validate_intrinsics(self) -> CameraIntrinsicsConfig:
        """Require finite, positive focal lengths and a finite principal point."""
        if not all(math.isfinite(v) for v in (self.fx, self.fy, self.cx, self.cy)):
            raise ValueError(f"CameraIntrinsicsConfig values must be finite, got {self}.")
        if self.fx <= 0.0 or self.fy <= 0.0:
            raise ValueError(f"CameraIntrinsicsConfig focal lengths must be positive, got fx={self.fx}, fy={self.fy}.")
        return self

    @classmethod
    def from_mujoco(
        cls,
        focal: Sequence[float],
        principal: Sequence[float],
        sensor_size: Sequence[float],
        width: int,
        height: int,
    ) -> CameraIntrinsicsConfig:
        """The intrinsics of a MuJoCo camera's ``focal``, ``principal`` and ``sensorsize`` at ``width`` x ``height``.

        The three take any one length unit, as in MuJoCo; ``principal`` is MuJoCo's offset of the principal
        point from the sensor centre. The inverse of :meth:`to_mujoco`.
        """
        scale_x, scale_y = width / sensor_size[0], height / sensor_size[1]
        return cls(
            fx=focal[0] * scale_x,
            fy=focal[1] * scale_y,
            cx=(width - 1) / 2.0 - principal[0] * scale_x,
            cy=(height - 1) / 2.0 - principal[1] * scale_y,
        )

    def to_mujoco(
        self, width: int, height: int
    ) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
        """MuJoCo ``(focal, principal, sensor_size)`` in pixel units at ``width`` x ``height``.

        The inverse of :meth:`from_mujoco`.
        """
        return (
            (self.fx, self.fy),
            ((width - 1) / 2.0 - self.cx, (height - 1) / 2.0 - self.cy),
            (float(width), float(height)),
        )


@dataclass(frozen=True, config=_FORBID_EXTRA)
class LidarBodyFilterConfig:
    """Select robot geometry or one body to omit from LiDAR ray queries.

    Keep ``target_kind="mount"`` to prevent the body carrying the LiDAR from enclosing the
    ray origin, use ``target_kind="robot"`` to omit every robot-owned ray target, select a
    ``robot_link`` or registered scene ``actor`` explicitly, or use ``"none"`` to include every
    query target. Backends resolve a selected link to the native rigid body that owns it after
    import or compilation; fixed or fused links therefore follow their owning body. An ``actor``
    selects the actor's root body on MuJoCo and its subtree on Isaac Sim. The filter only affects
    ray queries and does not remove visual or collision geometry.
    """

    target_kind: Literal["mount", "robot", "robot_link", "actor", "none"] = "mount"
    """How ``target`` is resolved. ``"mount"`` uses the sensor's mount body, ``"robot"`` omits
    every robot-owned target, ``"robot_link"`` resolves an unprefixed robot link, ``"actor"``
    resolves a registered scene actor, and ``"none"`` disables the filter."""

    target: str = ""
    """Body or actor name for ``"robot_link"`` and ``"actor"``. Leave empty for ``"mount"``
    ``"robot"``, and ``"none"``."""

    @model_validator(mode="after")
    def validate_target(self) -> LidarBodyFilterConfig:
        if self.target_kind in ("mount", "robot", "none"):
            if self.target:
                raise ValueError(
                    f"LidarBodyFilterConfig.target must be empty for "
                    f"target_kind='{self.target_kind}', got '{self.target}'."
                )
        elif not self.target or self.target != self.target.strip():
            raise ValueError(
                "LidarBodyFilterConfig.target must be a non-empty name without surrounding whitespace "
                f"for target_kind='{self.target_kind}'."
            )
        return self


def _validate_mesh_prim_paths(paths: list[str] | None, owner: str) -> None:
    """Reject an empty explicit list or blank entries; ``None`` means automatic discovery."""
    if paths is not None and (not paths or any(not path.strip() for path in paths)):
        raise ValueError(f"{owner}.mesh_prim_paths must be None or a non-empty list of paths.")


@dataclass(frozen=True, config=_FORBID_EXTRA)
class MujocoLidarConfig:
    """MuJoCo geom-group selection shared by classic MuJoCo and MuJoCo Warp."""

    geom_groups: list[bool] = field(default_factory=lambda: list(DEFAULT_MUJOCO_LIDAR_GEOM_GROUPS))
    """Six inclusion flags for authored MuJoCo geom groups 0 through 5. Defaults to visual groups
    0 through 2 while excluding collision/debug groups 3 through 5; explicit masks may enable any
    group. Holosoma compiles robot-owned geometry into reserved visual and collision layers:
    enabling any group in 0-2 includes robot visuals, and enabling any group in 3-5 includes robot
    collision/debug geometry. ``body_filter.target_kind="robot"`` disables both reserved robot
    layers. Compiled groups 4 and 5 are reserved for robot geometry, so scene geoms cannot author
    either group. Applied identically to ``mj_multiRay`` and ``mujoco_warp.rays``."""

    @model_validator(mode="after")
    def validate_geom_groups(self) -> MujocoLidarConfig:
        if len(self.geom_groups) != 6:
            raise ValueError("MujocoLidarConfig.geom_groups must contain exactly six group flags.")
        return self


@dataclass(frozen=True, config=_FORBID_EXTRA)
class SensorMountConfig:
    """Where a sensor is mounted and its fixed offset (on that body, or in the per-env frame)."""

    target_kind: MountKind = "robot_link"
    """Which namespace ``target`` is resolved in (see :data:`MountKind`)."""

    target: str = ""
    """Body/actor name. Required and non-empty for ``robot_link`` (a robot link name; use the root
    link, e.g. ``"pelvis"``, to mount on the base) and ``actor`` (an ObjectRegistry actor name).
    Must be empty for ``world`` (a free-floating sensor anchors to no body)."""

    position: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    """Offset position ``[x, y, z]`` in meters. In the mount-body frame for ``robot_link``/``actor``;
    in the per-env frame (env origin + offset) for ``world``. Defaults to origin."""

    orientation: UnitQuaternionWXYZ = field(
        default_factory=lambda: [1.0, 0.0, 0.0, 0.0], metadata={"validate_default": True}
    )
    """Offset orientation quaternion ``[w, x, y, z]`` (w-first). In the mount-body frame for
    ``robot_link``/``actor``; in the per-env frame for ``world``. Identity uses the shared
    optical convention: ``-Z`` forward and ``+Y`` up. Must be unit length; norm deviations
    up to 1e-4 are normalized."""

    @model_validator(mode="after")
    def validate_mount(self) -> SensorMountConfig:
        """Validate the mount position and target contract."""
        if len(self.position) != 3:
            raise ValueError(f"SensorMountConfig.position must have 3 elements [x,y,z], got {self.position}.")
        if not all(math.isfinite(value) for value in self.position):
            raise ValueError(f"SensorMountConfig.position must contain only finite values, got {self.position}.")
        if self.target_kind == "world":
            if self.target:
                raise ValueError(
                    f"SensorMountConfig.target must be empty for target_kind='world' (a free-floating "
                    f"camera anchors to no body); got '{self.target}'."
                )
        elif not self.target:
            raise ValueError(
                f"SensorMountConfig.target must be a non-empty body/actor name when target_kind='{self.target_kind}'."
            )
        return self


class LidarRayPatternConfig(ABC):
    """Base class for a LiDAR ray pattern in the shared optical sensor frame.

    Choose :class:`GridLidarRayPatternConfig` for channel/azimuth scanners,
    or :class:`CustomLidarRayPatternConfig` for supplied directions. Extensions can add
    device-specific or time-varying patterns by subclassing this type. Each configuration selects
    its pattern provider lazily, keeping configuration serializable and independent of
    device-resident tensors and simulation-time state.
    """

    @abstractmethod
    def get_provider_cls(self) -> Callable[..., LidarPatternProvider]:
        """Return the pattern provider class for this ray layout.

        The sensor manager constructs this class with the pattern config, a target device, and the
        effective LiDAR publication rate. Each concrete implementation imports its provider locally
        so configuration loading stays independent of simulator dependencies.
        """
        raise NotImplementedError


@dataclass(frozen=True, config=_FORBID_EXTRA)
class GridLidarRayPatternConfig(LidarRayPatternConfig):
    """A uniform or explicitly sampled azimuth/elevation LiDAR pattern.

    Directions use ``-Z`` as forward, ``+Y`` as up, and ``+X`` as right. Zero azimuth points
    forward; positive azimuth rotates toward the sensor's left (``-X``); positive elevation rotates
    toward ``+Y``. Each axis may be generated from a field of view and resolution or supplied as
    explicit angles.
    """

    horizontal_fov: list[float] = field(default_factory=lambda: [-180.0, 180.0])
    """Generated azimuth range ``[min_deg, max_deg]``. The upper endpoint is excluded."""

    vertical_fov: list[float] = field(default_factory=lambda: [0.0, 0.0])
    """Generated elevation range ``[min_deg, max_deg]``. The upper endpoint is excluded.

    Equal endpoints produce one row at that angle.
    """

    horizontal_resolution: float = 1.0
    """Uniform azimuth spacing in degrees. Ignored when ``horizontal_angles`` is provided."""

    vertical_resolution: float = 1.0
    """Uniform elevation spacing in degrees. Ignored when ``vertical_angles`` is provided."""

    horizontal_angles: list[float] | None = None
    """Explicit azimuth angles in degrees. ``None`` uses ``horizontal_fov`` and ``horizontal_resolution``."""

    vertical_angles: list[float] | None = None
    """Explicit elevation angles in degrees. ``None`` uses ``vertical_fov`` and ``vertical_resolution``."""

    @model_validator(mode="after")
    def validate_pattern(self) -> GridLidarRayPatternConfig:
        for axis in ("horizontal", "vertical"):
            fov = getattr(self, f"{axis}_fov")
            resolution = getattr(self, f"{axis}_resolution")
            angles = getattr(self, f"{axis}_angles")
            if len(fov) != 2 or not all(math.isfinite(value) for value in fov):
                raise ValueError(f"GridLidarRayPatternConfig.{axis}_fov must contain two finite angles.")
            span = fov[1] - fov[0]
            if span < 0.0 or span > 360.0:
                raise ValueError(
                    f"GridLidarRayPatternConfig.{axis}_fov must have a span in [0, 360] degrees, got {fov}."
                )
            if not math.isfinite(resolution) or resolution <= 0.0:
                raise ValueError(f"GridLidarRayPatternConfig.{axis}_resolution must be finite and > 0.")
            if angles is not None and (not angles or not all(math.isfinite(value) for value in angles)):
                raise ValueError(f"GridLidarRayPatternConfig.{axis}_angles must be None or a non-empty finite list.")
        return self

    def get_provider_cls(self) -> Callable[..., LidarPatternProvider]:
        from holosoma.simulator.shared.lidar_sensor import GridLidarPatternProvider

        return GridLidarPatternProvider


@dataclass(frozen=True, config=_FORBID_EXTRA)
class CustomLidarRayPatternConfig(LidarRayPatternConfig):
    """An ordered list of user-supplied ray directions in the shared optical sensor frame."""

    ray_directions: tyro.conf.UsePythonSyntaxForLiteralCollections[list[list[float]]]
    """Non-zero ``[x, y, z]`` direction vectors. They are normalized when the sensor is created.
    From the CLI, pass the complete pattern as one Python literal, for example
    ``--sensor.scan.pattern.ray-directions '[[-1, 0, -3], [4, 5, -6]]'``."""

    organized_shape: list[int] | None = None
    """Optional ``[height, width]`` whose product equals the number of directions. ``None`` is one row."""

    @model_validator(mode="after")
    def validate_pattern(self) -> CustomLidarRayPatternConfig:
        if not self.ray_directions:
            raise ValueError("CustomLidarRayPatternConfig.ray_directions must not be empty.")
        for direction in self.ray_directions:
            if len(direction) != 3 or not all(math.isfinite(value) for value in direction):
                raise ValueError("CustomLidarRayPatternConfig.ray_directions entries must be finite [x, y, z] vectors.")
            if math.sqrt(sum(value * value for value in direction)) < 1e-8:
                raise ValueError("CustomLidarRayPatternConfig.ray_directions must not contain a zero vector.")
        if self.organized_shape is not None and (
            len(self.organized_shape) != 2
            or self.organized_shape[0] <= 0
            or self.organized_shape[1] <= 0
            or self.organized_shape[0] * self.organized_shape[1] != len(self.ray_directions)
        ):
            raise ValueError(
                "CustomLidarRayPatternConfig.organized_shape must be positive [height, width] "
                f"whose product is {len(self.ray_directions)}, got {self.organized_shape}."
            )
        return self

    def get_provider_cls(self) -> Callable[..., LidarPatternProvider]:
        from holosoma.simulator.shared.lidar_sensor import CustomLidarPatternProvider

        return CustomLidarPatternProvider


@dataclass(frozen=True, config=_FORBID_EXTRA)
class IsaacSimLidarConfig:
    """Legacy Python LiDAR options for Isaac Sim. New configurations use ``targets.isaacsim``."""

    mesh_prim_paths: list[str] | None = None
    """USD prim paths or expressions to ray cast against.

    ``None`` automatically includes visible ``default``/``render``-purpose geometry from the global
    ground, every spawned scene object, and the robot, then applies
    :attr:`LidarSensorConfig.body_filter`. Default discovery omits ``proxy``/``guide`` purpose and
    inherited-invisible geometry. USD material opacity is not interpreted, so transparent helper
    geometry must instead be hidden, assigned non-render purpose, or removed from the asset. A
    non-empty list is authoritative in Isaac Sim and bypasses discovery and ``body_filter``
    unchanged. Other backends still apply the shared body filter normally.
    """

    @model_validator(mode="after")
    def validate_mesh_paths(self) -> IsaacSimLidarConfig:
        _validate_mesh_prim_paths(self.mesh_prim_paths, "IsaacSimLidarConfig")
        return self


_RayTarget = TypeVar("_RayTarget", str, int)


@dataclass(frozen=True, config=_FORBID_EXTRA)
class MujocoRaycastTargetsConfig:
    """Override geometry selection on MuJoCo."""

    geom_groups: tuple[bool, ...] | None = None
    """Six flags for groups 0 through 5. The mask replaces the shared geometry mode."""

    exclude: tuple[str, ...] | None = None
    """Replace the shared exclude list on MuJoCo when set."""

    @model_validator(mode="after")
    def validate_geom_groups(self) -> MujocoRaycastTargetsConfig:
        if self.geom_groups is not None and len(self.geom_groups) != len(DEFAULT_MUJOCO_LIDAR_GEOM_GROUPS):
            raise ValueError("MujocoRaycastTargetsConfig.geom_groups must contain exactly six group flags.")
        return self


@dataclass(frozen=True, config=_FORBID_EXTRA)
class IsaacSimRaycastTargetsConfig:
    """Include or exclude supported Isaac Sim geometry by USD prim path."""

    include_prim_paths: tuple[str, ...] | None = None
    """Add the geometry at these absolute paths or path expressions to the shared includes."""

    exclude_prim_paths: tuple[str, ...] = ()
    """Remove the geometry at these absolute paths or path expressions before casting."""

    @model_validator(mode="after")
    def validate_paths(self) -> IsaacSimRaycastTargetsConfig:
        for path in (*(self.include_prim_paths or ()), *self.exclude_prim_paths):
            if not path.startswith(("/", "{ENV_REGEX_NS}/")) or path.strip() != path:
                raise ValueError(f"Invalid USD ray target {path!r}. Use an absolute prim path or expression.")
        return self


@dataclass(frozen=True, config=_FORBID_EXTRA)
class RaycastTargetsConfig:
    """Select scene geometry before finding the nearest ray hit.

    Use ``actor:<name>`` for an actor and its descendants.
    Use ``actor_root:<name>`` or ``robot_link:<name>`` for one rigid body.
    Use ``robot`` for the whole robot, ``terrain`` for the legacy ground, or
    ``mount`` for a sensor's attachment.

    If you omit the include lists for the active backend, the query uses normal discovery.
    If you supply either include list, the query uses the union of the listed matches.
    An empty list contributes no geometry. Include ``"all"`` to add normal discovery.
    The query removes every excluded match before it finds the nearest hit.

    ``geometry`` controls discovery and named includes. An explicit MuJoCo group mask
    replaces it on MuJoCo. Isaac Sim paths can select any supported geometry in a subtree,
    including invisible colliders. Select one mesh with its exact path. Use ``.*`` in a
    path component to match multiple prims. ``{ENV_REGEX_NS}`` matches the environment
    namespace. Explicit includes must match supported geometry. Exclusions can match
    nothing. Named exclusions also remove geometry that an explicit path includes.
    If both modes select the same USD prim, the explicit path uses its authored shape.

    For an exact Isaac Sim selection, set only the path include list.

        RaycastTargetsConfig(
            isaacsim=IsaacSimRaycastTargetsConfig(
                include_prim_paths=("/World/ground", "{ENV_REGEX_NS}/Robot/pelvis/visuals/pelvis"),
            ),
        )
    """

    include: tuple[str, ...] | None = None
    """Named includes. None allows discovery when the active backend has no include list.
    An empty tuple adds no geometry.
    """

    exclude: tuple[str, ...] = ()
    """Exclude these targets even when the include list also selects them."""

    geometry: Literal["visual", "collision"] = "visual"
    """Geometry for discovery and named includes. An explicit MuJoCo mask takes precedence."""

    mujoco: MujocoRaycastTargetsConfig | None = None
    """Geometry group mask for MuJoCo classic and Warp."""

    isaacsim: IsaacSimRaycastTargetsConfig | None = None
    """Additional include and exclude selectors for Isaac Sim."""

    @model_validator(mode="after")
    def validate_selectors(self) -> RaycastTargetsConfig:
        mujoco_excludes = () if self.mujoco is None else self.mujoco.exclude or ()
        for selector in (*(self.include or ()), *self.exclude, *mujoco_excludes):
            if selector in ("all", "robot", "terrain", "mount"):
                continue
            kind, _, name = selector.partition(":")
            if kind not in ("actor", "actor_root", "robot_link") or not name or name.strip() != name:
                raise ValueError(
                    f"Invalid ray target {selector!r}. "
                    "Use actor:<name>, actor_root:<name>, robot_link:<name>, robot, terrain, mount, or all."
                )
            if kind in ("actor", "actor_root") and name == "robot":
                raise ValueError("Select the robot with 'robot' or 'robot_link:<name>'.")
        return self

    def for_mujoco(self) -> RaycastTargetsConfig:
        """Apply MuJoCo's exclude list before resolving selector names."""
        if self.mujoco is None or self.mujoco.exclude is None:
            return self
        return replace(self, exclude=self.mujoco.exclude, mujoco=replace(self.mujoco, exclude=None))

    def for_mount(self, mount: SensorMountConfig) -> RaycastTargetsConfig:
        """Resolve mount selectors to the rigid body that carries the sensor."""
        override = None if self.mujoco is None else self.mujoco.exclude
        if "mount" not in (*(self.include or ()), *self.exclude, *(override or ())):
            return self
        kind = "actor_root" if mount.target_kind == "actor" else mount.target_kind
        target = None if kind == "world" else f"{kind}:{mount.target}"

        def expand(selectors: tuple[str, ...]) -> tuple[str, ...]:
            if target is None:
                return tuple(name for name in selectors if name != "mount")
            return tuple(target if name == "mount" else name for name in selectors)

        include = None if self.include is None else expand(self.include)
        mujoco = self.mujoco
        if mujoco is not None and override is not None:
            mujoco = replace(mujoco, exclude=expand(override))
        return replace(self, include=include, exclude=expand(self.exclude), mujoco=mujoco)

    def select(
        self, defaults: Callable[[], Iterable[_RayTarget]], resolve: Callable[[str], Iterable[_RayTarget]]
    ) -> tuple[_RayTarget, ...]:
        """Resolve named selectors to backend IDs and remove excluded geometry."""
        if "mount" in (self.include or ()) or "mount" in self.exclude:
            raise ValueError("The 'mount' ray target requires a mounted sensor.")

        def resolve_selector(name: str) -> Iterable[_RayTarget]:
            return defaults() if name == "all" else resolve(name)

        names = ("all",) if self.include is None else self.include
        included = {item for name in names for item in resolve_selector(name)}
        excluded = {item for name in self.exclude for item in resolve_selector(name)}
        return tuple(sorted(included - excluded))


@dataclass(frozen=True, config=_FORBID_EXTRA)
class CameraSensorConfig:
    """One mounted camera. The core fields mean the same thing on every backend.

    ``width``/``height``/``vertical_fov``/``intrinsics``/``near``/``far``/``data_types`` and the ``mount``
    are backend-agnostic. The ``isaacsim``/``mujoco`` sub-configs expose additional
    engine-specific controls. All backends use a pinhole projection unless the Isaac Sim config
    selects one of its native fisheye models.

    Keyed by its sensor name in the ``--sensor`` dict — the handle for
    ``get_camera_data(name, ...)`` and the observation-term parameter.
    """

    mount: SensorMountConfig
    """Body or world frame the camera follows, plus its fixed optical-frame offset."""

    width: int = 128
    """Rendered image width in pixels. Defaults to 128."""

    height: int = 128
    """Rendered image height in pixels. Defaults to 128."""

    vertical_fov: float = 45.0
    """Pinhole vertical field of view in degrees. Defaults to 45. Used on every backend except
    when Isaac Sim selects a native fisheye projection. Derived from ``intrinsics.fy`` when
    ``intrinsics`` is set."""

    intrinsics: CameraIntrinsicsConfig | None = None
    """Calibrated pinhole intrinsics. Overrides ``vertical_fov``'s square, centred pinhole when set.
    ``None`` (default) keeps the ``vertical_fov`` projection."""

    near: float = 0.01
    """Near clipping plane in meters. Defaults to 0.01.

    Per-camera on IsaacSim. MuJoCo's clip is global (``model.vis.map.znear``), so across
    multiple cameras the shared range widens to ``min(near)``; a camera may then see nearer than
    its own value."""

    far: float = 1000.0
    """Far clipping plane in meters. Defaults to 1000.0.

    Per-camera on IsaacSim; global on MuJoCo, where the shared range widens to ``max(far)``
    across all cameras. MuJoCo's far-clip also doubles as the depth no-hit boundary."""

    depth_clipping_behavior: DepthClippingBehavior = "none"
    """How depth-camera misses and returns outside ``[near, far]`` are reported on every backend:

    - ``"none"`` keeps ``+inf`` for no return.
    - ``"max"`` emits ``far``.
    - ``"zero"`` emits ``0.0``.

    Applies only when ``data_types`` includes ``"depth"``. Backends first provide raw metric depth;
    Holosoma then applies this policy consistently before consumers read the frame."""

    data_types: list[CameraDataType] = field(default_factory=lambda: ["rgb"])
    """Modalities to produce: ``"rgb"`` and/or ``"depth"``, e.g. ``["rgb", "depth"]``. The public
    ``get_camera_data(name, data_type)`` accessor is keyed by these."""

    update_decimation: DecimationLike = 1
    """Render every Nth control step (1 = every step). Int, or a frequency string ("20Hz") resolved
    against the control rate (fps/control_decimation) at the simulator. Lets slow cameras skip steps."""

    isaacsim: IsaacSimCameraConfig = field(default_factory=IsaacSimCameraConfig)
    """Isaac Sim renderer, projection, and lens settings. Defaults to the RTX pinhole model."""

    mujoco: MujocoCameraConfig = field(default_factory=MujocoCameraConfig)
    """MuJoCo camera settings. Unset fields retain native defaults."""

    remote: str | None = None
    """Plugin slot (the ``<key>`` in ``plugin.<key>:<preset>``) that supplies this camera's images instead of
    rendering it locally, such as a ``cosim-render`` plugin. The backend creates no renderer for a remote camera,
    and it has no runtime mount-pose writer."""

    @model_validator(mode="after")
    def validate_camera(self) -> CameraSensorConfig:
        """Validate resolution, clipping range, modalities, cadence, and mount target."""
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"CameraSensorConfig needs positive width/height, got {self.width}x{self.height}.")
        if self.intrinsics is not None:
            k = self.intrinsics
            if self.isaacsim.projection_type != "pinhole":
                raise ValueError("CameraSensorConfig.intrinsics needs isaacsim.projection_type='pinhole'.")
            if not (0.0 <= k.cx <= self.width - 1 and 0.0 <= k.cy <= self.height - 1):
                raise ValueError(
                    f"CameraSensorConfig.intrinsics principal point ({k.cx}, {k.cy}) is outside the "
                    f"{self.width}x{self.height} image; give the intrinsics at the render size."
                )
            object.__setattr__(self, "vertical_fov", math.degrees(2.0 * math.atan(self.height / (2.0 * k.fy))))
        if not math.isfinite(self.vertical_fov) or not 0.0 < self.vertical_fov < 180.0:
            raise ValueError(
                f"CameraSensorConfig.vertical_fov must be finite and in (0, 180), got {self.vertical_fov}."
            )
        if not math.isfinite(self.near) or self.near < 0.0:
            raise ValueError(f"CameraSensorConfig.near must be finite and >= 0, got {self.near}.")
        if not math.isfinite(self.far) or self.far <= self.near:
            raise ValueError(f"CameraSensorConfig.far must be finite and > near, got {self.near}..{self.far}.")
        if not self.data_types:
            raise ValueError("CameraSensorConfig must request at least one data_type.")
        if self.isaacsim.renderer == "raycast":
            if self.data_types != ["depth"]:
                raise ValueError(
                    f"CameraSensorConfig with isaacsim.renderer='raycast' produces depth only; "
                    f"set data_types=['depth'], got {self.data_types}."
                )
            if self.mount.target_kind != "robot_link":
                raise ValueError(
                    f"CameraSensorConfig with isaacsim.renderer='raycast' mounts on robot links only, "
                    f"got target_kind='{self.mount.target_kind}'."
                )
        validate_decimation_like(self.update_decimation, field="CameraSensorConfig update_decimation")
        # The robot is addressed via the ``robot_link`` kind; an ``actor`` mount must not name it.
        if self.mount.target_kind == "actor" and self.mount.target == "robot":
            raise ValueError(
                "Camera mounts on actor 'robot'; use target_kind='robot_link' "
                "(name the robot link, e.g. 'pelvis') for the robot."
            )
        return self

    def pinhole_intrinsics(self) -> tuple[float, float, float, float]:
        """``(fx, fy, cx, cy)`` in pixels, in :class:`CameraIntrinsicsConfig`'s convention.

        ``intrinsics`` if set, else the square, centred ``vertical_fov`` pinhole."""
        if self.intrinsics is not None:
            k = self.intrinsics
            return k.fx, k.fy, k.cx, k.cy
        focal = (self.height / 2.0) / math.tan(math.radians(self.vertical_fov) / 2.0)
        return focal, focal, (self.width - 1) / 2.0, (self.height - 1) / 2.0

    def rendered_pinhole_intrinsics(self, simulator_type: SimulatorType) -> tuple[float, float, float, float]:
        """``(fx, fy, cx, cy)`` that ``simulator_type`` renders, as :meth:`pinhole_intrinsics`.

        An Isaac Sim RTX pinhole renders square pixels at the focal length ``isaacsim.non_square_pixels``
        selects; every other camera renders :meth:`pinhole_intrinsics`."""
        from holosoma.utils.simulator_config import SimulatorType

        fx, fy, cx, cy = self.pinhole_intrinsics()
        isaacsim = self.isaacsim
        if (
            simulator_type != SimulatorType.ISAACSIM
            or isaacsim.renderer != "rtx"
            or isaacsim.projection_type != "pinhole"
        ):
            return fx, fy, cx, cy
        mode = isaacsim.non_square_pixels
        if mode == "raise" and not math.isclose(fx, fy, rel_tol=1e-3):
            raise ValueError(
                f"Isaac Sim pinhole cameras render square pixels and need fx within 0.1% of fy, got fx={fx}, fy={fy}; "
                "pass the same value for both, or choose a focal length with isaacsim.non_square_pixels."
            )
        focal = {"raise": fy, "fy": fy, "fx": fx, "mean": math.sqrt(fx * fy)}[mode]
        return focal, focal, cx, cy


@dataclass(frozen=True, config=_FORBID_EXTRA_WITH_PATTERN)
class LidarSensorConfig:
    """One mounted ray-cast LiDAR. The core fields mean the same thing on every backend.

    Use ``targets`` to select geometry on either backend. Point outputs use the shared
    optical sensor frame: ``-Z`` forward and ``+Y`` up.

    Keyed by its sensor name in the ``--sensor`` dict, which is also the handle for
    ``get_lidar_data(name, ...)`` and LiDAR plugin routes.
    """

    mount: SensorMountConfig
    """Body or world frame the LiDAR follows, plus its fixed optical-frame offset."""

    # These constructor arguments translate legacy Python configurations into targets.
    body_filter: InitVar[tyro.conf.Suppress[LidarBodyFilterConfig | None]] = None

    pattern: LidarRayPatternConfig = field(default_factory=GridLidarRayPatternConfig)
    """Ray layout and time behavior for every measurement."""

    near: float = 0.05
    """Near clipping distance in meters. Shorter returns use the configured no-return behavior."""

    far: float = 100.0
    """Far clipping distance in meters. Longer returns use the configured no-return behavior."""

    range_clipping_behavior: LidarRangeClippingBehavior = "none"
    """How no-return rays are reported consistently on every backend:

    - ``"none"`` keeps ``+inf`` ranges and XYZ NaNs.
    - ``"max"`` emits ``far`` and a point at the ray endpoint.
    - ``"zero"`` emits a zero range and a point at the sensor origin.
    """
    update_decimation: DecimationLike = 1
    """Capture every Nth control step, or use a frequency string such as ``"10Hz"``."""

    isaacsim: InitVar[tyro.conf.Suppress[IsaacSimLidarConfig | None]] = None
    mujoco: InitVar[tyro.conf.Suppress[MujocoLidarConfig | None]] = None

    targets: RaycastTargetsConfig | None = None
    """Select ray geometry. If omitted, the LiDAR excludes its mount by default."""

    def __post_init__(
        self,
        body_filter: LidarBodyFilterConfig | None,
        isaacsim: IsaacSimLidarConfig | None,
        mujoco: MujocoLidarConfig | None,
    ) -> None:
        if body_filter is None and isaacsim is None and mujoco is None:
            return

        targets = self.ray_targets("isaacsim")
        isaac_targets = targets.isaacsim
        mujoco_targets = targets.mujoco or MujocoRaycastTargetsConfig()
        exclude = targets.exclude
        mujoco_exclude = exclude if mujoco_targets.exclude is None else mujoco_targets.exclude

        if body_filter is not None:
            body = body_filter
            selector = f"{body.target_kind}:{body.target}" if body.target else body.target_kind
            exclude = () if selector == "none" else (selector,)
            mujoco_exclude = exclude
            if body.target_kind == "actor":
                mujoco_exclude = (f"actor_root:{body.target}",)
            elif body.target_kind == "mount" and self.mount.target_kind == "actor":
                exclude = (f"actor:{self.mount.target}",)

        if isaacsim is not None:
            paths = isaacsim.mesh_prim_paths
            if paths is not None and targets.include is not None:
                raise ValueError("Select explicit Isaac Sim LiDAR paths with targets or isaacsim.mesh_prim_paths.")
            if (
                paths is None
                and body_filter is None
                and isaac_targets is not None
                and isaac_targets.include_prim_paths is not None
                and targets.include is None
                and not exclude
            ):
                # Explicit legacy paths bypass the body filter on Isaac Sim. Restore it for discovery.
                exclude = tuple(
                    f"actor:{self.mount.target}"
                    if selector == "mount" and self.mount.target_kind == "actor"
                    else selector.replace("actor_root:", "actor:", 1)
                    if selector.startswith("actor_root:")
                    else selector
                    for selector in mujoco_exclude
                )
            isaac_targets = None if paths is None else IsaacSimRaycastTargetsConfig(include_prim_paths=tuple(paths))
        if (
            (isaacsim is not None or body_filter is not None)
            and isaac_targets is not None
            and isaac_targets.include_prim_paths is not None
            and targets.include is None
        ):
            exclude = ()

        groups = mujoco_targets.geom_groups
        if mujoco is not None and targets.geometry == "visual":
            groups = tuple(mujoco.geom_groups)
        override = None if mujoco_exclude == exclude else mujoco_exclude
        mujoco_override = (
            None if groups is None and override is None else MujocoRaycastTargetsConfig(groups, exclude=override)
        )
        object.__setattr__(
            self, "targets", replace(targets, exclude=exclude, isaacsim=isaac_targets, mujoco=mujoco_override)
        )

    def ray_targets(self, backend: Literal["mujoco", "isaacsim"]) -> RaycastTargetsConfig:
        targets = self.targets
        if targets is None:
            targets = (
                RaycastTargetsConfig(
                    exclude=(f"actor:{self.mount.target}",), mujoco=MujocoRaycastTargetsConfig(exclude=("mount",))
                )
                if self.mount.target_kind == "actor"
                else RaycastTargetsConfig(exclude=("mount",))
            )
        return targets.for_mujoco() if backend == "mujoco" else targets

    @model_validator(mode="after")
    def validate_lidar(self) -> LidarSensorConfig:
        if not math.isfinite(self.near) or self.near < 0.0:
            raise ValueError(f"LidarSensorConfig.near must be finite and >= 0, got {self.near}.")
        if not math.isfinite(self.far) or self.far <= self.near:
            raise ValueError(f"LidarSensorConfig.far must be finite and > near, got {self.near}..{self.far}.")
        validate_decimation_like(self.update_decimation, field="LidarSensorConfig update_decimation")
        if self.mount.target_kind == "actor" and self.mount.target == "robot":
            raise ValueError(
                "LiDAR mounts on actor 'robot'; use target_kind='robot_link' "
                "(name the robot link, e.g. 'pelvis') for the robot."
            )
        return self


@dataclass(frozen=True, config=_FORBID_EXTRA)
class ContactTargetConfig:
    """Select a group of collision bodies through the Holosoma namespace.

    ``robot`` selects the whole robot. ``robot_link`` selects one link's native rigid body.
    Fixed links follow their owning rigid body after import or compilation.
    ``actor`` selects a registered scene actor and its descendants.
    ``terrain`` selects the terrain collider and is valid only as a counterpart.
    """

    target_kind: Literal["robot", "robot_link", "actor", "terrain"] = "robot"
    target: str = ""
    """Unprefixed link name or registered actor name. Empty for ``robot`` and ``terrain``."""

    @property
    def label(self) -> str:
        return f"{self.target_kind}:{self.target}" if self.target else self.target_kind

    @model_validator(mode="after")
    def validate_target(self) -> ContactTargetConfig:
        if self.target_kind in ("robot", "terrain"):
            if self.target:
                raise ValueError(f"ContactTargetConfig.target must be empty for target_kind='{self.target_kind}'.")
        elif not self.target or self.target != self.target.strip():
            raise ValueError("Contact targets need a non-empty name without surrounding whitespace.")
        if self.target_kind == "actor" and self.target == "robot":
            raise ValueError("Select the robot with target_kind='robot' or 'robot_link'.")
        return self


@dataclass(frozen=True, config=_FORBID_EXTRA)
class IsaacSimContactConfig:
    """Native Isaac Sim contact storage."""

    max_contact_data_count_per_prim: int = 64
    """Capacity per source body and environment for native contact data."""

    @model_validator(mode="after")
    def validate_capacity(self) -> IsaacSimContactConfig:
        if self.max_contact_data_count_per_prim < 1:
            raise ValueError("IsaacSimContactConfig.max_contact_data_count_per_prim must be positive.")
        return self


@dataclass(frozen=True, config=_FORBID_EXTRA)
class ContactSensorConfig:
    """One named contact sensor with backend-independent body selection.

    Each source selector produces one output row. Forces on all bodies in that selector are summed.
    Each explicit counterpart selector produces one force column. Counterpart groups must be disjoint.
    An empty counterpart list selects all contacts, including robot self-contact.
    Forces act ON the sources and use world coordinates, Newtons, and float32.
    """

    sources: list[ContactTargetConfig] = field(default_factory=lambda: [ContactTargetConfig()])
    """Ordered source groups. Use individual ``robot_link`` entries for per-link measurements."""

    counterparts: list[ContactTargetConfig] = field(default_factory=list)
    """Ordered groups of other bodies. Empty selects all contacts in one column."""

    force_mode: Literal["normal", "total"] = "normal"
    """``normal`` excludes friction. ``total`` adds tangential friction and requires explicit counterparts.
    Neither mode includes contact torque, joint forces, or externally applied forces."""

    update_decimation: DecimationLike = 1
    """Update after every N completed physics steps, or at a frequency such as ``"100Hz"``.
    The first update occurs after one full interval. Frequency strings use the physics rate."""

    isaacsim: IsaacSimContactConfig = field(default_factory=IsaacSimContactConfig)

    @model_validator(mode="after")
    def validate_contact(self) -> ContactSensorConfig:
        if not self.sources:
            raise ValueError("ContactSensorConfig.sources must not be empty.")
        if any(source.target_kind == "terrain" for source in self.sources):
            raise ValueError("Terrain is a contact counterpart. Select the body receiving its force as the source.")
        for name, groups in (("sources", self.sources), ("counterparts", self.counterparts)):
            labels = [group.label for group in groups]
            if len(set(labels)) != len(labels):
                raise ValueError(f"ContactSensorConfig.{name} must not contain duplicate selectors.")
        if self.force_mode == "total" and not self.counterparts:
            raise ValueError("ContactSensorConfig.force_mode='total' requires explicit counterparts on every backend.")
        validate_decimation_like(self.update_decimation, field="ContactSensorConfig update_decimation")
        return self


SensorConfig = CameraSensorConfig | LidarSensorConfig | ContactSensorConfig


def is_isaacsim_raycast_camera(config: object) -> TypeGuard[CameraSensorConfig]:
    """Whether ``config`` is a camera Isaac Sim ray casts (``isaacsim.renderer="raycast"``)."""
    return isinstance(config, CameraSensorConfig) and config.isaacsim.renderer == "raycast"


def validate_camera_dict(cameras: dict[str, CameraSensorConfig]) -> None:
    """Validate cross-camera constraints on a mounted-camera dict (keyed by sensor name).

    Individual ``CameraSensorConfig`` validation runs at construction; this covers only the checks
    that span multiple cameras. Call at the boundary that assembles the per-key ``--sensor`` dict
    (or any code that builds one directly) before handing it to a backend.

    Rejects conflicting MuJoCo-Warp appearance flags: ``use_shadows`` / ``use_textures`` /
    ``use_precomputed_rays`` are global to the shared Warp render context, so cameras that set a
    given flag must agree (``None`` imposes no constraint).
    """
    for attr in ("use_shadows", "use_textures", "use_precomputed_rays"):
        setters = {name: getattr(c.mujoco, attr) for name, c in cameras.items()}
        distinct = {v for v in setters.values() if v is not None}
        if len(distinct) > 1:
            conflicting = {n: v for n, v in setters.items() if v is not None}
            raise ValueError(
                f"MuJoCo-Warp render flag '{attr}' is GLOBAL to the shared render context but "
                f"cameras set conflicting values {conflicting}. All cameras that set it must agree "
                f"(or leave it None)."
            )
