from __future__ import annotations

import datetime
import warnings
from dataclasses import field
from enum import Enum
from typing import Annotated, Any, Literal

from pydantic import Field, field_validator, model_validator
from pydantic.dataclasses import dataclass
from pydantic_core import ArgsKwargs

from holosoma.config_types.frequency import DecimationLike, resolve_decimation, validate_decimation_like
from holosoma.config_types.mujoco import MujocoConfig
from holosoma.config_types.viewer import ViewerConfig

_RENDER_INTERVAL_REMOVAL_DATE = datetime.date(2027, 3, 1)


class MujocoBackend(str, Enum):
    """MuJoCo physics backend selection.

    Determines which MuJoCo backend to use for physics simulation.
    """

    CLASSIC = "classic"
    """CPU-based single environment backend."""

    WARP = "warp"
    """GPU-accelerated multi-environment backend."""


@dataclass(frozen=True)
class JointDriveCfg:
    """Per-DOF gains of the simulator's native PD drive."""

    stiffness: dict[str, float]
    damping: dict[str, float]


@dataclass(frozen=True)
class ResetManagerConfig:
    """Configuration for the reset event manager."""

    events: list[Any] = field(default_factory=list)
    """List of reset event configurations to be managed."""


@dataclass(frozen=True)
class PhysxConfig:
    """Low-level PhysX solver settings."""

    solver_type: int
    """Solver type identifier passed to PhysX."""

    num_position_iterations: int
    """Number of position iterations per solver step."""

    num_velocity_iterations: int
    """Number of velocity iterations per solver step."""

    num_threads: int = 4
    """Worker thread count used by PhysX."""

    enable_dof_force_sensors: bool = False
    """Whether to enable force sensors on individual DOFs."""

    bounce_threshold_velocity: float = 0.5
    """Velocity threshold below which bounce responses are suppressed."""


@dataclass(frozen=True)
class MujocoXMLFilterCfg:
    """Configuration for filtering MuJoCo MJCF/XML robot files.

    This configuration controls how robot MJCF files are processed and filtered
    when loaded into the MuJoCo simulator. It allows removal of specific elements
    that may conflict with the simulation environment or cause issues.
    """

    enable: bool = False
    """Whether to enable XML filtering."""

    remove_lights: bool = True
    """Whether to remove <light> elements from the MJCF file."""

    remove_ground: bool = True
    """Whether to remove ground/floor/plane geometries from the MJCF file.
    Assumes these are top-level worldbody geoms."""

    ground_names: list[str] = field(default_factory=lambda: ["floor", "ground", "plane"])
    """List of geometry names to identify and remove as ground elements."""


@dataclass(frozen=True)
class IsaacSimRenderConfig:
    """Isaac Sim / Kit AppLauncher options applied at app startup."""

    rendering_mode: Literal["performance", "balanced", "quality"] | None = None
    """AppLauncher rendering-mode preset (e.g. ``quality`` or ``performance``)."""

    kit_args: str = ""
    """Space-separated Kit/carb settings forwarded to AppLauncher — the way to set RTX/render options,
    e.g. ``--/rtx/rendermode=PathTracing --/rtx/pathtracing/spp=32``. Scalar ``--/<path>=<value>`` settings
    (bool, int, float or bare string) are applied again once the simulation context exists, so they win over
    the rendering-mode preset; array and quoted values keep Kit's own parse."""

    def app_launcher_args(self) -> dict[str, Any]:
        """The audited subset of settings accepted by Isaac Lab's AppLauncher."""
        launcher_args: dict[str, Any] = {}
        if self.rendering_mode is not None:
            launcher_args["rendering_mode"] = self.rendering_mode
        if self.kit_args:
            launcher_args["kit_args"] = self.kit_args
        return launcher_args

    def carb_settings(self) -> dict[str, bool | int | float | str]:
        """The scalar ``--/<path>=<value>`` settings in ``kit_args`` by carb path: bools, ints, floats and bare strings.

        Array (``[...]``), quoted and comma-separated values are left out.
        """
        settings: dict[str, bool | int | float | str] = {}
        for arg in self.kit_args.split():
            if not arg.startswith("--/") or "=" not in arg:
                continue
            path, value = arg[2:].split("=", 1)
            if value and not any(char in value for char in "[]{}\"',"):
                settings[path] = _parse_carb_value(value)
        return settings


def _parse_carb_value(value: str) -> bool | int | float | str:
    lowered = value.lower()
    if lowered in ("true", "false"):
        return lowered == "true"
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


@dataclass(frozen=True)
class SimEngineConfig:
    """Top-level simulation engine settings."""

    fps: int
    """Physics rate in Hz: the sim integrates one physics step every ``1/fps`` seconds (the engine
    timestep ``dt``). The base frequency every other rate here is derived from."""

    control_decimation: DecimationLike
    """Physics steps per control step: sets the CONTROL (policy) rate to ``fps / control_decimation``
    Hz. Each control step the policy emits one action that is HELD while the sim runs this many
    physics steps, then the next observation/action is taken. Higher = cheaper, lower-frequency
    control. Int (every Nth physics step), or a frequency string expressed against ``fps``: a bare
    "50Hz" requires an exact decimation (e.g. fps=200 -> 4) and errors if not exactly achievable,
    while ">50Hz"/"<50Hz" round to the nearest rate at or above/below the target. Holds the value AS
    WRITTEN; read the resolved integer step count via :attr:`control_decimation_steps`."""

    substeps: int
    """Solver substeps WITHIN each physics step — subdivides the ``1/fps`` step for finer/stabler
    integration (contacts, stiff dynamics). Does NOT change ``fps`` or any rate; purely solver
    accuracy vs. cost per step."""

    physx: PhysxConfig
    """PhysX solver configuration."""

    render_mode: str = "human"
    """Rendering mode requested from the simulator."""

    render_interval: DecimationLike | None = None
    """Deprecated, no effect, removed after 2027-03-01: cameras render at their own
    ``update_decimation``, video captures every control step, and the viewer renders every
    ``viewer_update_decimation``."""

    max_episode_length_s: float = 20.0
    """Maximum episode length in seconds."""

    all_envs_reset_together: bool = False
    """Hold envs whose episode ended until every env's episode has ended, then reset all of them in one call.

    Held envs keep stepping and report ``done``, with the reasons their episode ended with, until that reset.
    """

    kinematic_playback: bool = False
    """Disable physics: each step propagates externally written state through forward
    kinematics instead of integrating. No gravity, contacts, or actuation, for the WHOLE sim.
    For rendering-only replay of recorded trajectories. Mixing (kinematic robot, simulated
    objects) is not supported; that would be a per-actor flag (e.g. IsaacLab's per-prim
    ``kinematic_enabled``), not this global one."""

    num_rerenders_on_reset: Annotated[int, Field(ge=0)] = 0
    """Renders on ``EPISODE_START`` so starting envs observe their new state. Isaac Sim RTX
    cameras render this many times; any value above 0 re-renders every other camera and every
    LiDAR once. At 0 every sensor keeps its pre-reset frame for one control step."""

    mujoco: MujocoConfig = field(default_factory=MujocoConfig)
    """Native MuJoCo settings. None preserves existing behavior; other simulators ignore this block."""

    @model_validator(mode="after")
    def _validate_rates(self) -> SimEngineConfig:
        """Validate, without mutating, that ``control_decimation`` resolves to a step count against
        ``fps``. The field keeps what the user wrote; :attr:`control_decimation_steps` resolves it
        against ``fps`` on access."""
        resolve_decimation(self.control_decimation, self.fps, field="control_decimation", log=True)
        if self.render_interval is not None:
            warnings.warn(
                "SimEngineConfig.render_interval is deprecated and has no effect: cameras render at their "
                "own update_decimation, video captures every control step, and the viewer renders every "
                f"viewer_update_decimation. It will be removed after {_RENDER_INTERVAL_REMOVAL_DATE}.",
                FutureWarning,
                stacklevel=2,
            )
        return self

    @property
    def control_decimation_steps(self) -> int:
        """Resolved physics-steps-per-control-step (int >= 1) — ``control_decimation`` evaluated
        against ``fps`` (a frequency string becomes ``fps/target``; an int passes through)."""
        return resolve_decimation(self.control_decimation, self.fps, field="control_decimation")


@dataclass(frozen=True)
class VirtualGantryCfg:
    """Configuration parameters for virtual gantry system."""

    enabled: bool = False
    """Whether to enable the virtual gantry system."""

    attachment_body_names: list[str] = field(default_factory=lambda: ["#base"])
    """Exact body names or single-body tags to try for attachment, in preference order."""

    stiffness: float = 200.0
    """Spring stiffness coefficient for elastic band force calculation."""

    damping: float = 100.0
    """Damping coefficient for velocity-based force damping."""

    height: float = 3.0
    """Default height for gantry anchor point in world coordinates."""

    point: list[float] | None = None
    """3D position of gantry anchor point [x, y, z]. If None, defaults to [0, 0, height]."""

    length: float = 0.0
    """Rest length of the elastic band (zero force distance)."""

    apply_force: float = 0.0
    """Additional force magnitude to apply (for manual force adjustment)."""

    apply_force_sign: int = -1
    """Sign multiplier for apply_force direction (-1 or 1)."""


@dataclass(frozen=True)
class BridgeConfig:
    """Configuration for robot SDK bridge integration.

    This configuration matches the parameters used in holosoma_inference's BaseSimulator
    for robot SDK communication and control.
    """

    enabled: bool = False
    """Whether to enable the bridge."""

    # Core bridge settings (from holosoma_inference BaseSimulator)
    use_joystick: bool = False
    """Whether to enable joystick/wireless controller support."""

    joystick_device: int = 0
    """Joystick device ID (Linux only)."""

    joystick_type: str = "xbox"
    """Type of joystick controller."""

    # SDK connection settings
    domain_id: int = 0
    """Domain ID for robot communication."""

    interface: str | None = None
    """Network interface for robot communication. Auto-detected if None."""

    transport_decimation: DecimationLike = 1
    """SDK transport cadence. ``1`` exchanges data every physics step; an integer exchanges it every
    Nth step. Frequency strings such as ``"50Hz"`` are resolved against the physics rate. This
    setting does not change the torque-control cadence.

    The default exchanges on every physics step (200 Hz at ``sim.fps 200``). Raising it is the
    bridge's largest performance setting, traded against state freshness. See
    ``holosoma/bridge/README.md``."""

    # ROS settings
    use_ros: bool = False
    """Whether to use ROS for communication."""

    publish_odom: bool = True
    """Publish base odometry over the SDK (SportModeState on rt/odommodestate) each transport update.

    On by default so the sim feeds base odometry through the Unitree SDK bridge
    (so a downstream telemetry read_odom_state -> /telemetry/odom is identical to hardware). Only
    SDKs with a base-state channel act on it; others (booster) treat publish_odom as a no-op.

    Set it False when nothing reads rt/odommodestate. The DDS write is the cheap part; the
    simulator state read and world->body conversion in front of it are the cost. See
    ``holosoma/bridge/README.md``."""

    dds_config: str | None = None
    """Complete inline CycloneDDS XML for unitree_mp on SDK domain 0 only.

    Requires DDS_CONFIG_API_VERSION=1, available in far-unitree-sdk 0.1.8. XML overrides the interface;
    detailed XML validation belongs to the native SDK. None preserves NIC-only initialization.
    """

    @field_validator("dds_config")
    @classmethod
    def validate_dds_config(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("dds_config must be a non-empty inline XML string or None")
        return value

    @model_validator(mode="after")
    def validate_bridge(self) -> BridgeConfig:
        """Validate transport cadence form; the hook registry resolves it against the physics rate."""
        validate_decimation_like(self.transport_decimation, field="BridgeConfig.transport_decimation")
        return self


@dataclass(frozen=True)
class SimulatorInitConfig:
    """Top-level simulator initialisation configuration."""

    name: str
    """Name of the simulator backend (e.g. ``isaacsim``)."""

    sim: SimEngineConfig
    """Simulation engine configuration settings."""

    debug_viz: bool = True
    """Enable debug visualization (gantry lines, etc.)."""

    viewer: ViewerConfig = field(default_factory=ViewerConfig)
    """Interactive viewer camera configuration.

    Configures camera tracking for the interactive viewer with advanced features:
    - Multiple camera modes (Fixed, Spherical, Cartesian)
    - Camera smoothing for stable viewing
    - Robot tracking with configurable body attachment

    Example:
        viewer=ViewerConfig(
            enabled=True,
            camera=SphericalCameraConfig(
                distance=3.0,
                azimuth=45.0,
                elevation=30.0,
            ),
        )
    """

    reset_manager: ResetManagerConfig = field(default_factory=ResetManagerConfig)
    """Reset event manager configuration."""

    robot_mjcf_filter: MujocoXMLFilterCfg = field(default_factory=MujocoXMLFilterCfg)
    """MuJoCo-specific XML filtering configuration for robot MJCF files."""

    isaacsim: IsaacSimRenderConfig = field(default_factory=IsaacSimRenderConfig)
    """Isaac Sim AppLauncher options (rendering mode + Kit/carb args)."""

    mujoco_backend: MujocoBackend = MujocoBackend.CLASSIC
    """MuJoCo physics backend selection.

    Determines which MuJoCo backend to use for physics simulation:
    - 'classic': CPU-based single environment (backward compatible, default)
    - 'warp': GPU-accelerated multi-environment with mujoco_warp

    This setting only applies when using the MuJoCo simulator (name='mujoco').
    For other simulators (isaacsim), this field is ignored.

    Command line usage:
        --simulator.config.mujoco-backend=warp
        --simulator.config.mujoco-backend=classic

    Or use the syntactic sugar configs:
        simulator:mujoco   (uses classic backend)
        simulator:mjwarp   (uses warp backend)
    """

    bridge: BridgeConfig = field(default_factory=BridgeConfig)
    """Robot SDK bridge configuration."""

    virtual_gantry: VirtualGantryCfg = field(default_factory=VirtualGantryCfg)
    """Virtual gantry system configuration."""

    @model_validator(mode="before")
    @classmethod
    def reject_legacy_warp(cls, value: Any) -> Any:
        """Explain the relocated field rather than ignoring old YAML/constructor input."""
        data = value.kwargs or {} if isinstance(value, ArgsKwargs) else value
        if isinstance(data, dict) and "mujoco_warp" in data:
            raise ValueError(
                "simulator.config.mujoco_warp moved to simulator.config.sim.mujoco.warp. "
                "Move its fields into that block; capacity field names and defaults are unchanged."
            )
        return value


@dataclass(frozen=True)
class SimulatorConfig:
    """Wrapper for simulator instantiation."""

    _target_: str
    """Fully-qualified simulator factory target."""

    _recursive_: bool
    """Recursive instantiation flag."""

    config: SimulatorInitConfig
    """Structured simulator configuration passed to the factory."""
