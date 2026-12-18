from __future__ import annotations

from dataclasses import field

from pydantic.dataclasses import dataclass

from holosoma.config_types.experiment import TrainingConfig
from holosoma.config_types.logger import LoggerConfig
from holosoma.config_types.robot import RobotConfig
from holosoma.config_types.scene import SceneConfig
from holosoma.config_types.sensor import SensorConfig
from holosoma.config_types.simulator import JointDriveCfg, SimulatorInitConfig


@dataclass(frozen=True)
class FullSimConfig:
    """Collection of configs needed for constructing simulator classes."""

    simulator: SimulatorInitConfig
    robot: RobotConfig
    training: TrainingConfig
    logger: LoggerConfig
    """Logger configuration for video recording and output directories."""

    scene: SceneConfig = field(default_factory=SceneConfig)
    """Scene composition (rigid objects, scene files)."""

    sensors: dict[str, SensorConfig] = field(default_factory=dict)
    """Cameras, LiDARs, and contact sensors, keyed by sensor name. Empty = no configured sensors."""

    experiment_dir: str | None = None
    """Experiment directory path (computed from logger config in base_task)."""

    joint_drive: JointDriveCfg | None = None
    """Gains of the simulator's native PD drive (``JointPositionTargetActionTerm``); ``None`` keeps torque-driven
    joints."""
