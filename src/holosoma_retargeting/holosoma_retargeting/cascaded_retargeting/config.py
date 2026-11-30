"""Settings of the cascaded retargeting pipeline. The defaults are the preset the Holosoma-Local corpus was made
with."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any


@dataclasses.dataclass(frozen=True)
class GmrConfig:
    """GMR solve settings."""

    initialization_steps: int = 10
    """Solves of the first frame before frame 0 is emitted, so the model's default pose does not leak in."""

    max_iterations: int = 10
    """Extra IK iterations per frame while the task error still drops by more than 1e-3."""

    damping: float = 0.5
    """Levenberg-Marquardt damping of the IK QP."""

    solver: str = "daqp"
    """QP solver passed to mink."""

    pelvis_position_scale: float = 0.1
    """Scale on the pelvis position weight, so the feet win when the scaled pelvis height and the G1 legs disagree."""

    core_orientation_scale: float = 1.0
    """Scale on the pelvis and chest orientation weights."""

    feet_orientation_scale: float = 0.3
    """Scale on the foot orientation weights; softer feet keep the soles flat."""

    hand_orientation_scale: float = 0.0
    """Scale on the forearm and hand orientation weights; arms, legs and shins track positions only."""

    posture_weight: float = 0.05
    """Weight of a posture task that holds each frame's solution near the previous frame's."""

    collision_gain: float = 0.85
    """Fraction of the remaining distance to the margin a geom pair may close per solve."""

    collision_min_distance_m: float = 0.002
    """Margin kept between collision geoms (robot-robot and robot-ground)."""

    collision_detection_distance_m: float = 0.05
    """Pairs closer than this are constrained."""

    initialization_detection_distance_m: float = 1.0
    """Detection distance during initialization, so a lying or sitting first frame is not reached through the ground."""

    ground_avoidance: bool = True
    """Also keep every robot collision geom above the ground."""


@dataclasses.dataclass(frozen=True)
class SmoothingConfig:
    """Causal One-Euro filter on the 29 joint angles after the IK; the root pose is not filtered."""

    enabled: bool = True
    mincutoff_hz: float = 1.2
    beta: float = 0.4
    dcutoff_hz: float = 1.0

    guard: bool = False
    """Fall back to the unsmoothed clip when smoothing makes it fail a gate the unsmoothed clip passes.
    Off in the corpus preset: the corpus kept the smoothed clip and its verdict."""


@dataclasses.dataclass(frozen=True)
class RepairConfig:
    """Bounded repairs before admission. They may move ground placement and bridge isolated spikes, not reshape
    motion."""

    spike_repair: bool = True
    spike_repair_max_extension_frames: int = 12
    ground_clearance_m: float = 0.003
    """Target clearance of the lowest collision geometry after the root-height lift."""
    airborne_clearance_m: float = 0.05
    """A supporting foot may be lifted up to this height."""
    max_root_z_correction_m: float = 0.25
    max_root_z_correction_speed_m_s: float = 3.0
    max_root_z_correction_acceleration_m_s2: float = 150.0


@dataclasses.dataclass(frozen=True)
class GateConfig:
    """Admission gates. Structural failures (penetration, collision, limits) and quality failures both reject."""

    max_nonfoot_ground_depth_m: float = 0.005
    min_foot_ground_z_m: float = -0.005
    max_self_collision_depth_m: float = 0.030
    self_collision_report_depth_m: float = 0.010
    max_self_collision_report_fraction: float = 0.01
    """Self-collision deeper than ``self_collision_report_depth_m`` may persist on at most this fraction of frames."""
    max_joint_limit_violation_rad: float = 1.0e-5
    floating_foot_height_m: float = 0.050
    max_floating_contact_fraction: float = 0.05
    max_floating_consecutive_frames: int = 5
    max_root_linear_speed_m_s: float = 12.0
    max_root_angular_speed_rad_s: float = 20.0
    max_actuated_joint_speed_rad_s: float = 25.0
    max_root_linear_acceleration_m_s2: float = 120.0
    max_root_angular_acceleration_rad_s2: float = 250.0
    max_actuated_joint_acceleration_rad_s2: float = 500.0
    max_accel_sign_flip_fraction: float = 0.25
    """Fraction of (frame, joint) accelerations that flip sign against the previous frame: the tremor gate."""
    accel_sign_flip_deadband_rad_s2: float = 1.0
    """Accelerations below this are treated as static and do not count as flips."""
    max_actuated_joint_jerk_p99_rad_s3: float = 0.0
    """0 records the jerk without gating it."""
    max_repaired_frame_fraction: float = 0.10

    def kinematic_limits(self) -> dict[str, float]:
        """The kinematic gate limits by metric name."""
        return {
            "root_linear_speed_m_s": self.max_root_linear_speed_m_s,
            "root_angular_speed_rad_s": self.max_root_angular_speed_rad_s,
            "actuated_joint_speed_rad_s": self.max_actuated_joint_speed_rad_s,
            "root_linear_acceleration_m_s2": self.max_root_linear_acceleration_m_s2,
            "root_angular_acceleration_rad_s2": self.max_root_angular_acceleration_rad_s2,
            "actuated_joint_acceleration_rad_s2": self.max_actuated_joint_acceleration_rad_s2,
        }


@dataclasses.dataclass(frozen=True)
class PipelineConfig:
    gmr: GmrConfig = dataclasses.field(default_factory=GmrConfig)
    smoothing: SmoothingConfig = dataclasses.field(default_factory=SmoothingConfig)
    repair: RepairConfig = dataclasses.field(default_factory=RepairConfig)
    gates: GateConfig = dataclasses.field(default_factory=GateConfig)


_DEFAULT_SCENE = "assets/scenes/scene_g1_29dof_corpus.xml"
COLLISION_GROUP = 3
# Name of the ground plane geom in Holosoma's G1 scenes: an asset name, kept as the scene files spell it.
GROUND_GEOM = "floor"


def robot_collision_geoms(model: Any) -> list[int]:
    """Geoms of a MuJoCo model in ``COLLISION_GROUP`` that belong to the robot, not to the world body."""
    return [
        geom
        for geom in range(model.ngeom)
        if int(model.geom_group[geom]) == COLLISION_GROUP and int(model.geom_bodyid[geom]) != 0
    ]


def default_scene_xml() -> Path:
    """The G1 model the corpus was retargeted on.

    ``assets/g1_29dof_corpus.xml`` is Holosoma's ``g1_29dof.xml`` without its mesh geoms and assets and with a
    ``torso_link`` mass of 8.8665 kg; the scene adds Holosoma's ground plane. It is the retargeting model only, not a
    training plant.
    """
    path = Path(__file__).resolve().parent / _DEFAULT_SCENE
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; pass --scene-xml (a G1 scene with group-3 collision geoms)")
    return path
