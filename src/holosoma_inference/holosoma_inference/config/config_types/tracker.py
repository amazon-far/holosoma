"""Task configuration for the Holosoma motion trackers."""

from __future__ import annotations

from typing import ClassVar, Literal

from pydantic.dataclasses import dataclass

from .task import TaskConfig


@dataclass(frozen=True)
class TrackerTaskConfig(TaskConfig):
    """Task configuration for Holosoma-Local and Holosoma-Global.

    The observation layout, joint order, gains and action scaling come from the checkpoint's tracker
    contract (``holosoma_inference.tracking.contract``); this config selects the reference clip and, for
    Holosoma-Global, the world root-pose source. The contract's history initialization is authoritative:
    ``wbt_history_initialization`` must match it, or the checkpoint fails to load.
    """

    NATIVE_FIELDS: ClassVar[tuple[str, ...]] = ("init_ramp_steps", "init_ramp_gains")
    """Fields beyond ``TaskConfig``'s that cross to the native engine (``holosoma_inference.native``)."""

    policy_type: str = "holosoma_tracker"
    """Policy class key in the ``holosoma.policies.by_type`` entry-point group."""

    ref_motion_path: str = ""
    """Reference motion NPZ (format in ``holosoma_inference.tracking.reference``). Required."""

    root_source: Literal["local", "mocap", "sim"] = "local"
    """World root-pose source of Holosoma-Global (``holosoma_inference.tracking.root_source``): ``mocap`` (a ROS 2
    PoseStamped topic), ``sim`` (the simulator bridge's odometry) or ``local`` (none). Holosoma-Local reads no root
    pose and requires ``local``."""

    mocap_pose_topic: str = ""
    """ROS 2 ``geometry_msgs/PoseStamped`` topic of the pelvis rigid body, for ``root_source=mocap``."""

    root_state_max_age_s: float = 0.5
    """A root source keeps its newest sample; while tracking, a sample older than this is a fault (<= 0 disables the
    check)."""

    damping_kd: float = 5.0
    """Derivative gain of the damping command (kp = 0 at the measured pose) the runner holds for 0.5 s whenever it
    exits: a normal end, an exception, SIGINT or SIGTERM. The C++ runner's ``runtime.damping_kd``."""

    init_ramp_steps: int = 500
    """Control ticks the init command takes to ramp to its target pose (500 = 10 s at 50 Hz)."""

    init_ramp_gains: Literal["policy", "stiff"] = "policy"
    """Gains during the init ramp: ``policy`` uses the model's gains, scaled by ``robot.interp_gain_scale``;
    ``stiff`` uses ``robot.stiff_startup_kp`` and ``robot.stiff_startup_kd``. With ``stiff``, the tracker also holds
    the stiff startup pose while the policy is stopped, and its init ramp runs from that hold to the reference's
    current frame."""

    def __post_init__(self):
        super().__post_init__()
        if not self.damping_kd >= 0.0:
            raise ValueError("--task.damping-kd must be a non-negative gain")
        if self.init_ramp_steps < 1:
            raise ValueError("--task.init-ramp-steps must be at least 1")
