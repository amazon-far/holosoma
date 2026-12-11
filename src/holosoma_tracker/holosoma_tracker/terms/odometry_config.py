"""Configuration of the odometry-error randomization of Holosoma-Global with Super Odometry
(``holosoma_tracker.terms.odometry``; no torch import: presets are parsed before the simulator starts)."""

from __future__ import annotations

from dataclasses import field

from pydantic.dataclasses import dataclass


@dataclass(frozen=True)
class OdometryErrorModel:
    """Error process of a world-frame root-pose estimator (e.g. lidar-inertial odometry).

    Per episode, from its first step k = 0 (``s`` = the episode's scale, see
    ``holosoma_tracker.terms.odometry``): yaw, xy and z random walks; a yaw bias of random sign;
    an xy drift proportional to the distance travelled, along a random per-episode direction; a z
    bias; a lagged, biased and noisy velocity estimate. Biases ramp in over ``onset_ramp_s``.
    """

    yaw_bias_rad: float = 0.0
    """Magnitude of the per-episode yaw bias (rad); its sign is drawn per episode."""
    yaw_rw_rad_per_sqrt_s: float = 0.0
    """Yaw random-walk intensity (rad per sqrt(s))."""
    yaw_white_rad: float = 0.0
    """Yaw white-noise standard deviation (rad)."""
    xy_drift_per_m: float = 0.0
    """Horizontal drift per metre travelled, along the episode's random direction."""
    xy_rw_m_per_sqrt_s: float = 0.0
    """Horizontal random-walk intensity (m per sqrt(s)) per axis."""
    xy_white_m: float = 0.0
    """Horizontal white-noise standard deviation (m) per axis."""
    z_bias_m: float = 0.0
    """Vertical bias (m)."""
    z_rw_m_per_sqrt_s: float = 0.0
    """Vertical random-walk intensity (m per sqrt(s))."""
    z_white_m: float = 0.0
    """Vertical white-noise standard deviation (m)."""
    vel_bias_mps: float = 0.0
    """Magnitude of the velocity bias (m/s), along the episode's random horizontal direction."""
    vel_white_mps: float = 0.0
    """Velocity white-noise standard deviation (m/s) per axis."""
    vel_lag_alpha: float = 0.0
    """EMA factor of the velocity estimate, in [0, 1)."""
    onset_ramp_s: float = 0.0
    """Time (s) over which the biases ramp in from the episode start; 0 applies them at once."""

    scale: float = 1.0
    """Multiplier of every magnitude."""
    heavy_tail_prob: float = 0.0
    """Per-episode probability that the episode's magnitudes are further scaled by ``heavy_tail_scale``."""
    heavy_tail_scale: float = 1.0
    """Extra magnitude factor of a heavy-tailed episode."""

    stale_prob: float = 0.0
    """Per-episode probability of one stale event: at ``t0 ~ U[stale_start_s]`` the estimate freezes for
    ``U[stale_dur_s]`` and is reported invalid; on return the position error jumps by ``U[reloc_xy_m]``
    (random xy direction) and the yaw by ``+-U[reloc_yaw_rad]``, both fading out over ``U[reloc_fade_s]``."""
    stale_start_s: tuple[float, float] = (1.0, 10.0)
    """Range of the stale event's start time (s)."""
    stale_dur_s: tuple[float, float] = (0.3, 7.0)
    """Range of the stale event's duration (s)."""
    reloc_xy_m: tuple[float, float] = (0.0, 0.0)
    """Range of the position jump on re-localization (m)."""
    reloc_yaw_rad: tuple[float, float] = (0.0, 0.0)
    """Range of the yaw jump on re-localization (rad), of random sign."""
    reloc_fade_s: tuple[float, float] = (1.0, 1.0)
    """Range of the time (s) over which the re-localization jump fades out."""


@dataclass(frozen=True)
class OdometryBiasModel:
    """Per-episode constant odometry bias, ramped in linearly over ``ramp_steps`` control steps.

    A frame-yaw error about the world z axis, a world-frame xy/z position offset and a velocity
    bias, each drawn uniformly in ``+-range * strength`` at every episode start.
    """

    yaw_range_rad: float = 0.2
    """Frame-yaw error range (rad)."""
    xy_range_m: float = 0.2
    """Horizontal position offset range (m) per axis."""
    z_range_m: float = 0.15
    """Vertical position offset range (m)."""
    vel_range_xy_mps: float = 0.2
    """Horizontal velocity bias range (m/s) per axis."""
    vel_range_z_mps: float = 0.05
    """Vertical velocity bias range (m/s)."""
    ramp_steps: int = 250
    """Control steps over which the bias ramps in."""
    strength: float = 1.0
    """Multiplier of every range."""


@dataclass(frozen=True)
class OdometryCrossfade:
    """Cross-fade from the per-episode bias model (plus white noise) to the odometry error process.

    The fade weight is ``c = min(1, iteration / iterations)`` with ``iteration`` counted in
    ``steps_per_iteration`` control steps; each corrupted channel is
    ``clean + (1 - c) * (bias channel + white noise - clean) + c * (error-process channel - clean)``.
    ``iterations = 0`` uses the error process only.
    """

    iterations: int = 0
    """Training iterations over which the fade weight rises from 0 to 1."""
    steps_per_iteration: int = 24
    """Control steps per training iteration."""
    bias: OdometryBiasModel = field(default_factory=OdometryBiasModel)
    """The per-episode bias model the fade starts from."""
    root_pos_noise: float = 0.1
    """Uniform white-noise magnitude of the bias model on the root-position delta (m)."""
    root_ori_noise: float = 0.05
    """Uniform white-noise magnitude of the bias model on the 6D root orientation."""
    keypoint_noise: float = 0.05
    """Uniform white-noise magnitude of the bias model on the key-point poses."""
    base_lin_vel_noise: float = 1.0
    """Uniform white-noise magnitude of the bias model on the base linear velocity (m/s); applied after the pose-dropout
    windows."""


@dataclass(frozen=True)
class PoseDropoutModel:
    """Windows during which the world-pose inputs are lost (zeroed) or replaced by a drifting belief.

    Each window draws its mode once: belief with probability ``belief_fraction``, zeroed otherwise.
    Pose validity is reported 0 inside every window.
    """

    start_prob: float = 0.005
    """Per-step probability that a window starts (outside a window)."""
    reset_prob: float = 0.1
    """Probability that an episode starts inside a window."""
    length_steps: tuple[int, int] = (50, 500)
    """Window length range (control steps, inclusive)."""
    belief_fraction: float = 0.5
    """Probability that a window is a belief window."""
    belief_drift_rms_m: float = 0.15
    """Per-axis RMS of the belief position drift after ``belief_drift_horizon_steps`` steps in a window."""
    belief_drift_horizon_steps: int = 3000
    """Steps over which the belief drift reaches ``belief_drift_rms_m``."""
    belief_vel_sigma: float = 0.05
    """White velocity noise inside belief windows (m/s)."""
    belief_vel_bias_sigma: float = 0.02
    """Per-window velocity bias (m/s)."""
    belief_reanchor_steps: int = 25
    """Steps over which a belief error decays linearly to zero after its window ends."""


MEASURED_ODOMETRY_ERROR = OdometryErrorModel(
    yaw_bias_rad=0.07084872359007627,
    yaw_rw_rad_per_sqrt_s=0.0038618747584094,
    yaw_white_rad=0.003073133357808957,
    xy_drift_per_m=0.07198474289160395,
    xy_rw_m_per_sqrt_s=0.007738058612314267,
    xy_white_m=0.009626367959873688,
    z_bias_m=0.03514655019704095,
    z_rw_m_per_sqrt_s=0.006321695471305843,
    z_white_m=0.014098865673352019,
    vel_bias_mps=0.011560591964455582,
    vel_white_mps=0.09280794608853991,
    vel_lag_alpha=0.5,
    onset_ramp_s=1.0,
    heavy_tail_prob=0.15,
    heavy_tail_scale=2.0,
    stale_prob=0.25,
    stale_start_s=(1.0, 10.0),
    stale_dur_s=(0.3, 7.0),
    reloc_xy_m=(0.2, 2.0),
    reloc_yaw_rad=(0.0, 0.17453292519943295),
    reloc_fade_s=(1.0, 5.0),
)
"""Root-pose estimator errors measured on a deployed lidar-inertial odometry (worst case over units)."""

__all__ = [
    "MEASURED_ODOMETRY_ERROR",
    "OdometryBiasModel",
    "OdometryCrossfade",
    "OdometryErrorModel",
    "PoseDropoutModel",
]
