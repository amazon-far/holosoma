"""Configuration of the tracker PPOs and FastSAC (no torch import: presets are parsed before the simulator starts)."""

from __future__ import annotations

from dataclasses import field
from typing import Literal

from pydantic.dataclasses import dataclass

from holosoma.config_types.algo import FastSACAlgoConfig, FastSACConfig, PPOAlgoConfig, PPOConfig


@dataclass(frozen=True)
class TrackerLearnerConfig:
    """Learner settings every tracker recipe shares: matmul precision, the exported contract and the frame order."""

    allow_tf32: bool = True
    """Run float32 matmuls and convolutions on TF32 tensor cores (applied by the tracker's preprocess hook)."""

    export_spec: str = "holosoma-local"
    """Deploy spec of the exported ONNX contract (a name in ``holosoma_inference.tools.tracker_specs.SPECS``)."""

    export_robot: str = "g1-29dof-model15"
    """Robot preset the exported contract records as the policy's plant (``holosoma_tracker_robot``)."""

    frame_order: str = "tracker"
    """Control-frame order of the ``TrackerManager``: ``"tracker"``, the frame, reset and random-draw order of the
    Holosoma tracker recipe, or ``"core"``, the core ``PolicyTask`` order (see ``envs.tracker_manager``)."""


# The learner configs list TrackerLearnerConfig first among their bases and their own fields in a base of their own,
# so the shared fields stay last in the field order of the serialized configs.
@dataclass(frozen=True)
class _NoiseBoundedPPOConfig(PPOConfig):
    max_noise_std: float | None = 0.5
    """Upper bound of the policy standard deviation (``min_noise_std`` of the actor module is the lower bound)."""


@dataclass(frozen=True)
class TrackerPPOConfig(TrackerLearnerConfig, _NoiseBoundedPPOConfig):
    """PPO settings plus the tracker policy's noise bound and the tracker learner settings."""


@dataclass(frozen=True)
class TrackerPPOAlgoConfig(PPOAlgoConfig):
    """Algorithm wrapper selecting ``TrackerPPO``."""

    config: TrackerPPOConfig


@dataclass(frozen=True)
class TransformerConfig:
    """Token mixer of the Holosoma-Global actor (``holosoma_tracker.networks.global_tracker``)."""

    d_model: int = 384
    """Token embedding width."""

    n_heads: int = 6
    """Attention heads per layer."""

    n_layers: int = 4
    """Number of transformer blocks."""

    mlp_ratio: int = 4
    """Hidden width of each block's MLP, as a multiple of ``d_model``."""

    recon_hidden_dims: list[int] = field(default_factory=lambda: [512])
    """Hidden dimensions of the auxiliary reference-reconstruction head."""

    pose_validity_input: bool = False
    """The last actor input is a pose-validity flag (Holosoma-Global with Super Odometry)."""


@dataclass(frozen=True)
class GlobalPPOConfig(PPOConfig):
    """PPO settings plus the Holosoma-Global actor's transformer and the checkpoint loading."""

    transformer: TransformerConfig = field(default_factory=TransformerConfig)
    """The actor's transformer; ``module_dict.actor.layer_config`` sets its action head."""

    checkpoint_load_mode: Literal["resume", "warm_start"] = "resume"
    """How ``training.checkpoint`` is loaded. ``resume`` continues the run (iteration counter, optimizer learning rates
    and environment state are restored). ``warm_start`` starts a new run from the checkpoint: networks and
    normalizers are loaded (optimizer moments too when ``load_optimizer`` is set), the iteration counter restarts at 0,
    the configured learning rates are used and the environment state is not restored."""


@dataclass(frozen=True)
class GlobalPPOAlgoConfig(PPOAlgoConfig):
    """Algorithm wrapper selecting ``GlobalPPO``."""

    config: GlobalPPOConfig


@dataclass(frozen=True)
class _OffPolicyRecipeConfig(FastSACConfig):
    obs_norm_clip: float = 10.0
    """Clip of the normalized actor and critic observations."""

    reward_norm_eps: float = 1e-4
    """Rewards are scaled by ``1 / (sigma + reward_norm_eps)``, with ``sigma`` the running root mean square of the
    discounted return over all environments and ranks."""

    zeta_mu: float = 2.0
    """Exponent of the truncated Zeta distribution of the number of steps an exploration noise draw is held."""

    zeta_max: int = 16
    """Longest hold of an exploration noise draw, in environment steps (1 redraws the noise every step)."""

    lr_warmup_steps: int = 1000
    """Linear learning-rate warmup, in iterations; a cosine to ``lr_end_factor`` follows until
    ``lr_schedule_iterations``."""

    lr_end_factor: float = 0.5
    """Learning rate at ``lr_schedule_iterations``, as a fraction of the configured learning rates."""

    lr_schedule_iterations: int | None = None
    """Iterations the learning-rate cosine spans; None: ``num_learning_iterations``. A run shorter than its cosine
    stops before the learning rate reaches ``lr_end_factor``."""

    leg_torque_headroom: bool = True
    """Extend the tanh bound of the hip (pitch, roll, yaw), knee and ankle-pitch joints by ``effort / kp``, so the PD
    target can command full effort with the joint at its limit."""

    replay_dtype: str = "float16"
    """Storage dtype of the replayed observations, ``"float16"`` or ``"float32"``."""

    sampler_env_steps: int = 24
    """Environment steps per end-of-iteration call of the motion command (counter averaging, distribution refresh,
    pool turnover): a 24-step PPO iteration, so the sampler runs at the PPO recipe's rate per environment step."""


@dataclass(frozen=True)
class TrackerFastSACConfig(TrackerLearnerConfig, _OffPolicyRecipeConfig):
    """FastSAC settings plus the learner of the tracker's off-policy recipe (see ``holosoma_tracker.agents.fast_sac``)
    and the tracker learner settings."""


@dataclass(frozen=True)
class TrackerFastSACAlgoConfig(FastSACAlgoConfig):
    """Algorithm wrapper selecting ``TrackerFastSAC``."""

    config: TrackerFastSACConfig


__all__ = [
    "GlobalPPOAlgoConfig",
    "GlobalPPOConfig",
    "TrackerFastSACAlgoConfig",
    "TrackerFastSACConfig",
    "TrackerLearnerConfig",
    "TrackerPPOAlgoConfig",
    "TrackerPPOConfig",
    "TransformerConfig",
]
