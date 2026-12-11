"""Training preparation of the Holosoma tracker presets (``holosoma_tracker.train``)."""

from __future__ import annotations

import os

import torch
from loguru import logger

from holosoma.config_types.experiment import ExperimentConfig
from holosoma_tracker.agents.config import TrackerFastSACConfig, TrackerPPOConfig

_PREPARED: dict[str, bool] = {"tracker_learner": False}
"""Whether this process ran :func:`prepare_training` for a tracker learner."""


def prepare_training(config: ExperimentConfig) -> ExperimentConfig:
    """Check the distributed rank and set the matmul precision of the tracker PPO and FastSAC; other learners keep
    torch's settings.

    Every rank seeds itself with ``training.seed`` plus its rank: the environment does (global generators and keyed
    domain randomization), and ``TrackerPPO.setup`` reseeds with the same value after building the networks. With
    ``allow_tf32`` float32 matmuls and convolutions use TF32, and unless ``training.torch_deterministic`` is set cuDNN
    neither benchmarks nor restricts itself to deterministic kernels.
    """
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 0 or not 0 <= rank < world_size:
        raise RuntimeError(f"invalid distributed rank {rank} of {world_size}")
    algo = config.algo.config
    if not isinstance(algo, TrackerPPOConfig | TrackerFastSACConfig):
        return config
    torch.backends.cuda.matmul.allow_tf32 = algo.allow_tf32
    torch.backends.cudnn.allow_tf32 = algo.allow_tf32
    if not config.training.torch_deterministic:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = False
    _PREPARED["tracker_learner"] = True
    return config


def warn_unless_prepared() -> None:
    """Log a warning when a tracker learner trains in a process that did not run :func:`prepare_training`."""
    if not _PREPARED["tracker_learner"]:
        logger.warning(
            "prepare_training did not run, so this run's TF32 / cuDNN settings are not the release recipe's: "
            "launch tracker training with python -m holosoma_tracker.train"
        )


__all__ = ["prepare_training", "warn_unless_prepared"]
