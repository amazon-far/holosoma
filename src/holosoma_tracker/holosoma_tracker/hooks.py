"""Training preprocess hook of the Holosoma tracker presets (``training.preprocess_hook``)."""

from __future__ import annotations

import os

import torch

from holosoma.config_types.experiment import ExperimentConfig
from holosoma_tracker.agents.config import TrackerFastSACConfig, TrackerPPOConfig


def prepare_training(config: ExperimentConfig) -> ExperimentConfig:
    """Check the distributed rank and set the matmul precision of the tracker PPO and FastSAC.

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
    allow_tf32 = algo.allow_tf32 if isinstance(algo, TrackerPPOConfig | TrackerFastSACConfig) else False
    torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    torch.backends.cudnn.allow_tf32 = allow_tf32
    if not config.training.torch_deterministic:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = False
    return config


__all__ = ["prepare_training"]
