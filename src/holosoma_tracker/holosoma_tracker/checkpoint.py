"""Convert a tracker training checkpoint into a release checkpoint.

A release checkpoint keeps what resuming or fine-tuning needs: the actor and critic weights, the observation
normalizers, the optimizer state and the iteration. It drops the environment state a training run saves (sampler
counters tied to that run's corpus, episode statistics) and every other key, and records the release preset's
experiment config in place of the run's. The weights are loaded strictly into the preset's networks before anything
is written.

    holosoma-tracker-convert-checkpoint model_40000.pt holosoma_local.pt --experiment holosoma-local
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from holosoma.config_types.experiment import ExperimentConfig
from holosoma_tracker.agents.config import TrackerPPOConfig
from holosoma_tracker.agents.modules import PassThroughNormalizer, RunningMeanStd, TrackerActor, TrackerCritic
from holosoma_tracker.agents.ppo import build_actor_network, build_critic_network
from holosoma_tracker.config_values.experiment import holosoma_local, holosoma_local_base
from holosoma_tracker.networks.local import OBS_DIM

EXPERIMENTS: dict[str, ExperimentConfig] = {
    "holosoma-local": holosoma_local,
    "holosoma-local-base": holosoma_local_base,
}
STATE_KEYS = (
    "actor_model_state_dict",
    "critic_model_state_dict",
    "actor_optimizer_state_dict",
    "critic_optimizer_state_dict",
    "actor_obs_normalizer_state_dict",
    "critic_obs_normalizer_state_dict",
)
REQUIRED_KEYS = tuple(key for key in STATE_KEYS if key != "actor_obs_normalizer_state_dict") + ("iter",)
"""Keys every tracker training checkpoint has (the actor normalizer is empty: the actor reads raw observations)."""


def _ppo_config(experiment: ExperimentConfig) -> TrackerPPOConfig:
    config = experiment.algo.config
    if not isinstance(config, TrackerPPOConfig):
        raise TypeError(f"expected a tracker PPO preset, got {type(config).__name__}")
    return config


def check_release_networks(checkpoint: dict[str, Any], experiment: ExperimentConfig) -> None:
    """Load the checkpoint's weights and normalizers strictly into the preset's networks (raises on a mismatch)."""
    config = _ppo_config(experiment)
    actor_weights = checkpoint["actor_model_state_dict"]
    critic_weights = checkpoint["critic_model_state_dict"]
    num_actions = int(actor_weights["std"].numel())
    actor = TrackerActor(
        build_actor_network(config.module_dict.actor, OBS_DIM, num_actions),
        num_actions,
        init_noise_std=config.init_noise_std,
        min_noise_std=config.module_dict.actor.min_noise_std,
        max_noise_std=config.max_noise_std,
    )
    actor.load_state_dict(actor_weights, strict=True)
    critic_dim = int(critic_weights["critic_module.mlp.0.weight"].shape[1])
    TrackerCritic(build_critic_network(config.module_dict.critic, critic_dim)).load_state_dict(critic_weights)
    RunningMeanStd(critic_dim).load_state_dict(checkpoint["critic_obs_normalizer_state_dict"], strict=True)
    PassThroughNormalizer().load_state_dict(checkpoint.get("actor_obs_normalizer_state_dict") or {}, strict=True)


def convert_checkpoint(
    source: str | Path, destination: str | Path, *, experiment: str = "holosoma-local"
) -> dict[str, Any]:
    """Write the release checkpoint of ``source`` to ``destination``; returns what was kept and dropped."""
    if experiment not in EXPERIMENTS:
        raise ValueError(f"Unknown experiment {experiment!r}; expected one of {sorted(EXPERIMENTS)}")
    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve():
        raise ValueError("Source and destination must differ")
    checkpoint: dict[str, Any] = torch.load(source, map_location="cpu", weights_only=False)
    missing = [key for key in REQUIRED_KEYS if key not in checkpoint]
    if missing:
        raise ValueError(f"{source} is not a tracker training checkpoint: missing {missing}")
    preset = EXPERIMENTS[experiment]
    check_release_networks(checkpoint, preset)
    iteration = int(checkpoint["iter"])
    release: dict[str, Any] = {key: checkpoint.get(key) for key in STATE_KEYS}
    release["actor_obs_normalizer_state_dict"] = release["actor_obs_normalizer_state_dict"] or {}
    release.update(
        {"iter": iteration, "infos": None, "experiment_config": preset.to_serializable_dict(), "iteration": iteration}
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(release, destination)
    return {
        "source": source.name,
        "destination": str(destination),
        "experiment": experiment,
        "iteration": iteration,
        "kept": sorted(release),
        "dropped": sorted(set(checkpoint) - set(release)),
        "dropped_env_state": sorted(checkpoint.get("env_state") or {}),
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="training checkpoint (model_<iteration>.pt)")
    parser.add_argument("destination", type=Path, help="release checkpoint to write")
    parser.add_argument("--experiment", default="holosoma-local", choices=sorted(EXPERIMENTS))
    args = parser.parse_args(argv)
    print(json.dumps(convert_checkpoint(args.source, args.destination, experiment=args.experiment), indent=2))


__all__ = ["EXPERIMENTS", "REQUIRED_KEYS", "STATE_KEYS", "check_release_networks", "convert_checkpoint", "main"]

if __name__ == "__main__":
    main()
