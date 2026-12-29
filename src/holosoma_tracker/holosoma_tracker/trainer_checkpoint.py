"""Turn a released Holosoma-Tracker training checkpoint into the file ``holosoma.train_agent`` loads.

    holosoma-tracker-to-trainer-checkpoint holosoma_local.pt holosoma_local_trainer.pt

A released checkpoint holds the actor and critic weights, the observation normalizer statistics and a small config
(its experiment preset and joint order, among others). The trainer's file adds what its loader expects: ``iter`` 0, the
normalizers' ``count`` (the weight of the stored statistics against new observations), the Holosoma-Global actor
normalizer's mask of raw features, and the experiment config of the preset.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from holosoma_tracker.config_values import experiment as presets

PRESETS = {
    "exp:holosoma-local": "holosoma_local",
    "exp:holosoma-global": "holosoma_global",
    "exp:holosoma-global-superodom": "holosoma_global_superodom",
}
STATE_DICTS = (
    "actor_model_state_dict",
    "critic_model_state_dict",
    "actor_obs_normalizer_state_dict",
    "critic_obs_normalizer_state_dict",
)
NORMALIZER_COUNT = 100_000_000


def to_trainer_checkpoint(checkpoint: dict[str, Any]) -> dict[str, Any]:
    """The trainer's checkpoint of a released training checkpoint."""
    config = checkpoint["experiment_config"]
    if config["experiment"] not in PRESETS:
        raise ValueError(f"unknown experiment {config['experiment']!r}; expected one of {sorted(PRESETS)}")
    experiment = getattr(presets, PRESETS[config["experiment"]])
    if list(experiment.robot.dof_names) != list(config["dof_names"]):
        raise ValueError("the checkpoint's joint order is not the preset's")
    state = {name: dict(checkpoint[name]) for name in STATE_DICTS}
    if config["experiment"] == "exp:holosoma-local":
        state["critic_obs_normalizer_state_dict"]["count"] = torch.tensor(float(NORMALIZER_COUNT))
    else:
        for name in ("actor_obs_normalizer_state_dict", "critic_obs_normalizer_state_dict"):
            state[name]["count"] = torch.tensor(NORMALIZER_COUNT, dtype=torch.long)
        keep_raw = torch.zeros(state["actor_obs_normalizer_state_dict"]["_mean"].shape, dtype=torch.bool)
        keep_raw[..., -int(config["actor_obs_raw_tail"]) :] = True
        state["actor_obs_normalizer_state_dict"]["_keep_raw"] = keep_raw
    return {**state, "iter": 0, "experiment_config": experiment.to_serializable_dict()}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="released training checkpoint (<name>.pt)")
    parser.add_argument("destination", type=Path, help="checkpoint for the trainer to write")
    args = parser.parse_args(argv)
    checkpoint = torch.load(args.source, map_location="cpu", weights_only=True)
    torch.save(to_trainer_checkpoint(checkpoint), args.destination)
    print(f"{args.source} ({checkpoint['experiment_config']['experiment']}) -> {args.destination}")


if __name__ == "__main__":
    main()
