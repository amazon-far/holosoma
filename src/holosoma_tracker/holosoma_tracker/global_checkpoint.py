"""Give a Holosoma-Global checkpoint the pose-validity input, to warm-start ``exp:holosoma-global-superodom`` from it.

    holosoma-tracker-expand-pose-validity model_N.pt stage2_init.pt

- Actor: adds the pose-validity embedding (``validity_embed``), zero-initialized as the network initializes it, so
  the expanded actor's actions equal the source's for either validity value.
- Actor observation normalizer: one more feature (mean 0, variance 1), passed through raw like the tracking-mode bits.
- Critic and its normalizer: unchanged (the critic input does not change).
- The optimizer state, the environment state and the logged infos are dropped: the second stage starts with
  ``--algo.config.checkpoint_load_mode=warm_start --algo.config.load_optimizer=False``.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

VALIDITY_EMBED = "validity_embed"


def expand_pose_validity(checkpoint: dict[str, Any]) -> dict[str, Any]:
    """The checkpoint of a 1501-D Holosoma-Global actor as a warm start of the 1502-D pose-validity actor."""
    actor = dict(checkpoint["actor_model_state_dict"])
    if any(f".{VALIDITY_EMBED}." in key or key.startswith(f"{VALIDITY_EMBED}.") for key in actor):
        raise ValueError("the checkpoint already has a pose-validity input")
    embeds = [key for key in actor if key.endswith("history_embed.weight")]
    if len(embeds) != 1:
        raise ValueError(f"expected one history_embed in the actor, found {embeds}")
    prefix = embeds[0][: -len("history_embed.weight")]
    reference = actor[embeds[0]]
    d_model = reference.shape[0]
    actor[f"{prefix}{VALIDITY_EMBED}.weight"] = torch.zeros((d_model, 1), dtype=reference.dtype)
    actor[f"{prefix}{VALIDITY_EMBED}.bias"] = torch.zeros((d_model,), dtype=reference.dtype)

    normalizer = checkpoint.get("actor_obs_normalizer_state_dict")
    if normalizer is not None:
        normalizer = dict(normalizer)
        width = normalizer["_mean"].shape[-1]
        for key, value in {"_mean": 0.0, "_var": 1.0, "_std": 1.0, "_keep_raw": True}.items():
            if key not in normalizer:
                raise ValueError(f"the actor normalizer has no {key}")
            tensor = normalizer[key]
            if tensor.shape[-1] != width:
                raise ValueError(f"the actor normalizer's {key} has width {tensor.shape[-1]}, expected {width}")
            normalizer[key] = torch.cat((tensor, torch.full((*tensor.shape[:-1], 1), value, dtype=tensor.dtype)), -1)

    expanded = {
        "actor_model_state_dict": actor,
        "critic_model_state_dict": checkpoint["critic_model_state_dict"],
        "actor_obs_normalizer_state_dict": normalizer,
        "critic_obs_normalizer_state_dict": checkpoint.get("critic_obs_normalizer_state_dict"),
        "iter": checkpoint.get("iter", 0),
        "infos": None,
        "expanded_from": {"iter": checkpoint.get("iter"), "pose_validity_input": True},
    }
    for key in ("obs_dim_dict", "history_length_dict"):
        if key in checkpoint:
            expanded[key] = checkpoint[key]
    return expanded


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="checkpoint of exp:holosoma-global (model_<iteration>.pt)")
    parser.add_argument("destination", type=Path, help="warm start of exp:holosoma-global-superodom to write")
    args = parser.parse_args(argv)
    checkpoint = torch.load(args.source, map_location="cpu", weights_only=False)
    torch.save(expand_pose_validity(checkpoint), args.destination)
    print(f"{args.source} (iteration {checkpoint.get('iter')}) -> {args.destination}")


__all__ = ["VALIDITY_EMBED", "expand_pose_validity", "main"]

if __name__ == "__main__":
    main()
