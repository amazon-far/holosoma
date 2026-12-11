"""Rewrite checkpoints and run configs saved by holosoma-tracker v1.0 so that the current holosoma reloads them.

    python -m holosoma_tracker.tools.migrate_v1_checkpoints model_40000.pt [holosoma_config.yaml ...]

writes ``model_40000.migrated.pt`` (``holosoma_config.migrated.yaml``) next to each input. Of a checkpoint only the
``experiment_config`` changes. A v1.0 config names the joint drive in ``controller.control_mode`` (the action term
class selects it now), spells the history initialization ``"zero"`` / ``"repeat_first"`` (now ``"zero_pad"`` /
``"repeat_first_valid_obs"``), carries ``training.preprocess_hook``, ``training.preprocess_hook_kwargs`` and
``reward.check_finite``, which no longer exist, and names the Model 15 URDF by its former holosoma path
``g1/g1_29dof_with_hand.urdf`` (now ``@holosoma_tracker/robots/g1_29dof_with_hand.urdf``). For a run loaded through a
``wandb://`` reference, rewrite its ``config.yaml`` or evaluate a downloaded, migrated checkpoint.
"""

from __future__ import annotations

import argparse
import copy
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
import yaml

from holosoma_tracker.robots.urdf import G1_WITH_HAND_PATH

HISTORY_INITIALIZATION = {"zero": "zero_pad", "repeat_first": "repeat_first_valid_obs"}
"""v1.0 spelling of each ``ObsGroupCfg.history_initialization``."""

REMOVED_FIELDS = (("training", "preprocess_hook"), ("training", "preprocess_hook_kwargs"), ("reward", "check_finite"))
"""``(section, field)`` of the v1.0 fields that no longer exist."""

URDF_FILES = {"g1/g1_29dof_with_hand.urdf": G1_WITH_HAND_PATH}
"""v1.0 ``robot.asset.urdf_file`` of each URDF that moved into this package."""


def migrate(config: dict[str, Any]) -> dict[str, Any]:
    """A copy of the saved experiment config ``config`` in the current schema."""
    config = copy.deepcopy(config)
    for section, name in REMOVED_FIELDS:
        values = config.get(section)
        if isinstance(values, dict):
            values.pop(name, None)
    for term in ((config.get("action") or {}).get("terms") or {}).values():
        controller = term.get("controller")
        if isinstance(controller, dict):
            controller.pop("control_mode", None)
    for group in ((config.get("observation") or {}).get("groups") or {}).values():
        mode = group.get("history_initialization")
        if mode in HISTORY_INITIALIZATION:
            group["history_initialization"] = HISTORY_INITIALIZATION[mode]
    asset = (config.get("robot") or {}).get("asset")
    if isinstance(asset, dict) and asset.get("urdf_file") in URDF_FILES:
        asset["urdf_file"] = URDF_FILES[asset["urdf_file"]]
    return config


def migrate_file(path: Path) -> Path:
    """Write the migrated copy of the checkpoint (``.pt``) or run config (``.yaml``) ``path``; returns its path."""
    destination = path.with_name(f"{path.stem}.migrated{path.suffix}")
    if path.suffix == ".pt":
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        checkpoint["experiment_config"] = migrate(checkpoint["experiment_config"])
        torch.save(checkpoint, destination)
    elif path.suffix in (".yaml", ".yml"):
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        destination.write_text(yaml.safe_dump(migrate(config), sort_keys=False), encoding="utf-8")
    else:
        raise ValueError(f"{path}: expected a checkpoint (.pt) or a run config (.yaml)")
    return destination


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paths", nargs="+", type=Path, help="checkpoints (.pt) or run configs (.yaml)")
    for path in parser.parse_args(argv).paths:
        print(migrate_file(path))


if __name__ == "__main__":
    main()
