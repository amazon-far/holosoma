"""Checkpoints and run configs of holosoma-tracker v1.0 reload after ``holosoma_tracker.tools.migrate_v1_checkpoints``.

``HOLOSOMA_TRACKER_V1_CHECKPOINTS`` names a directory of v1.0 checkpoints (``*.pt``) to check as well.
"""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml
from pydantic import ValidationError

from holosoma.config_values.experiment import get_annotated_experiment_config
from holosoma.utils.config_registry import parse_config
from holosoma.utils.eval_utils import _experiment_config_from_saved, _load_config_from_checkpoint
from holosoma_tracker.robots.urdf import G1_WITH_HAND_PATH
from holosoma_tracker.tools.migrate_v1_checkpoints import main, migrate

V1_CHECKPOINTS = os.environ.get("HOLOSOMA_TRACKER_V1_CHECKPOINTS")
V1_HISTORY_INITIALIZATION = {"zero_pad": "zero", "repeat_first_valid_obs": "repeat_first"}


def _current(name: str) -> dict[str, Any]:
    config: Any = parse_config(get_annotated_experiment_config, args=[f"exp:{name}"])
    return config.to_serializable_dict()


def _v1(config: dict[str, Any]) -> dict[str, Any]:
    """``config`` as holosoma-tracker v1.0 saved it."""
    config = copy.deepcopy(config)
    config["training"] |= {"preprocess_hook": "holosoma_tracker.hooks:prepare_training", "preprocess_hook_kwargs": "{}"}
    config["reward"]["check_finite"] = True
    config["robot"]["asset"]["urdf_file"] = "g1/g1_29dof_with_hand.urdf"
    for term in config["action"]["terms"].values():
        native = term["func"].endswith(":JointPositionTargetActionTerm")
        term["controller"]["control_mode"] = "implicit_position_target" if native else "explicit_torque"
    for group in config["observation"]["groups"].values():
        group["history_initialization"] = V1_HISTORY_INITIALIZATION[group["history_initialization"]]
    return config


@pytest.mark.parametrize("name", ["holosoma-local", "holosoma-global"])
def test_a_v1_config_reloads_after_migration(name: str) -> None:
    current = _current(name)
    v1 = _v1(current)

    with pytest.raises(ValidationError):
        _experiment_config_from_saved(copy.deepcopy(v1))
    assert migrate(v1) == current
    assert migrate(v1)["robot"]["asset"]["urdf_file"] == G1_WITH_HAND_PATH
    assert _experiment_config_from_saved(migrate(v1)).to_serializable_dict() == current


def test_checkpoints_and_run_configs_are_rewritten_next_to_the_input(tmp_path: Path) -> None:
    current = _current("holosoma-local")
    v1 = _v1(current)
    torch.save({"experiment_config": v1, "model": torch.arange(3)}, tmp_path / "model_1.pt")
    (tmp_path / "holosoma_config.yaml").write_text(yaml.safe_dump(v1), encoding="utf-8")

    main([str(tmp_path / "model_1.pt"), str(tmp_path / "holosoma_config.yaml")])

    checkpoint = torch.load(tmp_path / "model_1.migrated.pt", map_location="cpu", weights_only=False)
    assert torch.equal(checkpoint["model"], torch.arange(3))
    config, _ = _load_config_from_checkpoint(tmp_path / "model_1.migrated.pt")
    assert config.to_serializable_dict() == current
    assert yaml.safe_load((tmp_path / "holosoma_config.migrated.yaml").read_text(encoding="utf-8")) == current


@pytest.mark.skipif(not V1_CHECKPOINTS, reason="set HOLOSOMA_TRACKER_V1_CHECKPOINTS to a directory of v1.0 checkpoints")
def test_v1_checkpoints_reload_after_migration() -> None:
    assert V1_CHECKPOINTS is not None
    sources = sorted(Path(V1_CHECKPOINTS).glob("*.pt"))
    assert sources
    for source in sources:
        saved = torch.load(source, map_location="cpu", weights_only=False)["experiment_config"]
        with pytest.raises(ValidationError):
            _experiment_config_from_saved(copy.deepcopy(saved))
        migrated = _experiment_config_from_saved(migrate(saved))
        assert migrated.robot.asset.urdf_file == G1_WITH_HAND_PATH
