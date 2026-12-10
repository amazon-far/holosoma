"""The Holosoma-Local presets resolve from the command line with their typed configs and take CLI overrides."""

from __future__ import annotations

from typing import Any

import pytest

from holosoma.config_values.experiment import get_annotated_experiment_config
from holosoma.utils.config_registry import parse_config
from holosoma_tracker.agents.config import TrackerPPOAlgoConfig, TrackerPPOConfig
from holosoma_tracker.command.config import TrackerMotionConfig
from holosoma_tracker.config_values.experiment import holosoma_local, holosoma_local_base

MOTION = "command.setup_terms.motion_command.params.motion_config"


def test_presets_use_center_of_mass_body_velocities() -> None:
    # Holosoma-Local trains on Isaac Lab's centre-of-mass body linear velocity, which the body velocity reward reads;
    # the core reports the link-origin velocity. The Holosoma-Local simulators report it
    # (holosoma_tracker.simulator.isaacsim.IsaacSim and its filtered_pairs subclass).
    assert holosoma_local.simulator is not None and holosoma_local_base.simulator is not None
    assert holosoma_local.simulator._target_ == "holosoma_tracker.simulator.filtered_pairs.IsaacSim"
    assert holosoma_local_base.simulator._target_ == "holosoma_tracker.simulator.isaacsim.IsaacSim"


@pytest.mark.parametrize(
    ("name", "preset"), [("holosoma-local", holosoma_local), ("holosoma-local-base", holosoma_local_base)]
)
def test_cli_resolves_the_preset_with_its_typed_configs(name: str, preset: Any) -> None:
    parsed = parse_config(get_annotated_experiment_config, args=[f"exp:{name}"])
    assert parsed.to_serializable_dict() == preset.to_serializable_dict()
    assert isinstance(parsed.algo, TrackerPPOAlgoConfig)
    assert isinstance(parsed.algo.config, TrackerPPOConfig)
    assert isinstance(parsed.command.setup_terms["motion_command"].params["motion_config"], TrackerMotionConfig)


def test_cli_overrides_the_training_scale_and_the_corpus() -> None:
    parsed = parse_config(
        get_annotated_experiment_config,
        args=[
            "exp:holosoma-local",
            "--training.num_envs=262144",
            "--algo.config.num_learning_iterations=1000",
            f"--{MOTION}.motion_dir=/corpus",
            f"--{MOTION}.motion_catalog=/corpus/catalog.txt",
        ],
    )
    motion_config = parsed.command.setup_terms["motion_command"].params["motion_config"]
    assert parsed.training.num_envs == 262144
    assert parsed.algo.config.num_learning_iterations == 1000
    assert isinstance(motion_config, TrackerMotionConfig)
    assert (motion_config.motion_dir, motion_config.motion_catalog) == ("/corpus", "/corpus/catalog.txt")
    assert motion_config.upper_body_replacement_prob == 0.25
