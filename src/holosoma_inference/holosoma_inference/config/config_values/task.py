"""Default task configurations for holosoma_inference."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from holosoma_inference.config.config_types.task import TaskConfig
from holosoma_inference.utils.config_registry import (
    ConfigRegistry,
    deprecated_defaults_alias,
    deprecated_get_defaults,
)

TASK_REGISTRY = ConfigRegistry(TaskConfig, group="holosoma.config.task")

_MODELS_DIR = Path(__file__).parent.parent.parent / "models"

# Locomotion task
locomotion = TaskConfig(
    model_path="",  # Must be provided by user
    rl_rate=50,  # validated to 50.0; the unvalidated default stays an int
    interface="lo",
)

# Whole-body tracking task
wbt = replace(
    locomotion,
    policy_action_scale=1.0,
    action_scales_by_effort_limit_over_p_gain=True,
    use_phase=False,
)

# Safety locomotion (FastSAC) — used as default secondary for dual-mode
safety_locomotion_g1 = replace(
    locomotion,
    model_path=str(_MODELS_DIR / "loco" / "g1_29dof" / "fastsac_g1_29dof.onnx"),
)

TASK_REGISTRY.add("locomotion", locomotion)
TASK_REGISTRY.add("wbt", wbt)
TASK_REGISTRY.add("safety_locomotion_g1", safety_locomotion_g1)

__getattr__ = deprecated_defaults_alias(__name__, TASK_REGISTRY)
get_defaults = deprecated_get_defaults(__name__, TASK_REGISTRY)
