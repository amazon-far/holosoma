from __future__ import annotations

import dataclasses
import logging
import os
import re
import sys
import typing
from pathlib import Path
from pkgutil import resolve_name
from typing import Any, TypedDict, cast

import yaml
from loguru import logger
from omegaconf import DictConfig
from pydantic import TypeAdapter
from pydantic.dataclasses import dataclass
from tqdm import tqdm

# CONFIG_NAME is "holosoma_config.yaml" - the primary configuration file for Holosoma
# This file contains all settings for training and evaluation of models
from holosoma.config_types.experiment import CONFIG_CLASS_KEY, ExperimentConfig
from holosoma.config_types.plugin import PluginConfig, SceneHeightSensorConfig
from holosoma.config_types.sensor import (
    CustomLidarRayPatternConfig,
    GridLidarRayPatternConfig,
    LidarRayPatternConfig,
)
from holosoma.utils.config_migration import migrate_legacy_experiment_config
from holosoma.utils.config_utils import CONFIG_NAME
from holosoma.utils.file_cache import get_cached_file_path
from holosoma.utils.helpers import get_class
from holosoma.utils.logging import LoguruLoggingBridge
from holosoma.utils.path import resolve_path
from holosoma.utils.safe_torch_import import torch

_WANDB_PREFIX = "wandb://"
_WANDB_REFERENCE_FORMAT = f"{_WANDB_PREFIX}<entity>/<project>/<run_id>/[<artifact_name>]"


def _parse_wandb_reference(reference: str) -> tuple[str, str | None]:
    """Split a wandb:// URI into run path and optional artifact/checkpoint name."""

    remainder = reference[len(_WANDB_PREFIX) :]
    parts = remainder.split("/")
    if len(parts) < 3:
        raise ValueError(f"Invalid wandb URI: {reference}. Expected format {_WANDB_REFERENCE_FORMAT}")
    entity, project = parts[0], parts[1]
    run_id_index = 2
    if len(parts) > 3 and parts[2] == "runs":
        run_id_index = 3
    if run_id_index >= len(parts):
        raise ValueError(f"Invalid wandb URI: {reference}. Expected format {_WANDB_REFERENCE_FORMAT}")
    run_id = parts[run_id_index]
    artifact_start = run_id_index + 1
    wandb_run_path = f"{entity}/{project}/{run_id}"
    artifact_path = "/".join(parts[artifact_start:]) or None
    return wandb_run_path, artifact_path


def init_eval_logging() -> None:
    logger.remove()

    # Get log level from LOGURU_LEVEL environment variable or use INFO as default
    console_log_level = os.environ.get("LOGURU_LEVEL", "INFO").upper()
    logger.add(sys.stdout, level=console_log_level, colorize=True)

    logging.basicConfig(level=logging.DEBUG)
    logging.getLogger().addHandler(LoguruLoggingBridge())


@dataclass(frozen=True)
class CheckpointConfig:
    checkpoint: str | None = None
    """Path to a local checkpoint file, or W&B URI in the format `wandb://<entity>/<project>/<run_id>[/<checkpoint_name>]`."""


def load_saved_experiment_config(checkpoint_cfg: CheckpointConfig) -> tuple[ExperimentConfig, str | None]:
    """Load checkpoint configuration from either W&B run or local checkpoint.

    Returns
    -------
    (ExperimentConfig, str | None)
        Loaded experiment config and the originating wandb run path, if available.
    """

    checkpoint = checkpoint_cfg.checkpoint

    if checkpoint is None:
        raise ValueError("No checkpoint provided")

    checkpoint_str = str(checkpoint)
    if not checkpoint_str.startswith(_WANDB_PREFIX):
        checkpoint_path = Path(resolve_path(checkpoint_str))
        config, stored_wandb_path = _load_config_from_checkpoint(checkpoint_path)
        if stored_wandb_path:
            logger.info(f"Checkpoint originated from W&B run: {stored_wandb_path}")
        logger.info(f"Loaded experiment config from checkpoint: {checkpoint_path}")
        return config, stored_wandb_path

    wandb_run_path, _ = _parse_wandb_reference(checkpoint_str)

    # Construct wandb:// URI for the config file and use caching
    config_uri = f"{_WANDB_PREFIX}{wandb_run_path}/{CONFIG_NAME}"
    cached_config_path = get_cached_file_path(config_uri)

    with open(cached_config_path) as f:
        return _experiment_config_from_saved(yaml.safe_load(f)), wandb_run_path


def _load_config_from_checkpoint(checkpoint_path: Path) -> tuple[ExperimentConfig, str | None]:
    """Attempt to load the serialized ExperimentConfig from a checkpoint file."""

    checkpoint_contents = torch.load(checkpoint_path, map_location="cpu")
    config_data = checkpoint_contents["experiment_config"]
    return _experiment_config_from_saved(config_data), checkpoint_contents.get("wandb_run_path")


_LOCOMOTION_CLASS = "holosoma.envs.locomotion.locomotion_manager.LeggedRobotLocomotionManager"
_WBT_CLASS = "holosoma.envs.wbt.wbt_manager.WholeBodyTrackingManager"
_POLICY_TASK_CLASS = "holosoma.envs.policy_task.PolicyTask"


def _fold_task_subclass(data: dict[str, Any]) -> dict[str, Any]:
    """Move a config saved with the locomotion or WBT task class onto PolicyTask with the terms that replace it."""
    env_class = data.get("env_class", _LOCOMOTION_CLASS)
    if env_class not in (_LOCOMOTION_CLASS, _WBT_CLASS):
        return data
    data["env_class"] = _POLICY_TASK_CLASS
    if env_class == _LOCOMOTION_CLASS:
        randomization = data.get("randomization")
        if isinstance(randomization, dict):
            start_terms = randomization.get("episode_start_terms") or {}
            if "randomize_spawn" not in start_terms:
                spawn = {"func": "holosoma.managers.randomization.terms.locomotion:randomize_spawn", "params": {}}
                randomization["episode_start_terms"] = {"randomize_spawn": spawn, **start_terms}
        for term in _terms_named(data.get("curriculum"), ":AverageEpisodeLengthTracker"):
            term["params"] = {"base_num_envs": 4096, **(term.get("params") or {})}
    return data


def _terms_named(manager: Any, func_suffix: str) -> list[dict[str, Any]]:
    """Saved term dicts in a manager config whose ``func`` ends with ``func_suffix``."""
    if not isinstance(manager, dict):
        return []
    return [
        term
        for terms in manager.values()
        if isinstance(terms, dict)
        for term in terms.values()
        if isinstance(term, dict) and str(term.get("func", "")).endswith(func_suffix)
    ]


def _experiment_config_from_saved(config_data: dict[str, Any]) -> ExperimentConfig:
    """Transition historical saved fields; CLI/YAML inputs keep the current schema."""
    config_data = dict(config_data)
    class_path = config_data.pop(CONFIG_CLASS_KEY, None)
    config_class: type[ExperimentConfig] = ExperimentConfig
    if class_path is not None:
        try:
            config_class = get_class(class_path)
        except (ImportError, AttributeError):
            logger.warning(f"Saved config class {class_path} is not importable; loading it as ExperimentConfig.")
    if not issubclass(config_class, ExperimentConfig):
        raise TypeError(f"Saved config class {config_class.__name__} is not an ExperimentConfig subclass")
    data = _fold_task_subclass(migrate_legacy_experiment_config(config_data))
    # Stored metadata cannot define membership for the reserved canonical-name selection.
    robot = data.get("robot")
    if isinstance(robot, dict):
        for field in ("body_tags", "joint_tags"):
            tags = robot.get(field)
            if isinstance(tags, dict):
                tags.pop("#all", None)
    simulator = data.get("simulator", {}).get("config", {})
    if "mujoco_warp" in simulator:
        native = simulator["sim"].setdefault("mujoco", {})
        warp = native.setdefault("warp", {})
        for name, value in simulator.pop("mujoco_warp").items():
            if name in warp and warp[name] is not None and value is not None and warp[name] != value:
                raise ValueError(f"Saved config has conflicting mujoco_warp.{name} and sim.mujoco.warp.{name}")
            if warp.get(name) is None:
                warp[name] = value
    native = simulator.get("sim", {}).get("mujoco", {})
    gravity = native.pop("gravity", None)
    if gravity is not None:
        extra = native.setdefault("extra", {})
        if "gravity" in extra and extra["gravity"] != gravity:
            raise ValueError("Saved config has conflicting sim.mujoco.gravity and sim.mujoco.extra.gravity")
        extra["gravity"] = gravity
    plugins = data.get("plugin", {})
    if plugins:
        data["plugin"] = {name: _plugin_config_from_saved(name, value) for name, value in plugins.items()}
        height_slots = {
            fields["state_prefix"]: name
            for name, fields in plugins.items()
            if "state_prefix" in fields and isinstance(data["plugin"][name], SceneHeightSensorConfig)
        }
        if height_slots:
            _migrate_scene_height_rewards(data, height_slots)
    for name, sensor in data.get("sensor", {}).items():
        if not isinstance(sensor, dict):
            continue
        if "data_types" in sensor and "targets" in sensor:
            targets = sensor.pop("targets")
            if targets is not None:
                sensor.setdefault("isaacsim", {}).setdefault("targets", targets)
        pattern = sensor.get("pattern")
        if isinstance(pattern, dict):
            sensor["pattern"] = _lidar_pattern_from_saved(name, pattern)
    return _trainer_algo_config(config_class(**data), data.get("algo", {}).get("config", {}))


def _plugin_config_from_saved(name: str, values: dict[str, Any]) -> PluginConfig:
    fields = dict(values)
    class_path = fields.pop(CONFIG_CLASS_KEY, None)
    if not isinstance(class_path, str):
        raise ValueError(f"Saved plugin {name!r} has no config class. Load its original experiment configuration.")
    config_class: object = get_class(class_path)
    if not isinstance(config_class, type) or not issubclass(config_class, PluginConfig):
        raise ValueError(f"Saved plugin {name!r} has invalid config class {class_path!r}.")
    if issubclass(config_class, SceneHeightSensorConfig):
        fields.pop("state_prefix", None)
    return TypeAdapter(config_class).validate_python(fields)


def _migrate_scene_height_rewards(data: dict[str, Any], height_slots: dict[str, str]) -> None:
    terrain_off = data.get("terrain", {}).get("terrain_term", {}).get("mesh_type") == "none"
    for func, output in (("base_height", "base"), ("feet_phase", "feet")):
        for term in _terms_named(data.get("reward"), f"locomotion:{func}"):
            params = term.setdefault("params", {})
            key = params.pop("height_key", None)
            if "height_plugin" in params:
                continue
            if key is None and (not terrain_off or "scene_height" not in height_slots):
                continue
            prefix, _, field = (key or f"scene_height/{output}").rpartition("/")
            if field != output or prefix not in height_slots:
                raise ValueError(f"Saved {func} height_key {key!r} does not match a scene height sensor.")
            params["height_plugin"] = height_slots[prefix]


def _lidar_pattern_from_saved(name: str, values: dict[str, Any]) -> LidarRayPatternConfig:
    """Restore the pattern provider selected by a saved LiDAR."""
    fields = dict(values)
    class_path = fields.pop(CONFIG_CLASS_KEY, None)
    if class_path is None:
        config_class: object = CustomLidarRayPatternConfig if "ray_directions" in fields else GridLidarRayPatternConfig
    elif isinstance(class_path, str):
        config_class = resolve_name(class_path)
    else:
        raise ValueError(f"Saved LiDAR {name!r} has invalid pattern class {class_path!r}.")
    if not isinstance(config_class, type) or not issubclass(config_class, LidarRayPatternConfig):
        raise ValueError(f"Saved LiDAR {name!r} has invalid pattern class {class_path!r}.")
    return TypeAdapter(config_class).validate_python(fields)


def _trainer_algo_config(experiment: ExperimentConfig, saved_config: dict[str, Any]) -> ExperimentConfig:
    """Reload the saved ``algo.config`` as the type the trainer's ``config`` attribute declares.

    Raises ``ValueError`` if the saved config has fields that type does not define.
    """
    config: Any = experiment.algo.config
    declared = typing.get_type_hints(get_class(experiment.algo._target_)).get("config")
    if isinstance(declared, type) and declared is not type(config) and issubclass(declared, type(config)):
        config = TypeAdapter(declared).validate_python(saved_config)
    unknown = sorted(set(saved_config) - {f.name for f in dataclasses.fields(config)})
    if unknown:
        raise ValueError(
            f"Saved algo.config has fields {type(config).__name__} does not define: {unknown}. "
            "Install the package that defines this run's trainer."
        )
    algo: Any = experiment.algo
    return dataclasses.replace(experiment, algo=dataclasses.replace(algo, config=config))


class CheckpointMetadata(TypedDict):
    file_name: str
    """Name of the checkpoint file."""

    global_step: int
    """Global step of the checkpoint."""

    train_runtime: float | None
    """Number of seconds that have elapsed since the start of training."""

    num_samples: int | None
    """Number of training samples that have been collected up to the checkpoint."""


def get_all_checkpoint_metadata(override_config: DictConfig) -> list[CheckpointMetadata]:
    """Get all checkpoint names and their global steps from either W&B run or local directory.

    Parameters
    ----------
    override_config : DictConfig
        Configuration object containing:
        - wandb_run_path: str | None
            Path to the W&B run (e.g., 'username/project/run_id'). If None, checkpoint_dir must be provided.
        - checkpoint_dir: str | None
            Path to local directory containing checkpoints. If None, wandb_run_path must be provided.
        - checkpoint_names: list[str] | None
            List of checkpoint names to evaluate. If None, all checkpoints will be evaluated.

    Returns
    -------
    list[CheckpointMetadata]
        List of checkpoint metadata.

    Raises
    ------
    ValueError
        If neither wandb_run_path nor checkpoint_dir is provided.
    """
    import wandb

    def extract_global_step(filename: str) -> int | None:
        """Extract global step from checkpoint filename."""
        match = re.match(r"model_(\d+)\.pt", filename)
        if match:
            return int(match.group(1))
        return None

    checkpoint_metadata: list[CheckpointMetadata]
    if override_config.get("wandb_run_path", None) is not None:
        api = wandb.Api()
        run = api.run(override_config.wandb_run_path)
        # Get all files in the run
        files = run.files()
        # Filter for checkpoint files (assuming they end with .pt)
        checkpoint_names = [f.name for f in files if f.name.endswith(".pt") and extract_global_step(f.name) is not None]
        runtimes: dict[int, float] = {}
        num_samples: dict[int, int] = {}
        logger.info("Scanning W&B history to extract runtime data...")
        for hist in tqdm(run.scan_history(keys=["_runtime", "global_step", "Train/num_samples"])):
            hist_global_step = hist["global_step"]
            hist_runtime = hist["_runtime"]
            hist_num_samples = hist["Train/num_samples"]
            if hist_global_step is not None and hist_runtime is not None:
                runtimes[hist_global_step] = min(runtimes.get(hist_global_step, float("inf")), hist_runtime)
            if hist_global_step is not None and hist_num_samples is not None:
                num_samples[hist_global_step] = hist_num_samples
        checkpoint_metadata = []
        for checkpoint_name in checkpoint_names:
            checkpoint_global_step = extract_global_step(checkpoint_name)
            assert checkpoint_global_step is not None
            if checkpoint_global_step not in runtimes:
                logger.warning(
                    f"Checkpoint {checkpoint_name} and the corresponding global step {checkpoint_global_step} "
                    "has no _runtime data in W&B. Setting train_runtime to 0."
                )
            if checkpoint_global_step not in num_samples:
                logger.warning(
                    f"Checkpoint {checkpoint_name} and the corresponding global step {checkpoint_global_step} "
                    "has no Train/num_samples data in W&B. Setting num_samples to 0."
                )
            checkpoint_metadata.append(
                {
                    "file_name": checkpoint_name,
                    "global_step": checkpoint_global_step,
                    "train_runtime": runtimes.get(checkpoint_global_step, 0.0),
                    "num_samples": num_samples.get(checkpoint_global_step, 0),
                }
            )
    elif override_config.get("checkpoint_dir", None) is not None:
        checkpoint_dir = Path(resolve_path(override_config.checkpoint_dir))
        # Get all checkpoint files in the directory
        checkpoint_names = [f.name for f in checkpoint_dir.glob("*.pt") if extract_global_step(f.name) is not None]
        checkpoint_metadata = [
            {
                "file_name": checkpoint_name,
                "global_step": cast("int", extract_global_step(checkpoint_name)),
                "train_runtime": None,
                "num_samples": None,
            }
            for checkpoint_name in checkpoint_names
        ]
    else:
        raise ValueError("No checkpoint directory or wandb run path provided")

    if override_config.get("checkpoint_names", None) is not None:
        checkpoint_metadata = [
            metadata for metadata in checkpoint_metadata if metadata["file_name"] in override_config.checkpoint_names
        ]

    return sorted(checkpoint_metadata, key=lambda x: x["global_step"])


def load_checkpoint(checkpoint: str, log_dir: str) -> Path:
    """Download checkpoint from W&B or use local checkpoint.

    For W&B checkpoints, files are cached globally in ~/.cache/holosoma/file_cache/
    for performance, but also copied to log_dir for backward compatibility with
    downstream tools and users who expect checkpoints in log_dir.

    Parameters
    ----------
    checkpoint : str
        W&B checkpoint URI or path to local checkpoint file.
    log_dir : str
        Directory to save downloaded checkpoint. W&B checkpoints are copied here
        from the global cache.

    Returns
    -------
    Path
        Path to the checkpoint file in log_dir (for W&B) or original path (for local).
    """
    import shutil

    if checkpoint.startswith(_WANDB_PREFIX):
        # 1. Cache globally (fast on repeated access)
        cached_path = get_cached_file_path(checkpoint)
        logger.info(f"Checkpoint cached at: {cached_path}")

        # 2. Extract original filename from W&B URI to preserve it in log_dir
        run_path, artifact_path = _parse_wandb_reference(checkpoint)
        if artifact_path:
            checkpoint_filename = Path(artifact_path).name
        else:
            # Fallback to cache name if no artifact path in URI
            checkpoint_filename = Path(cached_path).name

        # 3. Copy to log_dir for backward compatibility. Prefix with the run_id so
        # checkpoints with the same filename from different runs (e.g. several
        # distillation teachers) don't overwrite each other.
        run_id = run_path.rsplit("/", 1)[-1]
        log_dir_path = Path(log_dir)
        log_dir_path.mkdir(parents=True, exist_ok=True)
        log_dir_checkpoint = log_dir_path / f"{run_id}_{checkpoint_filename}"

        # Copy if not already there or outdated
        if not log_dir_checkpoint.exists() or log_dir_checkpoint.stat().st_mtime < Path(cached_path).stat().st_mtime:
            shutil.copy2(cached_path, log_dir_checkpoint)
            logger.info(f"Copied checkpoint to log_dir: {log_dir_checkpoint}")
        else:
            logger.info(f"Checkpoint already in log_dir: {log_dir_checkpoint}")

        return log_dir_checkpoint

    # Any non-W&B path supported by the generic loader system.
    return Path(resolve_path(checkpoint))
