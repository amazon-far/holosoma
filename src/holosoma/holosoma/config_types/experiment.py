from __future__ import annotations

import dataclasses
import datetime
import json
from contextlib import AbstractContextManager
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Protocol, cast, runtime_checkable

import yaml
from pydantic import model_validator
from pydantic.dataclasses import dataclass

import holosoma.config_values.action
import holosoma.config_values.algo
import holosoma.config_values.command
import holosoma.config_values.curriculum
import holosoma.config_values.logger
import holosoma.config_values.observation
import holosoma.config_values.plugin
import holosoma.config_values.randomization
import holosoma.config_values.reward
import holosoma.config_values.robot
import holosoma.config_values.scene
import holosoma.config_values.sensor
import holosoma.config_values.simulator
import holosoma.config_values.termination
import holosoma.config_values.terrain
from holosoma.config_types.action import ActionManagerCfg
from holosoma.config_types.algo import AlgoConfig, JointSymmetryConfig
from holosoma.config_types.command import CommandManagerCfg
from holosoma.config_types.curriculum import CurriculumManagerCfg
from holosoma.config_types.heightfield import serialize_heightfield_generator
from holosoma.config_types.logger import LoggerConfig
from holosoma.config_types.observation import ObservationManagerCfg
from holosoma.config_types.plugin import PluginConfig
from holosoma.config_types.randomization import RandomizationManagerCfg
from holosoma.config_types.reward import RewardManagerCfg
from holosoma.config_types.robot import RobotConfig
from holosoma.config_types.scene import SceneConfig
from holosoma.config_types.sensor import LidarSensorConfig, SensorConfig
from holosoma.config_types.simulator import SimulatorConfig
from holosoma.config_types.termination import TerminationManagerCfg
from holosoma.config_types.terrain import TerrainManagerCfg
from holosoma.utils import config_utils
from holosoma.utils.config_registry import UseRegistry

if TYPE_CHECKING:
    from holosoma.envs.policy_task import PolicyTask

CONFIG_CLASS_KEY = config_utils.CONFIG_CLASS_KEY


def now_timestamp() -> str:
    return datetime.datetime.now(tz=datetime.timezone.utc).strftime("%Y%m%d_%H%M%S")


@runtime_checkable
class SupportsJointSymmetry(Protocol):
    """Algorithm configuration that declares joint symmetry."""

    use_symmetry: bool
    symmetry: JointSymmetryConfig


@dataclass(frozen=True)
class NightlyConfig:
    iterations: int
    metrics: dict[str, list[float | str]]


@dataclass(frozen=True)
class TrainingConfig:
    """Configuration for training execution and evaluation."""

    # Simulation settings
    headless: bool = True
    """Run simulation without rendering."""

    torch_deterministic: bool = False
    """Enable PyTorch deterministic mode."""

    multigpu: bool = False
    """Enable multi-GPU training."""

    # Environment settings
    num_envs: int = 4096
    """Number of parallel environments."""

    seed: int = 42
    """Random seed for reproducibility."""

    # Checkpoint settings
    checkpoint: str | None = None
    """Path to checkpoint for resuming training."""

    teacher_checkpoint: str | None = None
    """Optional path to a teacher-only checkpoint, loaded into the student-teacher
    policy's teacher branch after env+algo setup. Orthogonal to ``checkpoint``:
    ``checkpoint`` resumes full algo state (for distillation this includes student,
    critic, optimizer, storage); ``teacher_checkpoint`` only populates the frozen
    teacher MLP from a trained PPO-actor checkpoint."""

    # Logging settings
    project: str = "default_project"
    """Project name for logging. `logger.project` takes precedence if set."""

    name: str = "run"
    """Run name for logging. `logger.name` takes precedence if set."""

    # Evaluation settings
    max_eval_steps: int | None = None
    """Maximum number of evaluation steps (None for unlimited)."""

    export_onnx: bool = True
    """Export policy as ONNX model."""

    dr_seed_per_rank: bool = False
    """Key domain randomization on the process seed (``seed`` plus the global rank) instead of ``seed``, so ranks draw
    different randomizations for the same environment index."""


@dataclass(frozen=True)
class EvalOverridesConfig:
    headless: bool = False
    num_envs: int = 1
    disable_logger: bool = True
    max_episode_length_s: float = 100000.0
    randomize_tiles: bool = False
    """Use deterministic spawn at tile (0,0) for reproducible evaluation."""
    xy_offset_range: float = 0.0
    """Disable XY offset for deterministic spawn position."""


@dataclass(frozen=True)
class ExperimentConfig:
    """Top-level experiment configuration used by the Tyro CLI."""

    env_class: str = "holosoma.envs.policy_task.PolicyTask"

    # type[Any]: holosoma.config_types.env imports this module, so EnvConfig can't be named here.
    env_config_class: ClassVar[type[Any] | None] = None
    """EnvConfig subclass to build for the task, or None for EnvConfig. Fields it adds are filled from the
    experiment fields of the same name."""

    device: str | None = None
    """Device for the task. None (the default) resolves from the simulator backend and process
    rank, as ``RunSimConfig.device`` does; pass e.g. "cuda:0" to override. Not carried into eval."""

    training: TrainingConfig = TrainingConfig()
    algo: Annotated[AlgoConfig, UseRegistry(holosoma.config_values.algo.ALGO_REGISTRY)] = (
        holosoma.config_values.algo.ppo
    )
    simulator: Annotated[SimulatorConfig, UseRegistry(holosoma.config_values.simulator.SIMULATOR_REGISTRY)] = (
        holosoma.config_values.simulator.isaacsim
    )
    terrain: Annotated[TerrainManagerCfg, UseRegistry(holosoma.config_values.terrain.TERRAIN_REGISTRY)] = (
        holosoma.config_values.terrain.terrain_locomotion_plane
    )
    scene: Annotated[SceneConfig, UseRegistry(holosoma.config_values.scene.SCENE_REGISTRY)] = (
        holosoma.config_values.scene.empty
    )
    # Mounted sensors, declared per-key on the CLI as ``sensor.<name>:<variant>`` (resolved from
    # SENSOR_REGISTRY), optionally with per-key field overrides. The dict key becomes the sensor name.
    sensor: dict[str, Annotated[SensorConfig, UseRegistry(holosoma.config_values.sensor.SENSOR_REGISTRY)]] = (
        dataclasses.field(default_factory=dict)
    )
    # Plugins, declared per-key as ``plugin.<key>:<variant>`` (resolved from PLUGIN_REGISTRY),
    # optionally with per-key field overrides. Includes the camera-frame egress sinks (ROS2 publish,
    # viz window, video record) and any custom plugin. Built by the task at the end of its setup.
    plugin: dict[str, Annotated[PluginConfig, UseRegistry(holosoma.config_values.plugin.PLUGIN_REGISTRY)]] = (
        dataclasses.field(default_factory=dict)
    )
    observation: Annotated[
        ObservationManagerCfg | None, UseRegistry(holosoma.config_values.observation.OBSERVATION_REGISTRY)
    ] = holosoma.config_values.observation.none
    action: Annotated[ActionManagerCfg | None, UseRegistry(holosoma.config_values.action.ACTION_REGISTRY)] = (
        holosoma.config_values.action.none
    )
    reward: Annotated[RewardManagerCfg | None, UseRegistry(holosoma.config_values.reward.REWARD_REGISTRY)] = (
        holosoma.config_values.reward.none
    )
    termination: Annotated[
        TerminationManagerCfg | None, UseRegistry(holosoma.config_values.termination.TERMINATION_REGISTRY)
    ] = holosoma.config_values.termination.none
    randomization: Annotated[
        RandomizationManagerCfg | None, UseRegistry(holosoma.config_values.randomization.RANDOMIZATION_REGISTRY)
    ] = holosoma.config_values.randomization.none
    command: Annotated[CommandManagerCfg | None, UseRegistry(holosoma.config_values.command.COMMAND_REGISTRY)] = (
        holosoma.config_values.command.none
    )
    curriculum: Annotated[
        CurriculumManagerCfg | None, UseRegistry(holosoma.config_values.curriculum.CURRICULUM_REGISTRY)
    ] = holosoma.config_values.curriculum.none
    robot: Annotated[RobotConfig, UseRegistry(holosoma.config_values.robot.ROBOT_REGISTRY)] = (
        holosoma.config_values.robot.g1_29dof
    )
    logger: Annotated[LoggerConfig, UseRegistry(holosoma.config_values.logger.LOGGER_REGISTRY)] = (
        holosoma.config_values.logger.disabled
    )
    nightly: NightlyConfig | None = None

    eval_overrides: EvalOverridesConfig = EvalOverridesConfig()

    @model_validator(mode="after")
    def _validate_robot_references(self) -> ExperimentConfig:
        """Resolve action-controller gains and symmetry selections against the selected robot.

        These checks run at config time so invalid joint names or tags fail before a simulator starts.
        """
        if self.action is not None:
            for term_name, term in self.action.terms.items():
                if term.controller is None:
                    continue
                try:
                    term.controller.resolve_gains(self.robot)
                except ValueError as exc:
                    raise ValueError(
                        f"action term {term_name!r} controller does not resolve against the robot: {exc}"
                    ) from exc

        algo_config = self.algo.config
        if not getattr(algo_config, "use_symmetry", False):
            return self
        if not isinstance(algo_config, SupportsJointSymmetry):
            raise ValueError("algo.config.use_symmetry=True requires algo.config.symmetry.")
        symmetry = algo_config.symmetry

        robot_type = self.robot.asset.robot_type
        hint = "Declare the joint tags on the robot, override algo.config.symmetry, or set use_symmetry=False."
        try:
            symmetry.resolve(self.robot.joint_tags, self.robot.dof_names, what="algo.config.symmetry")
        except ValueError as exc:
            raise ValueError(
                f"algo.config.use_symmetry=True but algo.config.symmetry does not resolve against robot "
                f"'{robot_type}': {exc}. {hint}"
            ) from exc
        return self

    def get_nightly_config(self) -> ExperimentConfig:
        if self.nightly is None:
            raise ValueError("nightly config is missing.")

        return dataclasses.replace(
            self,
            algo=dataclasses.replace(
                self.algo,
                config=dataclasses.replace(  # type: ignore[arg-type]
                    self.algo.config,
                    num_learning_iterations=self.nightly.iterations,
                ),
            ),
        )

    def get_eval_config(self) -> ExperimentConfig:
        # Create eval spawn config with overrides
        eval_spawn_cfg = dataclasses.replace(
            self.terrain.terrain_term.spawn,
            randomize_tiles=self.eval_overrides.randomize_tiles,
            xy_offset_range=self.eval_overrides.xy_offset_range,
        )

        return dataclasses.replace(
            self,
            device=None,
            terrain=dataclasses.replace(
                self.terrain,
                terrain_term=dataclasses.replace(
                    self.terrain.terrain_term,
                    spawn=eval_spawn_cfg,
                ),
            ),
            simulator=dataclasses.replace(
                self.simulator,
                config=dataclasses.replace(
                    self.simulator.config,
                    sim=dataclasses.replace(
                        self.simulator.config.sim,
                        max_episode_length_s=self.eval_overrides.max_episode_length_s,
                    ),
                ),
            ),
            training=dataclasses.replace(
                self.training,
                headless=self.eval_overrides.headless,
                num_envs=self.eval_overrides.num_envs,
            ),
            logger=holosoma.config_values.logger.disabled if self.eval_overrides.disable_logger else self.logger,
        )

    def create_task(self) -> AbstractContextManager[PolicyTask]:
        """Return a context that builds the configured policy task and owns its resources."""
        from holosoma.config_types.env import get_tyro_env_config
        from holosoma.envs.policy_task import PolicyTask
        from holosoma.simulator.session import task_session

        return task_session(get_tyro_env_config(self), PolicyTask)

    def save_config(self, path: str) -> None:
        with open(path, "w") as file:
            yaml.safe_dump(self.to_serializable_dict(), file)

    def to_serializable_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly representation of the config."""
        # Directly using yaml.safe_dump does not handle string enums properly,
        # so round-trip through JSON to coerce typing objects into primitives.
        data = dataclasses.asdict(self)
        data[CONFIG_CLASS_KEY] = f"{type(self).__module__}.{type(self).__qualname__}"
        for name, plugin in self.plugin.items():
            cls = type(plugin)
            data["plugin"][name][CONFIG_CLASS_KEY] = f"{cls.__module__}.{cls.__qualname__}"
        for name, sensor in self.sensor.items():
            if isinstance(sensor, LidarSensorConfig):
                pattern_cls = type(sensor.pattern)
                data["sensor"][name]["pattern"][CONFIG_CLASS_KEY] = (
                    f"{pattern_cls.__module__}.{pattern_cls.__qualname__}"
                )
        for name, heightfield in self.scene.heightfields.items():
            data["scene"]["heightfields"][name]["generator"] = serialize_heightfield_generator(heightfield.generator)
        return cast("dict[str, Any]", json.loads(json.dumps(data, default=_serialize_set)))


def _serialize_set(value: Any) -> list[Any]:
    """Encode tag sets as sorted arrays while retaining strict errors for unsupported values."""
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")
