from __future__ import annotations

import datetime
from collections.abc import Callable, Iterable, Mapping
from typing import Any, TypeVar

import numpy as np
from loguru import logger

from holosoma.config_types.env import EnvConfig
from holosoma.config_types.full_sim import FullSimConfig
from holosoma.config_types.randomization import RandomizationManagerCfg
from holosoma.config_types.termination import TerminationManagerCfg
from holosoma.hooks import HookHandle, HookRegistry, Phase, frame_base_rates
from holosoma.managers.action.terms.joint_control import native_joint_drive
from holosoma.managers.randomization import RandomizationManager
from holosoma.managers.termination import TerminationManager
from holosoma.managers.termination.base import TIMEOUT_REASON
from holosoma.managers.terrain import TerrainManager
from holosoma.simulator.base_simulator.base_simulator import BaseSimulator, _warn_deprecated
from holosoma.simulator.session import get_local_rank, get_process_seed, resolve_simulation_device
from holosoma.simulator.shared.object_registry import ObjectType
from holosoma.task_hooks import TASK_SLOT, EpisodeEnd, EpisodeStart, FrameEnd, PreStep
from holosoma.utils.common import seeding
from holosoma.utils.experiment_paths import get_experiment_dir, get_timestamp
from holosoma.utils.helpers import get_class
from holosoma.utils.rate import RateLimiter
from holosoma.utils.robot_name_resolver import RobotNameResolver
from holosoma.utils.safe_torch_import import torch
from holosoma.utils.torch_utils import to_torch


def _dr_base_seed(config: EnvConfig) -> int:
    """The seed that keys domain randomization: the process seed with ``training.dr_seed_per_rank``, else the seed."""
    return get_process_seed(config) if config.training.dr_seed_per_rank else config.training.seed


_Step = TypeVar("_Step")
_Key = TypeVar("_Key", PreStep, FrameEnd, EpisodeEnd, EpisodeStart)

_STEP_PHASES = {
    PreStep: Phase.PRE_STEP,
    FrameEnd: Phase.FRAME_END,
    EpisodeEnd: Phase.EPISODE_END,
    EpisodeStart: Phase.EPISODE_START,
}

# Methods BaseTask does not call; a subclass defining one raises. Delete the check after this date.
_REMOVED_OVERRIDES_CHECK_REMOVAL_DATE = datetime.date(2027, 3, 1)
_REMOVED_OVERRIDES = {
    "_prepare_reset": "hook Phase.EPISODE_END",
    "_reset_task_managers": "hook Phase.EPISODE_START, or replace a step in _episode_start_steps()",
    "_after_reset_synchronization": "hook Phase.EPISODE_START after EpisodeStart.FORWARD_KINEMATICS",
    "_evaluate_frame": "hook Phase.FRAME_END before HookRef(TASK_SLOT, FrameEnd.RESET_COMPLETED_ENVS)",
    "_step_managers": "hook Phase.FRAME_END after HookRef(TASK_SLOT, FrameEnd.RESET_COMPLETED_ENVS)",
}


# Base class for manager-based simulation tasks.
class BaseTask:
    p_gains: torch.Tensor
    d_gains: torch.Tensor
    action_scales: torch.Tensor
    all_envs_reset_together = False
    """``sim.all_envs_reset_together``, read when the managers are built."""

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        for name in sorted(_REMOVED_OVERRIDES.keys() & vars(cls).keys()):
            raise TypeError(
                f"{cls.__name__}.{name}: BaseTask does not call it; {_REMOVED_OVERRIDES[name]}. "
                f"This check is removed after {_REMOVED_OVERRIDES_CHECK_REMOVAL_DATE}."
            )

    def __init__(self, tyro_config: EnvConfig) -> None:
        self._closed = False
        try:
            self._initialize_base_task(tyro_config)
        except BaseException:
            hooks = getattr(self, "hooks", None)
            if hooks is not None:
                try:
                    hooks.emit(Phase.CLOSE)
                except Exception:
                    logger.exception("Task cleanup failed while preserving the task setup error")
            raise

    def run(self) -> None:
        """Run this task's outer execution loop."""
        raise NotImplementedError(f"{type(self).__name__} must implement run().")

    def close(self) -> None:
        """End open episodes, then emit ``CLOSE`` exactly once."""
        if self._closed:
            return
        self._closed = True

        primary_error: BaseException | None = None
        try:
            self._end_episodes(self._episode_open.nonzero(as_tuple=False).flatten())
        except BaseException as exc:
            primary_error = exc

        try:
            self.hooks.emit(Phase.CLOSE)
        except BaseException as exc:
            if primary_error is None:
                primary_error = exc
            else:
                logger.opt(exception=exc).error("Close hooks also failed")

        if primary_error is not None:
            raise primary_error

    def _initialize_base_task(self, tyro_config: EnvConfig) -> None:
        """Initialize the simulator and BaseTask-owned managers.

        Parameters
        ----------
        tyro_config: EnvConfig
            Environment configuration
        """
        self.config = tyro_config

        simulator_config = tyro_config.simulator
        terrain_config = tyro_config.terrain
        robot_config = tyro_config.robot
        training_config = tyro_config.training

        self.training_config = training_config
        self.robot_config = robot_config

        seed = get_process_seed(tyro_config)
        seeding(seed, torch_deterministic=training_config.torch_deterministic)

        # optimization flags for pytorch JIT
        torch._C._jit_set_profiling_mode(False)
        torch._C._jit_set_profiling_executor(False)

        # Compute experiment directory from logger config
        timestamp = get_timestamp()
        experiment_dir = get_experiment_dir(
            tyro_config.logger, tyro_config.training, timestamp, task_name=self._get_task_name()
        )

        SimulatorClass = get_class(simulator_config._target_)
        full_sim_config = FullSimConfig(
            simulator=simulator_config.config,
            robot=robot_config,
            scene=tyro_config.scene,
            sensors=tyro_config.sensors,
            training=training_config,
            logger=tyro_config.logger,
            experiment_dir=str(experiment_dir),
            joint_drive=native_joint_drive(tyro_config.action, robot_config),
        )

        self.num_envs = training_config.num_envs
        self.device = resolve_simulation_device(tyro_config, get_local_rank())
        self.robot_names = RobotNameResolver(robot_config, self.device)

        # Episodes each environment has started, incremented when one starts, before its randomization draws. With
        # dr_base_seed it keys every DR draw as f(seed, term, env, episode), so async per-env resets
        # reproduce. Set before any manager is constructed so setup-stage DR already sees them.
        self.dr_base_seed = _dr_base_seed(tyro_config)
        self.episode_count = torch.zeros(self.num_envs, dtype=torch.long, device="cpu")

        self.hooks = HookRegistry(base_rates=frame_base_rates(simulator_config.config.sim))
        self._register_early_steps()
        self.terrain_manager = TerrainManager(terrain_config, self, self.device)
        self.simulator: BaseSimulator = SimulatorClass(
            tyro_config=full_sim_config, terrain_manager=self.terrain_manager, device=self.device, hooks=self.hooks
        )

        self.headless = training_config.headless
        self.simulator.set_headless(self.headless)
        self.simulator.setup()
        self.sim_dt = self.simulator.sim_dt

        self.dt = simulator_config.config.sim.control_decimation_steps * self.sim_dt

        self.simulator.setup_terrain()
        # create envs, sim and viewer
        self._load_assets()

        self._create_envs()
        self.dof_pos_limits, self.dof_vel_limits, self.torque_limits = self.simulator.get_dof_limits_properties()
        self.simulator.prepare_sim()

        # if running with a viewer, set up keyboard shortcuts and camera
        self.viewer = None
        if not self.headless:
            self.simulator.setup_viewer()
            self.viewer = self.simulator.viewer

        # Plugins install once the simulator is ready and before anything reads its state, so a plugin
        # can choose where state is stored; mount poses are state a plugin may share.
        self.simulator.register_mount_poses()
        self._install_plugins()

        # Give every sensor a frame before the first reset, so a re-render has rows to update.
        self.simulator.render_sensors(num_renders=1)

        self._initialize_task_managers()

        self._episode_open = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        # reset_envs_idx's target states and buffers for the WRITE_STATE step, set only while it emits
        # EPISODE_START; an EPISODE_START emitted elsewhere writes the default state.
        self._reset_targets: tuple[dict[str, Any] | None, dict[str, Any] | None] = (None, None)
        self._init_buffers()

        # Prepare fields required by managers (BEFORE setup calls)
        # This scans decorator metadata and expands model fields for per-environment randomization
        self._prepare_manager_fields()

        # Call setup for managers that need it
        self._setup_task_managers()

        self._register_step_hooks()
        self._add_pacing_hooks()
        self.hooks.validate()

    def _register_early_steps(self) -> None:
        """Register the ``PRE_STEP`` and ``EPISODE_START`` steps before the simulator and plugins add their hooks.

        So actions are applied first in every substep, and an ``EPISODE_START`` hook that declares no order sees
        the reset state.
        """
        with self.hooks.installing(TASK_SLOT):
            self._add_steps({PreStep.APPLY_ACTIONS: lambda: self._apply_force_in_physics_step()}, PreStep)
            self._add_steps(self._episode_start_steps(), EpisodeStart)

    def _register_step_hooks(self) -> None:
        """Register the ``FRAME_END`` and ``EPISODE_END`` steps.

        Registered after the plugins are installed, so plugin hooks that declare no order run first.
        """
        with self.hooks.installing(TASK_SLOT):
            self._add_steps(self._frame_end_steps(), FrameEnd)
            self._add_steps(self._episode_end_steps(), EpisodeEnd)

    def _add_steps(self, steps: Mapping[_Key, Callable[..., None]], keys: type[_Key]) -> None:
        """Register ``steps`` on the phase of ``keys``, in its declaration order, each after the one before it."""
        add: Callable[..., HookHandle] = self.hooks.add
        previous: HookHandle | None = None
        for key, step in _in_run_order(steps, keys):
            previous = add(_STEP_PHASES[keys], step, name=_step_name(key), key=key, after=previous or ())

    def _frame_end_steps(self) -> dict[FrameEnd, Callable[[], None]]:
        """The task's ``FRAME_END`` steps by key; they run in ``FrameEnd`` order and look up their methods when run."""
        return {
            FrameEnd.EPISODE_LENGTH: lambda: self._count_frame(),
            FrameEnd.TERMINATION: lambda: self._check_termination(),
            FrameEnd.RESET_COMPLETED_ENVS: lambda: self._reset_completed_envs(self._get_reset_env_ids()),
            FrameEnd.RANDOMIZATION: lambda: self.randomization_manager.step(),
        }

    def _episode_end_steps(self) -> dict[EpisodeEnd, Callable[[torch.Tensor], None]]:
        """The task's ``EPISODE_END`` steps by key, run in ``EpisodeEnd`` order."""
        return {}

    def _episode_start_steps(self) -> dict[EpisodeStart, Callable[[torch.Tensor], None]]:
        """The task's ``EPISODE_START`` steps by key, run in ``EpisodeStart`` order."""
        return {
            EpisodeStart.WRITE_STATE: lambda env_ids: self._reset_envs_idx_impl(env_ids, *self._reset_targets),
            EpisodeStart.COUNT_EPISODE: lambda env_ids: self._count_episode(env_ids),
            EpisodeStart.RANDOMIZATION: lambda env_ids: self.randomization_manager.on_episode_start(env_ids),
            EpisodeStart.TERMINATION: lambda env_ids: self.termination_manager.on_episode_start(env_ids),
            EpisodeStart.FORWARD_KINEMATICS: lambda env_ids: self._refresh_envs_after_reset(env_ids),
            EpisodeStart.CONTACTS: lambda env_ids: self.simulator.sensor_manager.reset_contacts(env_ids),
            EpisodeStart.RERENDER_SENSORS: lambda env_ids: self.simulator.render_sensors(
                env_ids, self.simulator.simulator_config.sim.num_rerenders_on_reset
            ),
        }

    def _install_plugins(self) -> None:
        """Construct each configured plugin as ``cls(cfg, task)`` once the simulator is ready, before managers."""
        self.installed_plugins: dict[str, Any] = {}
        if TASK_SLOT in self.config.plugin:
            raise ValueError(f"Plugin slot {TASK_SLOT!r} is reserved for the task's own hooks; use another key.")
        for key, plugin_config in self.config.plugin.items():
            # Scoped so the plugin's published keys belong to its slot, for HookRef to resolve.
            with self.hooks.installing(key):
                self.installed_plugins[key] = plugin_config.get_cls()(plugin_config, self)
        if self.installed_plugins:
            logger.info(f"Installed plugins: {sorted(self.installed_plugins)}")

    def _add_pacing_hooks(self) -> None:
        """Draw the viewer every ``viewer_update_decimation`` and pace physics to ``time_scale``.

        Registered after every other hook, so pacing runs last in each substep.
        """
        if self.viewer is not None:
            self.hooks.add(Phase.POST_STEP, self.render, name="task.viewer", every=self.config.viewer_update_decimation)
        if self.config.time_scale > 0:
            rate_limiter = RateLimiter(self.config.time_scale / self.sim_dt)
            self.hooks.add(Phase.POST_STEP, rate_limiter.sleep, name="task.rate_limit")

    @property
    def dr_episode_count(self) -> torch.Tensor:
        """Deprecated alias of :attr:`episode_count`."""
        _warn_deprecated("dr_episode_count", "use episode_count")
        return self.episode_count

    def _init_buffers(self) -> None:
        self.episode_length_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.reset_buf = torch.ones(self.num_envs, device=self.device, dtype=torch.long)
        self.episode_end_reason_masks: dict[str, torch.Tensor] = {}
        """Each reason's subset of the envs whose episode ended this frame (``reset_buf``)."""
        self._requested_episode_ends = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self._requested_reasons: dict[str, torch.Tensor] = {}
        self._requested_terminations = torch.zeros_like(self._requested_episode_ends)
        self._terminated_buf = torch.zeros_like(self._requested_episode_ends)
        self._held_terminations = torch.zeros_like(self._requested_episode_ends)
        self._episode_end_requested = False
        self._held_reasons: dict[str, torch.Tensor] = {}

        default_joint_angles = self.robot_config.default_dof_positions()
        self.default_dof_pos_base = torch.tensor(
            [[float(default_joint_angles[name]) for name in self.dof_names]], dtype=torch.float, device=self.device
        )
        self.default_dof_pos = self.default_dof_pos_base.repeat(self.num_envs, 1)

    def reset_all(self) -> Any:
        """Deprecated: reset every environment with :meth:`reset_envs_idx`."""
        _warn_deprecated("reset_all", "call reset_envs_idx(), then compute_reset_observations() on a PolicyTask")
        self.reset_envs_idx()

    def request_episode_end(self, env_ids: torch.Tensor | None = None, *, reasons: Iterable[str] = ()) -> None:
        """End the selected episodes at this frame's reset boundary.

        Termination terms and plugins share this request. ``env_ids`` is a ``[num_envs]`` bool mask, env ids, or
        None for every env. Reasons label the ended episodes in :attr:`episode_end_reason_masks`; they don't change
        whether an episode ends, and consumers decide what each one means.
        """
        if env_ids is None:
            mask = torch.ones_like(self._requested_episode_ends)
        elif env_ids.dtype == torch.bool:
            mask = env_ids.to(self.device)
        else:
            mask = torch.zeros_like(self._requested_episode_ends)
            mask[self._ensure_long_tensor(env_ids)] = True
        reasons = tuple(reasons)
        self._requested_episode_ends |= mask
        if TIMEOUT_REASON not in reasons:
            self._requested_terminations |= mask
        for reason in reasons:
            if reason not in self._requested_reasons:
                self._requested_reasons[reason] = torch.zeros_like(mask)
            self._requested_reasons[reason] |= mask
        self._episode_end_requested = True

    def episode_end_mask_for(self, reason: str) -> torch.Tensor:
        """Return the envs whose episode ended this frame with ``reason``."""
        mask = self.episode_end_reason_masks.get(reason)
        return torch.zeros_like(self._requested_episode_ends) if mask is None else mask.clone()

    @property
    def time_out_buf(self) -> torch.Tensor:
        """Envs whose episode ended this frame with the ``TIMEOUT_REASON`` reason."""
        return self.episode_end_mask_for(TIMEOUT_REASON)

    def _consume_episode_end_requests(self) -> None:
        """Add this frame's requests to ``reset_buf`` and publish their reason and termination masks."""
        self.reset_buf |= self._requested_episode_ends.to(dtype=self.reset_buf.dtype)
        self.episode_end_reason_masks = self._requested_reasons
        terminations = self._requested_terminations
        if self.all_envs_reset_together:
            self._held_terminations |= terminations & self._episode_open
            terminations = self._held_terminations
            # Only open episodes can end; held envs keep reporting done, with their ending reasons, until reset.
            self.reset_buf[~self._episode_open] = 1
            for reason, mask in self._requested_reasons.items():
                held = self._held_reasons.setdefault(reason, torch.zeros_like(mask))
                held |= mask & self._episode_open
            self.episode_end_reason_masks = {reason: mask.clone() for reason, mask in self._held_reasons.items()}
        self._terminated_buf = terminations.clone()
        self._requested_episode_ends.zero_()
        self._requested_terminations.zero_()
        self._requested_reasons = {}
        self._episode_end_requested = False

    def _end_episodes(self, env_ids: torch.Tensor) -> None:
        self._episode_open[env_ids] = False
        if env_ids.numel():
            self.hooks.emit(Phase.EPISODE_END, env_ids)

    def _start_episodes(self, env_ids: torch.Tensor) -> None:
        self._episode_open[env_ids] = True
        if env_ids.numel():
            self.hooks.emit(Phase.EPISODE_START, env_ids)

    def reset_envs_idx(
        self,
        env_ids: torch.Tensor | None = None,
        target_states: dict[str, Any] | None = None,
        target_buf: dict[str, Any] | None = None,
    ) -> None:
        """Reset selected environments, or all of them when ``env_ids`` is None, without advancing physics."""
        if env_ids is None:
            # Back-compat with reset_all(): in-progress episodes are recorded as zero-length, which
            # restarts episode-length statistics. Not recording them as finished would be more correct.
            self.episode_length_buf.zero_()
            env_ids = torch.arange(self.num_envs, device=self.device)
        else:
            env_ids = self._ensure_long_tensor(env_ids)
        if env_ids.numel() == 0:
            return

        # A request made before this reset belongs to the episode it ends.
        self._requested_episode_ends[env_ids] = False
        self._requested_terminations[env_ids] = False
        self._held_terminations[env_ids] = False
        for mask in self._requested_reasons.values():
            mask[env_ids] = False
        for mask in self._held_reasons.values():
            mask[env_ids] = False

        # Initial reset starts an episode without inventing a preceding episode end.
        self._end_episodes(env_ids[self._episode_open[env_ids]])
        self._reset_targets = (target_states, target_buf)
        try:
            self._start_episodes(env_ids)
        finally:
            self._reset_targets = (None, None)

    @property
    def has_explicit_robot_reset_state(self) -> bool:
        """Whether the current episode start has a caller-supplied robot state."""
        return self._reset_targets[0] is not None

    def _count_episode(self, env_ids: torch.Tensor) -> None:
        # Before the reset randomization draws, so each env's k-th reset is keyed by episode == k
        # (independent of when, or alongside whom, it reset).
        self.episode_count[env_ids.to("cpu")] += 1

    def _reset_envs_idx_impl(
        self,
        env_ids: torch.Tensor,
        target_states: dict[str, Any] | None = None,
        target_buf: dict[str, Any] | None = None,
    ) -> None:
        """Write the reset state of ``env_ids``: buffers, robot and objects.

        Args
        ----
        env_ids:
            Environments to reset.
        target_states:
            Optional dictionary containing desired DOF/root states.
        target_buf:
            Optional dictionary of buffered tensors to restore (e.g., for replay).
        """
        self._reset_buffers_callback(env_ids, target_buf)
        self._reset_robot_states_callback(env_ids, target_states)
        self._reset_objects_callback(env_ids)

    def render(self, sync_frame_time: bool = True) -> None:
        if self.viewer:
            self.simulator.render(sync_frame_time)

    ###########################################################################
    #### Helper functions

    ###########################################################################
    def _load_assets(self) -> None:
        self.simulator.load_assets()
        self.num_dof, self.num_bodies, self.dof_names, self.body_names = (
            self.simulator.num_dof,
            self.simulator.num_bodies,
            self.simulator.dof_names,
            self.simulator.body_names,
        )

        assert self.num_dof == len(self.robot_config.dof_names), (
            f"Simulator reports {self.num_dof} DOFs but robot_config.dof_names has {len(self.robot_config.dof_names)}"
        )
        self.dim_actions = self.num_dof
        # other properties
        self.num_bodies = len(self.body_names)
        self.num_dofs = len(self.dof_names)
        self.base_init_state = to_torch(
            self.robot_config.init_state.root_state_list(), device=self.device, requires_grad=False
        )

    def _create_envs(self) -> None:
        """Create the environments at their origins with the robot's base initial state."""
        self.simulator.create_envs(self.num_envs, self._get_env_origins(), self.base_init_state)  # type: ignore[call-arg]

    # ------------------------------------------------------------------
    # Hooks for subclasses

    def _initialize_task_managers(self) -> None:
        """Build the task's managers; specializations extend it to build their own."""
        self.max_episode_length_s = self.config.simulator.config.sim.max_episode_length_s
        self.all_envs_reset_together = self.config.simulator.config.sim.all_envs_reset_together
        self.max_episode_length = np.ceil(self.max_episode_length_s / self.dt)
        randomization_config = self.config.randomization or RandomizationManagerCfg()
        self.randomization_manager = RandomizationManager(randomization_config, self, self.device)
        termination_config = self.config.termination or TerminationManagerCfg()
        self.termination_manager = TerminationManager(termination_config, self, self.device)

    def _prepare_manager_fields(self) -> None:
        """Prepare simulator fields required by BaseTask-owned managers."""
        self.simulator.prepare_manager_fields(randomization_manager=self.randomization_manager)

    def _setup_task_managers(self) -> None:
        """Set up the task's managers; specializations extend it to set up their own."""
        self.randomization_manager.setup()
        self.terrain_manager.setup()

    def _get_task_name(self) -> str:
        """Return a task identifier for logging/experiment directory naming."""
        return self.__class__.__name__.lower()

    def _get_env_origins(self) -> torch.Tensor:
        """Return environment origins used when creating simulator environments."""
        terrain_state = self.terrain_manager.get_term("locomotion_terrain")
        if terrain_state is None and not self.terrain_manager.cfg.enabled:
            return self.simulator.default_env_origins()
        if terrain_state is None or not hasattr(terrain_state, "env_origins"):
            raise RuntimeError("Terrain manager state 'locomotion_terrain' must provide env_origins.")
        return terrain_state.env_origins

    # ------------------------------------------------------------------
    # Reset hooks

    def _reset_buffers_callback(self, env_ids: torch.Tensor, target_buf: dict[str, Any] | None = None) -> None:
        """Reset environment-specific buffers prior to manager resets.

        The default clears BaseTask-owned episode state. Subclasses may extend this to
        zero custom tensors or restore from a buffered state.
        """
        self.episode_length_buf[env_ids] = 0

    def _reset_robot_states_callback(self, env_ids: torch.Tensor, target_states: dict[str, Any] | None = None) -> None:
        """Reset simulator DOF/root states for the specified environments.

        The default places the robot at its configured pose (``robot.init_state``) on each
        environment's origin, with zero joint velocities, or writes the ``root_states``/
        ``dof_states`` in ``target_states`` when given, one row per entry of ``env_ids``.
        """
        if target_states is not None:
            self.simulator.robot_root_states[env_ids] = target_states["root_states"]
            self.simulator.dof_pos[env_ids] = target_states["dof_states"][..., 0]
            self.simulator.dof_vel[env_ids] = target_states["dof_states"][..., 1]
            return
        self.simulator.robot_root_states[env_ids] = self.base_init_state
        self.simulator.robot_root_states[env_ids, :3] += self._get_env_origins()[env_ids]
        self.simulator.dof_pos[env_ids] = self.default_dof_pos[env_ids]
        self.simulator.dof_vel[env_ids] = 0.0

    def _reset_objects_callback(self, env_ids: torch.Tensor) -> None:
        """Reset registered objects to their initial pose and velocity, and articulated objects' joints to defaults.

        Default implementation iterates the simulator's registered free objects and
        writes each back to its configured initial pose (env_origins already applied) and
        initial velocity, via the unified actor API, so objects do not accumulate drift
        across episodes. Each articulated object's joints go back to
        ``object_default_dof_pos`` with zero velocity.

        A subclass that manages objects itself (e.g. an object-tracking task that resets
        objects from motion data) may override this. No-op for robot-only scenes.
        """
        object_names = self.simulator.object_registry.get_names_by_type(ObjectType.INDIVIDUAL)
        if object_names:
            init_poses = self.simulator.get_actor_initial_poses(object_names, env_ids)  # [n*len(env_ids), 7]
            init_vels = self.simulator.get_actor_initial_velocities(object_names, env_ids)  # type: ignore[attr-defined]  # [n*len(env_ids), 6]
            states = torch.zeros(init_poses.shape[0], 13, device=self.device)
            states[:, :7] = init_poses  # pose
            states[:, 7:] = init_vels  # configured initial velocity
            self.simulator.set_actor_states(object_names, env_ids, states)

        for name in self.simulator.scene_config.articulated_objects:
            self.simulator.object_dof_pos(name)[env_ids] = self.simulator.object_default_dof_pos(name)
            self.simulator.object_dof_vel(name)[env_ids] = 0.0

    ###########################################################################
    # Simulation loop helpers

    def step(self) -> Any:
        """Advance one control frame."""
        self._physics_step()
        return self._post_physics_step()

    def _physics_step(self) -> None:
        decimation = self.config.simulator.config.sim.control_decimation_steps
        self.hooks.emit(Phase.FRAME_BEGIN)
        for _ in range(decimation):
            self.simulator.simulate_at_each_physics_step()

    def _apply_force_in_physics_step(self) -> None:
        """Apply task-specific controls during each physics substep, as the first ``PRE_STEP`` hook."""

    def _post_physics_step(self) -> Any:
        # Cameras render and egress consumers publish on FRAME_END (consumers declare `after` the
        # sensor render hook), before the task's own steps there.
        self.hooks.emit(Phase.FRAME_END)

    def _count_frame(self) -> None:
        self.episode_length_buf += 1

    def _get_reset_env_ids(self) -> torch.Tensor:
        """Return ids of environments whose episodes ended this frame."""
        return self.reset_buf.nonzero(as_tuple=False).flatten()

    def _reset_completed_envs(self, env_ids: torch.Tensor) -> None:
        """Reset completed rows after evaluation.

        Tasks with externally controlled episodes can override this operation to end
        episodes without changing their native state. Explicit resets still use
        reset_envs_idx(). With ``sim.all_envs_reset_together``, an episode ends, emitting
        ``EPISODE_END``, on the frame it completes, and its env is held, still reporting done, until
        none is open; then every env resets together.
        """
        if not self.all_envs_reset_together:
            self.reset_envs_idx(env_ids)
            return
        self._end_episodes(env_ids[self._episode_open[env_ids]])
        if self._all_episodes_ended():
            self.reset_envs_idx(torch.arange(self.num_envs, device=self.device))

    def _all_episodes_ended(self) -> bool:
        """Whether no episode stays open past this frame's reset boundary."""
        return not bool((self._episode_open & ~self.reset_buf.bool()).any())

    def _check_termination(self) -> None:
        self.reset_buf[:] = 0
        self.termination_manager.check()
        self._consume_episode_end_requests()

    def _ensure_long_tensor(self, tensor_like: Any) -> torch.Tensor:
        if isinstance(tensor_like, torch.Tensor):
            return tensor_like.to(device=self.device, dtype=torch.long)
        return torch.as_tensor(tensor_like, device=self.device, dtype=torch.long)

    def _refresh_envs_after_reset(self, env_ids: torch.Tensor) -> None:
        """Apply reset and randomization state writes before observations read them."""
        self.simulator.forward_kinematics()

    def _refresh_sim_tensors(self) -> None:
        """Deprecated no-op: simulator state tensors are current at every read."""
        _warn_deprecated("_refresh_sim_tensors", "drop the call; state is current at every read")


def _in_run_order(steps: Mapping[_Key, _Step], keys: type[_Key]) -> list[tuple[_Key, _Step]]:
    """``steps`` in the declaration order of ``keys``, their phase's enum."""
    return [(key, steps[key]) for key in keys if key in steps]


def _step_name(key: PreStep | FrameEnd | EpisodeEnd | EpisodeStart) -> str:
    return f"task.{_STEP_PHASES[type(key)].value}.{key.name.lower()}"
