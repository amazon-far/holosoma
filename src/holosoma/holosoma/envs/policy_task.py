"""Task specialization that owns the policy managers and rollout buffers."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

from loguru import logger

from holosoma.config_types.env import EnvConfig
from holosoma.envs.base_task.base_task import BaseTask
from holosoma.envs.base_task.task_hooks import EpisodeEnd, EpisodeStart, FrameEnd
from holosoma.managers.action import ActionManager
from holosoma.managers.command import CommandManager
from holosoma.managers.curriculum import CurriculumManager
from holosoma.managers.observation import ObservationManager
from holosoma.managers.reward import RewardManager
from holosoma.utils.safe_torch_import import torch
from holosoma.utils.sim_utils import setup_keyboard_listener


def _rows(obs: dict[str, Any], env_ids: torch.Tensor) -> dict[str, Any]:
    """The ``env_ids`` rows of an observation dict, recursing into per-term groups."""
    return {key: _rows(value, env_ids) if isinstance(value, dict) else value[env_ids] for key, value in obs.items()}


class PolicyTask(BaseTask):
    """BaseTask specialization for policy training and evaluation."""

    def __init__(self, tyro_config: EnvConfig) -> None:
        for name in ("observation", "action", "reward", "termination", "command"):
            if getattr(tyro_config, name) is None:
                raise ValueError(f"{name}_config must be provided for manager-based environments.")
        self.is_evaluating = False
        super().__init__(tyro_config)
        if not self.headless:
            setup_keyboard_listener(self)

    def _initialize_task_managers(self) -> None:
        super()._initialize_task_managers()
        config = self.config
        assert config.observation is not None
        assert config.action is not None
        assert config.reward is not None
        assert config.command is not None

        self.observation_manager = ObservationManager(config.observation, self, self.device)
        self.action_manager = ActionManager(config.action, self, self.device)
        self.dim_actions = self.action_manager.total_action_dim
        self.reward_manager = RewardManager(config.reward, self, self.device)
        self.command_manager = CommandManager(config.command, self, self.device)

    def _prepare_manager_fields(self) -> None:
        self.simulator.prepare_manager_fields(
            randomization_manager=self.randomization_manager,
            observation_manager=self.observation_manager,
            reward_manager=self.reward_manager,
        )

    def _setup_task_managers(self) -> None:
        super()._setup_task_managers()
        self.action_manager.setup()
        self.command_manager.setup()

    def _init_buffers(self) -> None:
        super()._init_buffers()

        # Record history length from observation manager config
        self.history_length: dict[str, int] = {}
        for group_name, group_cfg in self.observation_manager.cfg.groups.items():
            self.history_length[group_name] = group_cfg.history_length

        self.obs_buf_dict: dict[str, Any] = {}
        self._timeouts_to_observe = torch.empty(0, dtype=torch.long, device=self.device)
        self.rew_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.float)
        self.extras: dict[str, Any] = {}
        self.log_dict: dict[str, Any] = {}
        self._episode_extras_written = False
        self._pending_torque_rfi: tuple[bool, float] = (False, 0.0)
        self._metric_sources: list[Any] = []
        self._curriculum_checked = False

    def get_checkpoint_state(self) -> dict[str, Any]:
        """Return task state to persist in checkpoints; the base policy task has none."""
        return {}

    def load_checkpoint_state(self, state: dict[str, Any] | None) -> None:
        """Restore task state returned by :meth:`get_checkpoint_state`."""

    def set_is_evaluating(self) -> None:
        """
        Called by agent during pre_evaluate_policy
        """
        self.is_evaluating = True

    # ------------------------------------------------------------------
    # Task steps

    def _frame_end_steps(self) -> dict[FrameEnd, Callable[[], None]]:
        steps = super()._frame_end_steps()
        reset_completed_envs = steps[FrameEnd.RESET_COMPLETED_ENVS]

        def reset() -> None:
            self._episode_extras_written = False
            reset_completed_envs()

        return {
            **steps,
            FrameEnd.OBSERVATION_NEW_FRAME: lambda: self.observation_manager.new_frame(),
            FrameEnd.PRE_COMPUTE_OBSERVATIONS: lambda: self._pre_compute_observations_callback(),
            FrameEnd.REWARDS: lambda: self._compute_reward(),
            FrameEnd.UPDATE_LOG_DICT: lambda: self._update_log_dict(),
            FrameEnd.TIMEOUT_OBSERVATIONS: lambda: self._capture_timeout_observations(),
            FrameEnd.RESET_COMPLETED_ENVS: reset,
            FrameEnd.CLEAR_EPISODE_EXTRAS: lambda: self._publish_episode_extras(),
            FrameEnd.COMMANDS: lambda: self.command_manager.step(),
            FrameEnd.METRICS: lambda: self._collect_metrics(),
            FrameEnd.OBSERVATIONS: lambda: self._compute_observations(),
        }

    def _episode_end_steps(self) -> dict[EpisodeEnd, Callable[[torch.Tensor], None]]:
        return {
            **super()._episode_end_steps(),
            EpisodeEnd.REWARDS: lambda env_ids: self._set_episode_extras(self.reward_manager.episode_extras(env_ids)),
            EpisodeEnd.COMMANDS: lambda env_ids: self.command_manager.on_episode_end(env_ids),
        }

    def _episode_start_steps(self) -> dict[EpisodeStart, Callable[[torch.Tensor], None]]:
        def reset_rewards(env_ids: torch.Tensor) -> None:
            self.reward_manager.on_episode_start(env_ids)

        return {
            **super()._episode_start_steps(),
            EpisodeStart.REWARDS: reset_rewards,
            EpisodeStart.ACTIONS: lambda env_ids: self.action_manager.on_episode_start(env_ids),
            EpisodeStart.COMMANDS: lambda env_ids: self.command_manager.on_episode_start(env_ids),
            EpisodeStart.PRE_COMPUTE_OBSERVATIONS: lambda _env_ids: self._pre_compute_observations_callback(),
            EpisodeStart.OBSERVATIONS: lambda env_ids: self.observation_manager.on_episode_start(env_ids),
        }

    def _publish_episode_extras(self) -> None:
        # The logger reads extras every frame; a frame without resets reports no finished episodes.
        if not self._episode_extras_written:
            no_envs = torch.zeros(0, device=self.device, dtype=torch.long)
            self._set_episode_extras(self.reward_manager.episode_extras(no_envs))

    def _set_episode_extras(self, reward_extras: dict[str, dict[str, torch.Tensor]]) -> None:
        self._episode_extras_written = True
        # Normalise extras dictionary to contain (possibly empty) sub-sections.
        self.extras["episode"] = reward_extras.get("episode", {})
        self.extras["episode_all"] = reward_extras.get("episode_all", {})
        self.extras["raw_episode"] = reward_extras.get("raw_episode", {})
        self.extras["raw_episode_all"] = reward_extras.get("raw_episode_all", {})

        self.extras["time_outs"] = self.time_out_buf

    def reset_all(self) -> dict[str, Any]:
        super().reset_all()
        return self.compute_reset_observations()

    def compute_reset_observations(self, env_ids: torch.Tensor | None = None) -> dict[str, Any]:
        """Observe reset state without physics; selected rows preserve other rows' observation state.

        Returns a new dict, so observations returned by an earlier ``step()`` are not modified.
        Rows that have not been observed yet are zero.
        """
        if env_ids is not None:
            env_ids = self._ensure_long_tensor(env_ids)

            def _with_rows(previous: torch.Tensor | None, rows: torch.Tensor) -> torch.Tensor:
                if previous is None:
                    merged = rows.new_zeros((self.num_envs, *rows.shape[1:]))
                else:
                    merged = previous.clone()
                merged[env_ids] = rows
                return merged

            obs: dict[str, Any] = {}
            for group, values in self.observation_manager.step_reset(env_ids).items():
                previous = self.obs_buf_dict.get(group)
                if isinstance(values, dict):
                    previous = previous or {}
                    obs[group] = {term: _with_rows(previous.get(term), value) for term, value in values.items()}
                else:
                    obs[group] = _with_rows(previous, values)
            self.obs_buf_dict = obs
            return self.obs_buf_dict
        self.observation_manager.new_frame()
        self.obs_buf_dict = self.observation_manager.step()
        return self.obs_buf_dict

    # ------------------------------------------------------------------
    # Control frame

    def step(self, actor_state: dict[str, Any] | None = None) -> Any:
        """Apply ``actor_state["actions"]`` and advance one control frame."""
        if actor_state is None:
            raise TypeError("PolicyTask.step() requires an actor_state with 'actions'.")
        if not self._curriculum_checked:
            self._curriculum_checked = True
            if self.config.curriculum is not None and self._installed_curriculum() is None:
                logger.warning(
                    "The config sets a curriculum, but none is installed, so it will not run. The training algorithm "
                    "installs it; a driver that steps the task itself calls "
                    "CurriculumManager(task.config.curriculum, task).install()."
                )
        self._pre_physics_step(actor_state)
        return super().step()

    def _pre_physics_step(self, actor_state: dict[str, Any]) -> None:
        self.action_manager.process_actions(actor_state["actions"])

    def _apply_force_in_physics_step(self) -> None:
        self.action_manager.apply_actions()

    def _capture_timeout_observations(self) -> None:
        """Capture observations for bootstrapping before the ordinary immediate reset.

        Tasks that keep terminal state until an explicit reset override this operation.
        Their ordinary observation_manager.step() returns the terminal frame and
        advances history once, without the reset-dependent step_terminal() path.
        """
        # Time-outs are a subset of resets; only they are bootstrapped from a terminal observation.
        timed_out = self.time_out_buf
        if self.all_envs_reset_together:
            # Envs held since an earlier frame keep the terminal observation stored when their episode ended.
            timed_out &= self._episode_open
            if not self._all_episodes_ended():
                # These rows aren't reset, so this frame's ordinary observation step observes their terminal frame.
                self._timeouts_to_observe = timed_out.nonzero(as_tuple=False).flatten()
                return
        timeout_ids = timed_out.nonzero(as_tuple=False).flatten()
        if timeout_ids.numel() > 0:
            self._store_final_observations(timeout_ids, self.observation_manager.step_terminal(timeout_ids))

    def _post_physics_step(self) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor, dict[str, Any]]:
        super()._post_physics_step()
        self.extras["to_log"] = self.log_dict
        return self.obs_buf_dict, self.rew_buf, self.reset_buf, self.extras

    def _compute_observations(self) -> None:
        self.obs_buf_dict = self.observation_manager.step()
        if self._timeouts_to_observe.numel():
            self._store_final_observations(
                self._timeouts_to_observe, _rows(self.obs_buf_dict, self._timeouts_to_observe)
            )
            self._timeouts_to_observe = self._timeouts_to_observe[:0]

    def _store_final_observations(self, env_ids: torch.Tensor, final_obs_dict: dict[str, Any]) -> None:
        if not final_obs_dict:
            return
        final_store = self.extras.setdefault("final_observations", {})

        def _store_value(store_parent: dict[str, Any], key: str, value: Any, template: Any) -> None:
            # A concatenate=False group is a dict of per-term tensors; recurse one level so the
            # per-env final-obs copy works for image groups too (env-axis is dim 0 either way).
            if isinstance(value, dict):
                sub = store_parent.setdefault(key, {})
                for sub_key, sub_val in value.items():
                    _store_value(sub, sub_key, sub_val, template[sub_key])
                return
            if key not in store_parent:
                store_parent[key] = torch.zeros_like(template)
            store_parent[key][env_ids] = value

        for obs_key, values in final_obs_dict.items():
            _store_value(final_store, obs_key, values, self.obs_buf_dict[obs_key])

    def _compute_reward(self) -> None:
        self.rew_buf[:] = self.reward_manager.compute(self.dt)
        if self.all_envs_reset_together:
            self.rew_buf[~self._episode_open] = 0.0

    def _collect_metrics(self) -> None:
        """Copy the metrics every manager's class terms publish into ``log_dict``.

        A term publishes by keeping a ``metrics`` mapping of tensors, refreshed wherever it computes them;
        it is read once per frame, by the ``METRICS`` step after the managers step and before
        observations. Keys are logged as ``Env/<key>``, averaged over the logging window.

        Raises
        ------
        ValueError
            If two terms publish the same key.
        """
        publishers: dict[str, str] = {}
        for manager in self._metric_managers():
            for name, term in manager.iter_terms():
                for key, value in getattr(term, "metrics", {}).items():
                    if key in publishers:
                        raise ValueError(f"Metric '{key}' is published by both '{publishers[key]}' and '{name}'.")
                    publishers[key] = name
                    self.log_dict[key] = value

    def _metric_managers(self) -> list[Any]:
        """Managers whose class terms may publish metrics."""
        return [
            self.action_manager,
            self.command_manager,
            self.reward_manager,
            self.termination_manager,
            self.randomization_manager,
            self.terrain_manager,
            *self._metric_sources,
        ]

    def add_metric_source(self, source: Any) -> None:
        """Also collect the metrics of ``source``'s terms, which it yields from ``iter_terms()``."""
        self._metric_sources.append(source)

    def _installed_curriculum(self) -> CurriculumManager | None:
        """The curriculum installed on this task, if any."""
        sources = getattr(self, "_metric_sources", [])
        return next((source for source in sources if isinstance(source, CurriculumManager)), None)

    @property
    def curriculum_manager(self) -> CurriculumManager | None:
        """Deprecated, removed after 2027-03-01: use the training algorithm's ``curriculum``."""
        warnings.warn(
            "PolicyTask.curriculum_manager is deprecated; use the training algorithm's curriculum. "
            "It will be removed after 2027-03-01.",
            FutureWarning,
            stacklevel=2,
        )
        return self._installed_curriculum()

    def synchronize_curriculum_state(self, *, device: str, world_size: int) -> None:
        """Deprecated, removed after 2027-03-01: call ``synchronize`` on the training algorithm's ``curriculum``."""
        warnings.warn(
            "PolicyTask.synchronize_curriculum_state is deprecated; call the training algorithm's "
            "curriculum.synchronize. It will be removed after 2027-03-01.",
            FutureWarning,
            stacklevel=2,
        )
        curriculum = self._installed_curriculum()
        if curriculum is not None:
            curriculum.synchronize(device=device, world_size=world_size)

    # ------------------------------------------------------------------
    # Hooks for subclasses

    def _pre_compute_observations_callback(self) -> None:
        """Hook invoked after physics but before observation terms compute (no-op by default)."""
        return

    def _update_log_dict(self) -> None:
        """Hook invoked after rewards to append per-frame metrics to ``log_dict`` (no-op by default)."""
