from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from holosoma.config_types.algo import AlgoInitConfig
from holosoma.envs.policy_task import PolicyTask
from holosoma.managers.curriculum import CurriculumManager
from holosoma.utils.helpers import instantiate
from holosoma.utils.safe_torch_import import torch

if TYPE_CHECKING:
    from holosoma.agents.callbacks.base_callback import RLEvalCallback
    from holosoma.config_types.experiment import ExperimentConfig


def require_joint_aligned_actions(env: Any, algo_name: str) -> None:
    """Raise if ``env``'s actions are not one value per DOF; the algorithms train and export per-DOF actions."""
    action_manager = getattr(env, "action_manager", None)
    if action_manager is not None and not action_manager.joint_aligned:
        raise ValueError(
            f"{algo_name} trains and exports one action per DOF, but this task's action terms are command terms."
        )


class BaseAlgo:
    def __init__(
        self,
        env: PolicyTask,
        config: AlgoInitConfig,
        device: str,
        multi_gpu_cfg: dict[str, int] | None = None,
    ) -> None:
        require_joint_aligned_actions(env, type(self).__name__)
        self.env = env
        self.config = config
        self.device = device

        self.is_multi_gpu = multi_gpu_cfg is not None
        if multi_gpu_cfg is not None:
            self.gpu_global_rank = multi_gpu_cfg["global_rank"]
            self.gpu_local_rank = multi_gpu_cfg["local_rank"]
            self.gpu_world_size = multi_gpu_cfg["world_size"]
        else:
            self.gpu_global_rank = 0
            self.gpu_local_rank = 0
            self.gpu_world_size = 1
        self.is_main_process = self.gpu_global_rank == 0
        self._experiment_config: ExperimentConfig | None = None
        self._wandb_run_path: str | None = None
        self.eval_callbacks: list[RLEvalCallback] = []

        task = self._unwrap_env()
        self.curriculum: CurriculumManager | None = None
        if task.config.curriculum is not None:
            self.curriculum = CurriculumManager(task.config.curriculum, task)
            self.curriculum.install()

    def setup(self) -> type[NotImplementedError]:
        return NotImplementedError

    def learn(self) -> type[NotImplementedError]:
        return NotImplementedError

    def _require_independent_resets(self) -> None:
        """Raise if the task holds ended episodes, whose held frames training would learn from."""
        if self.env.all_envs_reset_together:
            raise ValueError(f"{type(self).__name__} cannot train with simulator.config.sim.all_envs_reset_together")

    def load(self, path: str) -> type[NotImplementedError]:
        return NotImplementedError

    @property
    def inference_model(self) -> type[NotImplementedError]:
        return NotImplementedError

    @property
    def actor_onnx_wrapper(self) -> type[NotImplementedError]:
        return NotImplementedError

    def env_step(self, actor_state: dict[str, Any]) -> dict[str, Any]:
        obs_dict, rewards, dones, extras = self.env.step(actor_state)
        actor_state.update({"obs": obs_dict, "rewards": rewards, "dones": dones, "extras": extras})
        return actor_state

    def attach_checkpoint_metadata(
        self,
        experiment_config: ExperimentConfig,
        wandb_run_path: str | None = None,
    ) -> None:
        """Attach metadata that should be saved with checkpoints."""

        self._experiment_config = experiment_config
        self._wandb_run_path = wandb_run_path

    def _checkpoint_metadata(self, iteration: int | None = None) -> dict[str, Any]:
        if self._experiment_config is None:
            raise RuntimeError("Experiment config metadata missing. Call attach_checkpoint_metadata() before saving.")

        metadata: dict[str, Any] = {"experiment_config": self._experiment_config.to_serializable_dict()}
        if self._wandb_run_path:
            metadata["wandb_run_path"] = self._wandb_run_path
        if iteration is not None:
            metadata["iteration"] = int(iteration)
        return metadata

    def _synchronize_curriculum_metrics(self) -> None:
        """Broadcast rank 0's curriculum state to every rank."""
        if self.curriculum is not None:
            self.curriculum.synchronize(device=self.device, world_size=self.gpu_world_size)

    def get_inference_policy(self, device: str | None = None) -> Callable[[dict[str, torch.Tensor]], torch.Tensor]:
        """Get a callable policy function for inference.

        This method returns a function that takes observations as input and returns
        actions. The policy function is configured to run on the specified device.

        Parameters
        ----------
        device : str | None, optional
            The device to run the policy on (e.g., 'cuda', 'cpu').
            If None, uses the default device.

        Returns
        -------
        Callable[[torch.Tensor], torch.Tensor]
            A function that takes observations as input and returns actions.
            The function expects input observations as a torch.Tensor and
            returns actions as a torch.Tensor. Both input and output tensors
            should be on the specified device.

        Notes
        -----
        This is an abstract method that should be implemented by subclasses.
        The returned policy function should:
        - Run the policy network on the specified device
        - Return actions in the expected format
        """
        raise NotImplementedError

    @torch.no_grad()
    def evaluate_policy(self, max_eval_steps: int | None = None) -> Any:
        raise NotImplementedError

    def _create_eval_callbacks(self) -> None:
        """Instantiate the configured evaluation callbacks, replacing any existing ones.

        Appends in configuration order, one at a time, because a callback may scan
        ``self.eval_callbacks`` during its own construction to share state with an
        earlier one.
        """
        self.eval_callbacks.clear()
        if self.config.eval_callbacks is None:
            return
        for name in self.config.eval_callbacks:
            self.eval_callbacks.append(instantiate(self.config.eval_callbacks[name], training_loop=self))

    def _pre_evaluate_policy(self) -> None:
        self._eval_mode()
        self.env.set_is_evaluating()
        for c in self.eval_callbacks:
            c.on_pre_evaluate_policy()

    def _post_evaluate_policy(self) -> None:
        for c in self.eval_callbacks:
            c.on_post_evaluate_policy()

    def _pre_eval_env_step(self, actor_state: dict[str, Any]) -> dict[str, Any]:
        actor_state = self._compute_eval_actions(actor_state)
        for c in self.eval_callbacks:
            actor_state = c.on_pre_eval_env_step(actor_state)
        return actor_state

    def _post_eval_env_step(self, actor_state: dict[str, Any]) -> dict[str, Any]:
        for c in self.eval_callbacks:
            actor_state = c.on_post_eval_env_step(actor_state)
        return actor_state

    def _compute_eval_actions(self, actor_state: dict[str, Any]) -> dict[str, Any]:
        """Set ``actor_state["actions"]`` from the observations it already carries.

        Implementations read ``self.eval_policy``, so callers driving these hooks
        directly must set it before the first step.
        """
        raise NotImplementedError

    def _eval_mode(self) -> None:
        raise NotImplementedError

    def save(self, path: str | None = None, name: str = "last.ckpt") -> Any:
        raise NotImplementedError

    def _unwrap_env(self) -> PolicyTask | Any:
        """Return the underlying environment.

        Algorithms that wrap the task (e.g. ``FastSACEnv``) keep a reference to the
        original environment as ``unwrapped_env`` during construction, so we simply
        return that when it is present.
        """
        return getattr(self, "unwrapped_env", self.env)

    def _collect_env_state(self) -> dict[str, Any]:
        """Collect the task's checkpoint state, with the curriculum's under ``"curriculum"``."""
        state = dict(self._unwrap_env().get_checkpoint_state() or {})
        if self.curriculum is not None and (curriculum_state := self.curriculum.state_dict()):
            state["curriculum"] = curriculum_state
        return state

    def _restore_env_state(self, env_state: dict[str, Any] | None) -> None:
        """Restore the task's and the curriculum's state from :meth:`_collect_env_state` output."""
        if not env_state:
            return
        if self.curriculum is not None:
            self.curriculum.load_checkpoint_state(env_state)
        self._unwrap_env().load_checkpoint_state(env_state)
