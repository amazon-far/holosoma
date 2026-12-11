from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING, Any

from loguru import logger

from holosoma.agents.modules.logging_utils import LoggingHelper
from holosoma.config_types.algo import AlgoInitConfig
from holosoma.envs.policy_task import PolicyTask
from holosoma.utils.helpers import instantiate
from holosoma.utils.inference_helpers import (
    attach_onnx_metadata,
    export_motion_and_policy_as_onnx,
    export_policy_as_onnx,
    get_action_scales_from_env,
    get_command_ranges_from_env,
    get_control_gains_from_env,
    get_urdf_text_from_robot_config,
)
from holosoma.utils.safe_torch_import import TensorboardSummaryWriter, nn, torch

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

    def setup(self) -> None:
        raise NotImplementedError

    def learn(self) -> None:
        raise NotImplementedError

    def load(self, path: str | None) -> Any:
        raise NotImplementedError

    @property
    def actor_onnx_wrapper(self) -> Any:
        raise NotImplementedError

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

    def _init_logging(self, log_dir: str, num_steps_per_env: int, num_learning_iterations: int) -> None:
        """Create the TensorBoard ``writer`` and the ``logging_helper`` for a run that logs to ``log_dir``."""
        self.log_dir = log_dir
        self.writer = TensorboardSummaryWriter(log_dir=self.log_dir, flush_secs=10)
        self.logging_helper = LoggingHelper(
            self.writer,
            self.log_dir,
            device=self.device,
            num_envs=self.env.num_envs,
            num_steps_per_env=num_steps_per_env,
            num_learning_iterations=num_learning_iterations,
            is_main_process=self.is_main_process,
            num_gpus=self.gpu_world_size,
        )

    def _all_reduce_grads(self, parameters: Iterable[nn.Parameter]) -> None:
        """Average the gradients of ``parameters`` across ranks in one all-reduce, skipping those without one."""
        with_grad = [parameter for parameter in parameters if parameter.grad is not None]
        if not with_grad:
            return
        flat_grad = torch.cat([parameter.grad.view(-1) for parameter in with_grad])
        torch.distributed.all_reduce(flat_grad, op=torch.distributed.ReduceOp.SUM)
        flat_grad /= self.gpu_world_size

        offset = 0
        for parameter in with_grad:
            numel = parameter.numel()
            parameter.grad.copy_(flat_grad[offset : offset + numel].view_as(parameter.grad))
            offset += numel

    def _broadcast_from_rank_zero(self, parameters: Iterable[torch.Tensor]) -> None:
        """Overwrite ``parameters`` on every rank with rank zero's values."""
        for parameter in parameters:
            torch.distributed.broadcast(parameter.data, src=0)
        logger.info(f"Synchronized {type(self).__name__} model weights across {self.gpu_world_size} GPUs")

    def _export_policy_onnx(
        self,
        onnx_file_path: str,
        env: PolicyTask,
        actor_obs_keys: list[str],
        example_actor_obs: torch.Tensor,
        iteration: int,
    ) -> None:
        """Export ``actor_onnx_wrapper`` to ``onnx_file_path`` with deployment metadata and upload it to the logger.

        ``env`` is the unwrapped task. ``example_actor_obs`` traces the export when the task has no motion command.
        """
        motion_command = env.command_manager.get_state("motion_command")
        if motion_command is not None:
            export_motion_and_policy_as_onnx(
                self.actor_onnx_wrapper,
                motion_command,
                onnx_file_path,
                self.device,
            )
        else:
            export_policy_as_onnx(
                wrapper=self.actor_onnx_wrapper,
                onnx_file_path=onnx_file_path,
                example_obs_dict={"actor_obs": example_actor_obs},
            )

        kp_list, kd_list = get_control_gains_from_env(env)
        cmd_ranges = get_command_ranges_from_env(env)
        action_scale_metadata = get_action_scales_from_env(env).detach().cpu().tolist()
        urdf_file_path, urdf_str = get_urdf_text_from_robot_config(env.robot_config)
        observation_manager = env.observation_manager

        metadata = {
            "dof_names": env.robot_config.dof_names,
            "kp": kp_list,
            "kd": kd_list,
            "action_scale": action_scale_metadata,
            "command_ranges": cmd_ranges,
            "robot_urdf": urdf_str,
            "robot_urdf_path": urdf_file_path,
            "observation_layout": observation_manager.get_observation_layout(actor_obs_keys),
            "observation_clip": observation_manager.cfg.clip_observations,
        }
        metadata.update(self._checkpoint_metadata(iteration=iteration))

        attach_onnx_metadata(
            onnx_path=onnx_file_path,
            metadata=metadata,
        )

        self.logging_helper.save_to_wandb(onnx_file_path)

    def _synchronize_curriculum_metrics(self) -> None:
        """Synchronize curriculum-related metrics across all GPUs."""
        env = self._unwrap_env()
        env.synchronize_curriculum_state(device=self.device, world_size=self.gpu_world_size)

    def get_inference_policy(self, device: str | None = None) -> Callable[[dict[str, torch.Tensor]], torch.Tensor]:
        """Return a function mapping an observation dict to actions, with the policy moved to ``device`` if given."""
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
        """Collect environment state for checkpointing via the environment interface."""
        env = self._unwrap_env()
        state = env.get_checkpoint_state()
        return state or {}

    def _restore_env_state(self, env_state: dict[str, Any] | None) -> None:
        """Restore environment state from checkpoint via the environment interface."""
        if not env_state:
            return
        env = self._unwrap_env()
        env.load_checkpoint_state(env_state)
