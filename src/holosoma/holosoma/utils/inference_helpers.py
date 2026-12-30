from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import onnx
import torch

from holosoma.utils.path import resolve_asset_path

if TYPE_CHECKING:
    from holosoma.config_types.robot import RobotConfig
    from holosoma.envs.policy_task import PolicyTask


def _find_input_dim_from_module(module: torch.nn.Module) -> int:
    """Finds the input dimension by examining a torch module's structure.

    Tries multiple strategies to find the first Linear layer's input features.
    """
    # Strategy 1: PPO-style - actor_module.module (torch.nn.Sequential)
    if hasattr(module, "actor_module") and hasattr(module.actor_module, "module"):
        core_model = module.actor_module.module
        if hasattr(core_model[0], "in_features"):
            return cast("int", core_model[0].in_features)

    # Strategy 2: FastSAC/FastTD3-style - .net attribute
    if hasattr(module, "net") and len(module.net) > 0:
        if hasattr(module.net[0], "in_features"):
            return cast("int", module.net[0].in_features)

    # Strategy 3: Find first Linear layer in module tree
    for submodule in module.modules():
        if isinstance(submodule, torch.nn.Linear):
            return cast("int", submodule.in_features)

    raise ValueError(f"Cannot determine input dimension from module: {type(module)}")


def _extract_actor_model_and_input_dim(actor_wrapper: Any) -> tuple[torch.nn.Module, int]:
    """Extracts the underlying actor model and input dimension from various actor wrapper types.

    This function handles the complete actor pipeline including observation normalization.

    Parameters
    ----------
    actor_wrapper : object
        Actor wrapper containing the actor model. Can be various types including:
        - PPO actors: ActorWrapper -> PPOActor -> actor_module.module (torch.nn.Sequential)
        - FastSAC actors: ActorWrapper(with obs_normalizer) -> FastSAC Actor (custom module)
        - FastTD3 actors: ActorWrapper(with obs_normalizer) -> FastTD3 Actor (custom module)

    Returns
    -------
    complete_actor_model : torch.nn.Module
        The complete actor model including observation normalization if present.
    input_dimension : int
        The input dimension of the actor model.

    Notes
    -----
    The returned actor_model includes observation normalization if present,
    so it can be called directly with raw observations.
    """
    # If it's already a complete wrapper (from actor_onnx_wrapper), use it directly
    if hasattr(actor_wrapper, "forward") and hasattr(actor_wrapper, "actor"):
        # Use the complete wrapper that includes obs normalization
        complete_model = actor_wrapper
        # Find input dim from the inner actor
        input_dim = _find_input_dim_from_module(actor_wrapper.actor)
        return complete_model, input_dim

    # Otherwise, extract the inner actor and find its input dimension
    inner_actor = getattr(actor_wrapper, "actor", actor_wrapper)

    if not isinstance(inner_actor, torch.nn.Module):
        raise ValueError(
            f"Unsupported actor type: {type(inner_actor)}. Expected torch.nn.Module or wrapper with .actor attribute"
        )

    input_dim = _find_input_dim_from_module(inner_actor)

    # For unwrapped actors, we might need to return the inner model for certain types
    # PPO: Return the core Sequential model, others: return the actor itself
    if hasattr(inner_actor, "actor_module") and hasattr(inner_actor.actor_module, "module"):
        return inner_actor.actor_module.module, input_dim
    return inner_actor, input_dim


def export_policy_as_onnx(wrapper: torch.nn.Module, onnx_file_path: str, example_obs_dict: Mapping[str, Any]) -> None:
    # Ensure parent directory exists
    os.makedirs(Path(onnx_file_path).parent, exist_ok=True)
    example_input_list = example_obs_dict["actor_obs"]

    # --- SUPPRESS LOGS START ---
    # Silence onnxscript and onnx_ir debug/info noise
    import logging

    for logger_name in ["onnxscript", "onnx_ir", "torch.onnx"]:
        logging.getLogger(logger_name).setLevel(logging.WARNING)
    # --- SUPPRESS LOGS END ---

    torch.onnx.export(
        wrapper,
        example_input_list,  # Pass x1 and x2 as separate inputs
        onnx_file_path,
        verbose=False,
        input_names=["actor_obs"],  # Specify the input names
        output_names=["action"],  # Name the output
        opset_version=13,
        dynamo=False,
    )


def export_policy_as_pte(
    wrapper: torch.nn.Module,
    pte_file_path: str,
    example_obs_dict: Mapping[str, Any],
    metadata: dict[str, Any],
    backend: str = "xnnpack",
) -> None:
    """Export the policy as an ExecuTorch ``.pte`` program, which the native runtime runs in place of an ``.onnx``.

    Parameters
    ----------
    wrapper : torch.nn.Module
        The wrapper that :func:`export_policy_as_onnx` gets, on the CPU. Like there, it is exported in eval mode.
    pte_file_path : str
        Path to write the program to. A ``"tensorrt"`` program can need a data file, which is written beside it with
        the same name and the suffix ``.ptd``.
    example_obs_dict : Mapping[str, Any]
        Its ``actor_obs`` is an example observation of one row, on the CPU.
    metadata : dict[str, Any]
        What :func:`attach_onnx_metadata` attaches to an ``.onnx``, such as the gains and joint names. A ``.pte``
        cannot be changed after the export.
    backend : str
        ``"xnnpack"`` for the CPU, or ``"tensorrt"``, which needs a GPU, a CUDA toolkit and ``torch_tensorrt`` at
        export and only runs on that GPU model and TensorRT version.
    """
    if backend not in ("xnnpack", "tensorrt"):
        raise ValueError(f"Unknown ExecuTorch backend '{backend}'; expected 'xnnpack' or 'tensorrt'")
    if Path(pte_file_path).suffix != ".pte":
        raise ValueError(f"'{pte_file_path}' must end in .pte, the suffix the native runtime runs on ExecuTorch")
    os.makedirs(Path(pte_file_path).parent, exist_ok=True)
    example_obs = example_obs_dict["actor_obs"].contiguous()
    signature = {
        "inputs": ["actor_obs"],
        "outputs": ["action"],
        "metadata": {key: json.dumps(value) for key, value in metadata.items()},
    }
    constant_methods = {"signature": json.dumps(signature)}

    # torch.onnx.export does the same for export_policy_as_onnx, so dropout never reaches a deployed policy.
    training_modules = [module for module in wrapper.modules() if module.training]
    wrapper.eval()
    try:
        exported = torch.export.export(wrapper, (example_obs,))
    finally:
        for module in training_modules:
            module.training = True
    if len(exported.graph_signature.user_outputs) != 1:
        raise ValueError("The policy must return only the action tensor; pass the wrapper export_policy_as_onnx gets")
    # Only after run_decompositions does the graph name the buffers that forward updates.
    if exported.run_decompositions({}).graph_signature.buffers_to_mutate:
        raise ValueError("The policy must not update a buffer in forward; a .pte neither saves its value nor resets it")
    with tempfile.TemporaryDirectory() as staging:
        program_path = Path(staging) / "policy.pte"
        if backend == "xnnpack":
            from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
            from executorch.exir import to_edge_transform_and_lower

            program = to_edge_transform_and_lower(
                exported, partitioner=[XnnpackPartitioner()], constant_methods=constant_methods
            ).to_executorch()
            program_path.write_bytes(program.buffer)
        else:
            import torch_tensorrt
            from executorch.backends.cuda.cuda_partitioner import CudaPartitioner

            compiled = torch_tensorrt.dynamo.compile(exported, inputs=[example_obs.cuda()], min_block_size=1)
            torch_tensorrt.save(
                compiled,
                str(program_path),
                output_format="executorch",
                partitioners=[CudaPartitioner([])],
                constant_methods=constant_methods,
            )
        # Data files are written next to the program under the delegate's own name; the native runtime
        # loads exactly one, named after the program.
        data_files = list(Path(staging).glob("*.ptd"))
        if len(data_files) > 1:
            raise RuntimeError(f"Expected at most one ExecuTorch data file, got {[f.name for f in data_files]}")
        data_file = Path(pte_file_path).with_suffix(".ptd")
        data_file.unlink(missing_ok=True)
        if data_files:
            shutil.move(data_files[0], data_file)
        shutil.move(program_path, pte_file_path)


def export_multi_agent_decouple_policy_as_onnx(
    wrapper: torch.nn.Module,
    path: str,
    exported_policy_name: str,
    example_obs_dict: Mapping[str, Any],
    config: Any,
) -> None:
    os.makedirs(path, exist_ok=True)
    path = os.path.join(path, exported_policy_name)
    body_keys = config.robot.get("body_keys", ["lower_body", "upper_body"])
    actor_obs_keys = {}
    for body_key in body_keys:
        actor_obs_keys[body_key] = config.algo.config.module_dict[f"actor_{body_key}"].input_dim

    # Prepare example inputs
    example_input_list = []
    for body_key in body_keys:
        actor_obs = torch.cat([example_obs_dict[value] for value in actor_obs_keys[body_key]], dim=-1)
        example_input_list.append(actor_obs)

    # Export to ONNX
    torch.onnx.export(
        wrapper,
        example_input_list,
        path,
        verbose=False,
        input_names=[f"actor_obs_{body_key}" for body_key in body_keys],
        output_names=["action"],
        opset_version=13,
        dynamo=False,
    )


class _OnnxMotionPolicyExporter(torch.nn.Module):
    def __init__(self, motion_command: Any, actor: Any, device: str | torch.device) -> None:
        super().__init__()
        self.device = device
        # Extract the underlying actor model and input dimension generically
        actor_model, self.input_dim = _extract_actor_model_and_input_dim(actor)
        # Wrap the actor to handle different return signatures
        self._wrapped_actor = self._create_actor_wrapper(actor_model)

        motion = motion_command.motion

        joint_pos = motion.joint_pos
        joint_vel = motion.joint_vel

        body_pos_w = motion.body_pos_w
        body_quat_w = motion.body_quat_w
        ref_body_index = motion_command.ref_body_index
        ref_body_pos_w = body_pos_w[:, ref_body_index, :]
        ref_body_quat_w = body_quat_w[:, ref_body_index, :]  # in xyzw

        self.joint_pos = joint_pos.to("cpu")
        self.joint_vel = joint_vel.to("cpu")
        self.ref_body_pos_w = ref_body_pos_w.to("cpu")
        self.ref_body_quat_w = ref_body_quat_w.to("cpu")

        self.time_step_total = self.joint_pos.shape[0]

    def _create_actor_wrapper(self, actor_model: torch.nn.Module) -> torch.nn.Module:
        """Creates a wrapper that normalizes actor output to just return actions."""

        class ActorWrapper(torch.nn.Module):
            def __init__(self, actor: torch.nn.Module) -> None:
                super().__init__()
                self.actor = actor

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                output = self.actor(x)
                # Handle different return signatures:
                # - PPO Sequential: returns tensor directly
                # - PPO ActorWrapper: returns tensor directly
                # - FastSAC/FastTD3: returns tuple (action, mean, log_std) or (action, ...)
                # - FastSAC/FastTD3 ActorWrapper: already returns action tensor
                if isinstance(output, tuple):
                    return output[0]  # Return first element (action)
                return output  # Return as-is for tensors

        return ActorWrapper(actor_model)

    def forward(
        self, x: torch.Tensor, time_step: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        time_step_clamped = torch.clamp(time_step.long().squeeze(-1), max=self.time_step_total - 1)
        return (
            self._wrapped_actor(x),
            self.joint_pos[time_step_clamped],
            self.joint_vel[time_step_clamped],
            self.ref_body_pos_w[time_step_clamped],
            self.ref_body_quat_w[time_step_clamped],
        )

    def export(self, onnx_file_path: str) -> None:
        onnx_file_dir = os.path.dirname(onnx_file_path)
        os.makedirs(onnx_file_dir, exist_ok=True)
        self.to("cpu")
        obs = torch.zeros(1, self.input_dim)
        time_step = torch.zeros(1, 1)
        torch.onnx.export(
            self,
            (obs, time_step),
            onnx_file_path,
            export_params=True,
            opset_version=13,
            verbose=False,
            input_names=["obs", "time_step"],
            output_names=["actions", "joint_pos", "joint_vel", "ref_pos_xyz", "ref_quat_xyzw"],
            dynamo=False,
        )
        self.to(self.device)


def export_motion_and_policy_as_onnx(
    actor: object,
    motion_command: object,
    onnx_file_path: str,
    device: str,
) -> None:
    policy_exporter = _OnnxMotionPolicyExporter(motion_command, actor, device)
    policy_exporter.export(onnx_file_path)


def attach_onnx_metadata(onnx_path: str, metadata: dict[str, Any]) -> None:
    """Attach custom metadata to an ONNX model file.

    Loads the ONNX model, appends metadata key-value pairs (values are serialized as JSON),
    and saves the modified model back to the same file.

    Parameters
    ----------
    onnx_path : str
        Path to the ONNX model file to modify.
    metadata : dict[str, Any]
        Dictionary of metadata to attach. Values are JSON-serialized before storage.
    """
    model = onnx.load(onnx_path)

    for k, v in metadata.items():
        entry = onnx.StringStringEntryProto()
        entry.key = k
        entry.value = json.dumps(v)
        model.metadata_props.append(entry)

    onnx.save(model, onnx_path)


def get_control_gains_from_env(env: PolicyTask) -> tuple[list[float], list[float]]:
    """Return the gains applied by the active joint action term."""
    p_gains = getattr(env, "p_gains", None)
    d_gains = getattr(env, "d_gains", None)
    if p_gains is None or d_gains is None:
        raise ValueError("Policy export requires an active joint controller exposing p_gains and d_gains.")
    return p_gains.detach().cpu().tolist(), d_gains.detach().cpu().tolist()


def get_action_scales_from_env(env: PolicyTask) -> torch.Tensor:
    """Return the action scales applied by the active joint action term."""
    action_scales = getattr(env, "action_scales", None)
    if action_scales is None:
        raise ValueError("Joint-position control requires an active action term exposing action_scales.")
    return cast("torch.Tensor", action_scales)


def get_command_ranges_from_env(env: PolicyTask) -> dict[str, Sequence[float]] | None:
    """Extract command limits from env command manager."""

    if env.command_manager is not None:
        locomotion_cmd = env.command_manager.get_term("locomotion_command")
        if locomotion_cmd is not None and hasattr(locomotion_cmd, "command_ranges"):
            return cast("dict[str, Sequence[float]]", locomotion_cmd.command_ranges)
    return None


def get_urdf_text_from_robot_config(robot_config: RobotConfig) -> tuple[str, str]:
    """Extract URDF text from the robot config.

    Returns
    -------
    tuple[str, str]
        (urdf_file_path, urdf_str) - Path to URDF file and its contents
    """
    urdf_file_path = resolve_asset_path(robot_config.asset.urdf_file, robot_config.asset.asset_root)
    urdf_str = Path(urdf_file_path).read_text(encoding="utf-8")
    return urdf_file_path, urdf_str
