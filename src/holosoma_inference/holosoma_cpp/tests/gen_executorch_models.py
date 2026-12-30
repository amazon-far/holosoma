#!/usr/bin/env python3
"""Emit one small policy as .onnx and as ExecuTorch .pte programs, with the same weights, for C++ tests.

holosoma's exporters write policy.onnx, policy_xnnpack.pte and policy_tensorrt.pte. policy_external.pte keeps its
weights in policy_external.ptd, as a GPU program can. The other programs are broken on purpose.
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import torch
from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
from executorch.exir import ExecutorchBackendConfig, to_edge_transform_and_lower
from executorch.exir.backend.compile_spec_schema import CompileSpec
from executorch.exir.passes import MemoryPlanningPass
from executorch.exir.passes.propagate_device_config import PropagateDeviceConfig

from holosoma.utils.inference_helpers import attach_onnx_metadata, export_policy_as_onnx, export_policy_as_pte

OBS_DIM = 47
ACTION_DIM = 12
METADATA = {
    "dof_names": [f"joint_{i}" for i in range(ACTION_DIM)],
    "kp": [40.0] * ACTION_DIM,
    "kd": [1.0] * ACTION_DIM,
}


class TwoByTwo(torch.nn.Module):
    def forward(self, a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return a + b, a - b


def write_program(path, policy, example_inputs, inputs=("actor_obs",), outputs=("action",), partitioner=None, **config):
    """Write a program that export_policy_as_pte would not write."""
    signature = {
        "inputs": inputs,
        "outputs": outputs,
        "metadata": {key: json.dumps(value) for key, value in METADATA.items()},
    }
    program = to_edge_transform_and_lower(
        torch.export.export(policy, example_inputs),
        partitioner=partitioner,
        constant_methods={"signature": json.dumps(signature)},
    ).to_executorch(ExecutorchBackendConfig(**config))
    path.write_bytes(program.buffer)
    return program


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tensorrt", action="store_true", help="also export a TensorRT program when a GPU is present")
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(0)
    policy = torch.nn.Sequential(
        torch.nn.Linear(OBS_DIM, 64), torch.nn.LayerNorm(64), torch.nn.ELU(), torch.nn.Linear(64, ACTION_DIM)
    ).eval()
    obs = torch.zeros(1, OBS_DIM)
    export_policy_as_onnx(policy, str(output / "policy.onnx"), {"actor_obs": obs})
    attach_onnx_metadata(str(output / "policy.onnx"), METADATA)
    export_policy_as_pte(policy, str(output / "policy_xnnpack.pte"), {"actor_obs": obs}, METADATA)
    (output / "policy_tensorrt.pte").unlink(missing_ok=True)
    if args.tensorrt and torch.cuda.is_available():
        export_policy_as_pte(policy, str(output / "policy_tensorrt.pte"), {"actor_obs": obs}, METADATA, "tensorrt")

    program = write_program(output / "policy_external.pte", policy, (obs,), external_constants=True)
    with tempfile.TemporaryDirectory() as staging:
        program.write_tensor_data_to_file(staging)
        (data_file,) = Path(staging).glob("*.ptd")
        shutil.move(data_file, output / "policy_external.ptd")

    # One wrong byte, at the end of the signature text, that ExecuTorch's default check does not notice.
    program_bytes = (output / "policy_xnnpack.pte").read_bytes()
    (output / "damaged.pte").write_bytes(program_bytes.replace(b'"}}\0', b'"}}\1'))
    program = to_edge_transform_and_lower(torch.export.export(policy, (obs,))).to_executorch()
    (output / "no_signature.pte").write_bytes(program.buffer)

    write_program(output / "repeated_input.pte", TwoByTwo(), (obs, obs), ["obs", "obs"], ["sum", "difference"])
    write_program(output / "repeated_output.pte", TwoByTwo(), (obs, obs), ["a", "b"], ["action", "action"])
    write_program(output / "missing_name.pte", TwoByTwo(), (obs, obs), ["a", "b"], ["action"])
    unplanned = {"memory_planning_pass": MemoryPlanningPass(alloc_graph_input=False, alloc_graph_output=False)}
    write_program(output / "unplanned_output.pte", policy, (obs,), **unplanned)
    write_program(output / "column_major.pte", policy, (torch.zeros(OBS_DIM, 2).T[:1],))
    gpu = XnnpackPartitioner()
    gpu.delegation_spec.compile_specs.append(CompileSpec("target_device", b"cuda:0"))
    on_gpu = PropagateDeviceConfig(skip_h2d_for_method_inputs=True, skip_d2h_for_method_outputs=True)
    linear = torch.nn.Linear(OBS_DIM, ACTION_DIM)
    write_program(output / "gpu.pte", linear, (obs,), partitioner=[gpu], propagate_device_config=on_gpu, **unplanned)
    write_program(output / "float64.pte", linear.double(), (obs.double(),))


if __name__ == "__main__":
    main()
