"""Minimal unit test for ExecuTorch export functionality."""

import functools
import json

import pytest
import torch
from torch import nn

from holosoma.agents.modules.module_utils import setup_ppo_actor_module
from holosoma.config_types.algo import LayerConfig, ModuleConfig
from holosoma.utils.inference_helpers import export_policy_as_pte

OBS_DIM, ACT_DIM = 10, 5
METADATA = {"dof_names": [f"joint_{i}" for i in range(ACT_DIM)], "kp": [20.0] * ACT_DIM}


class ActorWrapper(nn.Module):
    """Wrapper matching PPO's actor_onnx_wrapper pattern."""

    def __init__(self, actor: nn.Module):
        super().__init__()
        self.actor = actor

    def forward(self, actor_obs: torch.Tensor) -> torch.Tensor:
        return self.actor.act_inference({"actor_obs": actor_obs})


class TupleActor(nn.Module):
    """Returns (action, extra) like a raw FastSAC actor, which the exporter must refuse."""

    def __init__(self, wrapper: nn.Module):
        super().__init__()
        self.wrapper = wrapper

    def forward(self, actor_obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        action = self.wrapper(actor_obs)
        return action, action * 2


class RunningMeanPolicy(nn.Module):
    """Updates a buffer like a running observation normalizer, which the exporter must refuse."""

    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.ones(OBS_DIM))
        self.out = nn.Linear(OBS_DIM, ACT_DIM)

    def forward(self, actor_obs: torch.Tensor) -> torch.Tensor:
        self.mean.copy_(0.9 * self.mean + 0.1 * actor_obs[0])
        return self.out(actor_obs - self.mean)


class ScaledPolicy(nn.Module):
    """The multiply by a weight is what the TensorRT test keeps out of TensorRT."""

    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(OBS_DIM, 16)
        self.scale = nn.Parameter(torch.randn(16))
        self.out = nn.Linear(16, ACT_DIM)

    def forward(self, actor_obs: torch.Tensor) -> torch.Tensor:
        return self.out(torch.relu(self.hidden(actor_obs)) * self.scale)


def make_wrapper() -> nn.Module:
    module_config = ModuleConfig(
        type="MLP",
        input_dim=["actor_obs"],
        output_dim=[ACT_DIM],
        layer_config=LayerConfig(
            hidden_dims=[64],
            activation="ReLU",
            dropout_prob=0.0,
        ),
        min_noise_std=None,
        min_mean_noise_std=None,
    )
    actor = setup_ppo_actor_module(
        obs_dim_dict={"actor_obs": OBS_DIM},
        module_config=module_config,
        num_actions=ACT_DIM,
        init_noise_std=0.1,
        device="cpu",
        history_length={"actor_obs": 1},
    )
    return ActorWrapper(actor).eval()


def check_signature(program) -> None:
    signature = json.loads(program.load_method("signature").execute([])[0])
    assert signature["inputs"] == ["actor_obs"]
    assert signature["outputs"] == ["action"]
    assert {key: json.loads(value) for key, value in signature["metadata"].items()} == METADATA


def test_export_policy_as_pte_refuses_bad_arguments(tmp_path):
    """These checks run before ExecuTorch is imported, so they need no ExecuTorch install."""
    wrapper = make_wrapper()
    example_obs = {"actor_obs": torch.zeros(1, OBS_DIM)}
    with pytest.raises(ValueError, match="only the action tensor"):
        export_policy_as_pte(TupleActor(wrapper), str(tmp_path / "policy.pte"), example_obs, METADATA)
    with pytest.raises(ValueError, match="must not update a buffer"):
        export_policy_as_pte(RunningMeanPolicy(), str(tmp_path / "policy.pte"), example_obs, METADATA)
    with pytest.raises(ValueError, match="Unknown ExecuTorch backend"):
        export_policy_as_pte(wrapper, str(tmp_path / "policy.pte"), example_obs, METADATA, backend="metal")
    with pytest.raises(ValueError, match="must end in .pte"):
        export_policy_as_pte(wrapper, str(tmp_path / "policy.onnx"), example_obs, METADATA)


def test_export_policy_as_pte(tmp_path):
    """Test ExecuTorch export, load, signature and output against eager PyTorch."""
    runtime = pytest.importorskip("executorch.runtime")
    wrapper = make_wrapper()
    pte_path = tmp_path / "test_policy.pte"
    pte_path.with_suffix(".ptd").touch()  # left by an earlier GPU export; the runtime would load it with this program
    example_obs = torch.zeros(OBS_DIM, 2).T[:1]  # not contiguous; the native runtime takes only contiguous tensors
    export_policy_as_pte(wrapper, str(pte_path), {"actor_obs": example_obs}, METADATA)

    assert list(tmp_path.iterdir()) == [pte_path]
    assert b"XnnpackBackend" in pte_path.read_bytes()
    program = runtime.Runtime.get().load_program(pte_path)
    check_signature(program)
    obs = torch.randn(1, OBS_DIM)
    (action,) = program.load_method("forward").execute([obs])
    with torch.no_grad():
        expected = wrapper(obs)
    assert action.shape == (1, ACT_DIM)
    torch.testing.assert_close(action, expected, rtol=1e-5, atol=1e-5)


def test_export_policy_as_pte_records_eval_mode(tmp_path):
    """Like export_policy_as_onnx, the export records eval-mode behavior; every module keeps its mode."""
    runtime = pytest.importorskip("executorch.runtime")
    policy = nn.Sequential(nn.Linear(OBS_DIM, 16), nn.Dropout(0.5), nn.Linear(16, ACT_DIM).eval())
    modes = [module.training for module in policy.modules()]
    pte_path = tmp_path / "policy.pte"
    export_policy_as_pte(policy, str(pte_path), {"actor_obs": torch.zeros(1, OBS_DIM)}, METADATA)

    assert [module.training for module in policy.modules()] == modes
    obs = torch.randn(1, OBS_DIM)
    (action,) = runtime.Runtime.get().load_program(pte_path).load_method("forward").execute([obs])
    with torch.no_grad():
        expected = policy.eval()(obs)
    torch.testing.assert_close(action, expected, rtol=1e-5, atol=1e-5)


def test_export_policy_as_pte_tensorrt(tmp_path, monkeypatch):
    """The CUDA backend's part writes a data file, which has to land beside the program and run with it."""
    torch_tensorrt = pytest.importorskip("torch_tensorrt")
    # Importing it registers the TensorRT delegate with ExecuTorch's runtime, which runs the program below.
    pytest.importorskip("torch_tensorrt_executorch_runtime")
    runtime = pytest.importorskip("executorch.runtime")
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    compile_with_tensorrt = torch_tensorrt.dynamo.compile
    monkeypatch.setattr(
        torch_tensorrt.dynamo,
        "compile",
        functools.partial(compile_with_tensorrt, torch_executed_ops={"torch.ops.aten.mul.Tensor"}),
    )
    pte_path = tmp_path / "policy.pte"
    policy = ScaledPolicy().eval()
    export_policy_as_pte(policy, str(pte_path), {"actor_obs": torch.zeros(1, OBS_DIM)}, METADATA, backend="tensorrt")

    assert sorted(path.name for path in tmp_path.iterdir()) == ["policy.ptd", "policy.pte"]
    program_bytes = pte_path.read_bytes()
    assert b"TensorRTBackend" in program_bytes
    assert b"CudaBackend" in program_bytes
    program = runtime.Runtime.get().load_program(pte_path, data_path=tmp_path / "policy.ptd")
    check_signature(program)
    obs = torch.randn(1, OBS_DIM)
    (action,) = program.load_method("forward").execute([obs])
    with torch.no_grad():
        expected = policy(obs)
    torch.testing.assert_close(action, expected, rtol=1e-4, atol=1e-4)
