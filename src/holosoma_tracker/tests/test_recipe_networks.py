from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from holosoma_tracker.networks import local
from holosoma_tracker.networks.local import BoundedLatent, HolosomaLocalActor, HolosomaLocalCritic

ort = pytest.importorskip("onnxruntime")


@pytest.fixture
def actor() -> HolosomaLocalActor:
    torch.manual_seed(0)
    return HolosomaLocalActor(local.OBS_DIM, 29)


def _unused_history_columns() -> list[int]:
    used = set(local.history_columns(local.HISTORY_FRAME_OFFSETS))
    return [column for column in range(local.PROPRIO_IN_DIM) if column not in used]


def test_released_parameter_names() -> None:
    state = HolosomaLocalActor(local.OBS_DIM, 29).state_dict()
    assert {name.split(".")[0] for name in state} == {"encoders", "decoder_mlp", "kinematic_decoder_mlp"}
    assert tuple(state["encoders.g1.0.weight"].shape) == (2048, local.REFERENCE_DIM)
    assert tuple(state["encoders.g1.8.weight"].shape) == (local.LATENT_DIM, 512)
    assert tuple(state["decoder_mlp.0.weight"].shape) == (2048, local.LATENT_DIM + local.PROPRIO_DIM)
    assert tuple(state["decoder_mlp.12.weight"].shape) == (29, 512)
    assert tuple(state["kinematic_decoder_mlp.8.weight"].shape) == (local.REFERENCE_DIM, 512)
    critic = HolosomaLocalCritic(512)
    assert {name.split(".")[0] for name in critic.state_dict()} == {"mlp"}
    assert critic(torch.zeros(3, 512)).shape == (3, 1)


def test_actor_rejects_other_observation_sizes() -> None:
    with pytest.raises(ValueError, match="2267"):
        HolosomaLocalActor(local.OBS_DIM + 1, 29)


def test_actor_reads_only_the_reference_block_and_five_history_frames(actor: HolosomaLocalActor) -> None:
    actor.eval()
    obs = torch.randn(4, local.OBS_DIM)
    with torch.no_grad():
        actions = actor(obs)
        assert actions.shape == (4, 29)
        ignored = obs.clone()
        ignored[:, local.PROPRIO_IN_DIM + local.REFERENCE_DIM :] = torch.randn(4, local.RESERVED_TARGET_DIM)
        ignored[:, _unused_history_columns()] = 0.0
        torch.testing.assert_close(actor(ignored), actions)
        changed = obs.clone()
        changed[:, local.PROPRIO_IN_DIM] += 1.0
        assert not torch.allclose(actor(changed), actions)


def test_actor_auxiliary_loss_is_the_scaled_reconstruction_error(actor: HolosomaLocalActor) -> None:
    obs = torch.randn(8, local.OBS_DIM)
    actions, aux = actor.forward_with_aux(obs)
    torch.testing.assert_close(actions, actor(obs))
    assert set(aux) == {"reconstruction"}
    tokens = actor.bottleneck(
        actor.encode(
            local.pack_reference(obs[:, local.PROPRIO_IN_DIM : local.PROPRIO_IN_DIM + local.REFERENCE_DIM]),
        )
    ).flatten(start_dim=1)
    reference = local.pack_reference(obs[:, local.PROPRIO_IN_DIM : local.PROPRIO_IN_DIM + local.REFERENCE_DIM])
    expected = 0.01 * nn.functional.mse_loss(actor.kinematic_decoder_mlp(tokens), reference)
    torch.testing.assert_close(aux["reconstruction"], expected)
    aux["reconstruction"].backward()
    assert actor.kinematic_decoder_mlp[0].weight.grad is not None


def test_bounded_latent_is_zero_at_zero_and_bounded() -> None:
    bound = BoundedLatent()
    torch.testing.assert_close(bound(torch.zeros(2, 32)), torch.zeros(2, 32), atol=1e-6, rtol=0.0)
    values = bound(torch.linspace(-50.0, 50.0, 101).unsqueeze(1).expand(-1, 32))
    half_l = 31 * 1.001 / 2
    assert float(values.min()) == pytest.approx((-half_l - 0.5) / 16, abs=1e-5)
    assert float(values.max()) == pytest.approx((half_l - 0.5) / 16, abs=1e-5)
    assert bound.state_dict() == {}


def test_actor_exports_to_onnx(actor: HolosomaLocalActor, tmp_path: Path) -> None:
    actor.eval()
    path = tmp_path / "actor.onnx"
    torch.onnx.export(
        actor,
        torch.zeros(1, local.OBS_DIM),
        str(path),
        input_names=["obs"],
        output_names=["actions"],
        opset_version=13,
        dynamo=False,
    )
    obs = torch.randn(1, local.OBS_DIM)
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    (actions,) = session.run(["actions"], {"obs": obs.numpy()})
    with torch.no_grad():
        np.testing.assert_allclose(actions, actor(obs).numpy(), rtol=1e-4, atol=1e-5)
