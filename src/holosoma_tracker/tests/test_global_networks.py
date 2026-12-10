"""The Holosoma-Global networks, their PPO wrappers and export."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import onnx
import pytest
import torch

from holosoma.agents.ppo.ppo import EmpiricalNormalization
from holosoma.config_types.observation import ObservationManagerCfg, ObsTermCfg
from holosoma_tracker.agents.config import TransformerConfig
from holosoma_tracker.agents.global_ppo import PassthroughTailNormalization
from holosoma_tracker.export import export_tracker_onnx
from holosoma_tracker.networks.global_tracker import (
    HolosomaGlobalActor,
    HolosomaGlobalObservationLayout,
    HolosomaGlobalPPOActor,
)

LAYOUT = HolosomaGlobalObservationLayout()
NUM_ACTIONS = 29
SMALL_TRANSFORMER = TransformerConfig(d_model=32, n_heads=2, n_layers=2, mlp_ratio=2, recon_hidden_dims=[16])


def _network(seed: int = 0) -> HolosomaGlobalActor:
    torch.manual_seed(seed)
    network = HolosomaGlobalActor(LAYOUT.obs_dim, NUM_ACTIONS, SMALL_TRANSFORMER, [32, 16])
    # Undo the near-zero action-head init so that input changes are visible in the output.
    torch.nn.init.normal_(network.action_head[-1].weight)
    return network


def _observation(batch: int, sparse: bool, seed: int = 0) -> torch.Tensor:
    obs = torch.randn(batch, LAYOUT.obs_dim, generator=torch.Generator().manual_seed(seed))
    obs[:, -2:] = torch.tensor([1.0, 1.0 if sparse else 0.0])
    return obs


def _block(name: str) -> slice:
    start = {"proprio": 0, "dense": LAYOUT.proprio_dim, "sparse": LAYOUT.proprio_dim + LAYOUT.dense_dim}[name]
    width = {"proprio": LAYOUT.proprio_dim, "dense": LAYOUT.dense_dim, "sparse": LAYOUT.sparse_dim}[name]
    return slice(start, start + width)


def test_default_layout_is_the_release_contract() -> None:
    assert LAYOUT.proprio_frame_dim == 96
    assert LAYOUT.proprio_dim == 864
    assert LAYOUT.history_frames == 5
    assert LAYOUT.dense_dim == 335
    assert LAYOUT.obs_dim == 1501


def test_history_gather_picks_every_second_frame_per_term() -> None:
    layout = HolosomaGlobalObservationLayout(proprio_term_dims=(2, 1), history_frames_in=3, history_stride=2)
    # Term-major storage: term0 = [f0 f0 | f1 f1 | f2 f2] (0..5), term1 = [f0 | f1 | f2] (6..8).
    assert layout.history_columns() == [0, 1, 6, 4, 5, 8]


def test_dense_gather_regroups_blocks_per_frame() -> None:
    layout = HolosomaGlobalObservationLayout(num_dofs=1, num_target_frames=2)
    # [jp0 jp1 | jv0 jv1 | rp0(3) rp1(3) | ro0(6) ro1(6)]
    expected = [0, 2, 4, 5, 6, 10, 11, 12, 13, 14, 15]
    expected += [1, 3, 7, 8, 9, 16, 17, 18, 19, 20, 21]
    assert layout.dense_columns() == expected


def test_forward_shape_and_dim_check() -> None:
    network = _network()
    assert network(_observation(4, sparse=False)).shape == (4, NUM_ACTIONS)
    with pytest.raises(ValueError, match="1501"):
        HolosomaGlobalActor(100, NUM_ACTIONS, SMALL_TRANSFORMER, [32])


@pytest.mark.parametrize(("sparse", "ignored"), [(False, "sparse"), (True, "dense")])
def test_mode_select_masks_the_inactive_targets(sparse: bool, ignored: str) -> None:
    network = _network().eval()
    obs = _observation(3, sparse=sparse)
    perturbed = obs.clone()
    perturbed[:, _block(ignored)] += 10.0
    torch.testing.assert_close(network(obs), network(perturbed))


@pytest.mark.parametrize(("sparse", "used"), [(False, "dense"), (True, "sparse"), (False, "proprio")])
def test_active_inputs_change_the_action(sparse: bool, used: str) -> None:
    network = _network().eval()
    obs = _observation(3, sparse=sparse)
    perturbed = obs.clone()
    perturbed[:, _block(used)] += 1.0
    assert not torch.allclose(network(obs), network(perturbed))


def test_aux_losses_only_on_request() -> None:
    actor = HolosomaGlobalPPOActor(_network(), NUM_ACTIONS, init_noise_std=0.05)
    obs = _observation(4, sparse=True)
    actor.act({"actor_obs": obs})
    with pytest.raises(RuntimeError, match="not evaluated"):
        actor.take_aux_losses()

    actor.request_aux_losses()
    actions = actor.act({"actor_obs": obs})
    losses = actor.take_aux_losses()
    assert actions.shape == (4, NUM_ACTIONS)
    assert set(losses) == {"dense_recon", "dense_sparse_latent"}
    assert all(loss.ndim == 0 and torch.isfinite(loss) for loss in losses.values())
    sum(losses.values()).backward()
    assert actor.actor_module.recon_head[-1].weight.grad is not None


def test_dense_rows_have_zero_alignment_loss() -> None:
    _, losses = _network().forward_with_aux(_observation(4, sparse=False))
    assert losses["dense_sparse_latent"].item() == 0.0


def test_forward_with_aux_returns_the_forward_actions() -> None:
    network = _network().eval()
    obs = _observation(3, sparse=True)
    actions, _ = network.forward_with_aux(obs)
    torch.testing.assert_close(actions, network(obs), rtol=0.0, atol=0.0)


def test_pose_validity_flag_starts_neutral_and_conditions_every_token() -> None:
    flagged_config = replace(SMALL_TRANSFORMER, pose_validity_input=True)
    assert HolosomaGlobalObservationLayout(pose_validity_dim=1).obs_dim == LAYOUT.obs_dim + 1
    torch.manual_seed(0)
    plain = HolosomaGlobalActor(LAYOUT.obs_dim, NUM_ACTIONS, SMALL_TRANSFORMER, [32, 16])
    torch.manual_seed(0)
    flagged = HolosomaGlobalActor(LAYOUT.obs_dim + 1, NUM_ACTIONS, flagged_config, [32, 16])
    assert flagged.validity_embed is not None
    assert set(flagged.state_dict()) - set(plain.state_dict()) == {"validity_embed.weight", "validity_embed.bias"}
    plain.load_state_dict({k: v for k, v in flagged.state_dict().items() if k in plain.state_dict()})
    obs = _observation(3, sparse=False)
    for flag in (0.0, 1.0):
        with_flag = torch.cat((obs, torch.full((3, 1), flag)), dim=-1)
        torch.testing.assert_close(flagged.eval()(with_flag), plain.eval()(obs))  # zero-initialized embedding
    torch.nn.init.normal_(flagged.validity_embed.weight)
    torch.nn.init.normal_(flagged.action_head[-1].weight)
    trusted = flagged(torch.cat((obs, torch.ones(3, 1)), dim=-1))
    lost = flagged(torch.cat((obs, torch.zeros(3, 1)), dim=-1))
    assert not torch.allclose(trusted, lost)


def test_policy_std_is_the_unbounded_parameter() -> None:
    actor = HolosomaGlobalPPOActor(_network(), NUM_ACTIONS, init_noise_std=0.05)
    actor.act({"actor_obs": _observation(2, sparse=False)})
    torch.testing.assert_close(actor.action_std, torch.full((2, NUM_ACTIONS), 0.05))


def test_normalizer_passthrough_tail_keeps_raw_features() -> None:
    normalizer = PassthroughTailNormalization(5, "cpu", 2)
    data = torch.randn(64, 5) * 3.0 + 7.0
    out = normalizer(data)
    torch.testing.assert_close(out[:, -2:], data[:, -2:])
    assert out[:, :3].abs().mean() < 2.0
    reference = EmpiricalNormalization(shape=5, device="cpu")
    torch.testing.assert_close(out[:, :3], reference(data)[:, :3], rtol=0.0, atol=0.0)
    assert list(normalizer.state_dict()) == [*reference.state_dict(), "_keep_raw"]
    with pytest.raises(ValueError, match="passthrough_tail"):
        PassthroughTailNormalization(5, "cpu", 6)


def _with_pose_validity(observation: ObservationManagerCfg) -> ObservationManagerCfg:
    """Holosoma-Global's observation with the Super Odometry pose-validity target appended."""
    targets = observation.groups["actor_targets"]
    validity = ObsTermCfg(func="holosoma_tracker.terms.global_odometry:pose_validity")
    terms = {**targets.terms, "obs4_pose_validity": validity}
    return replace(observation, groups={**observation.groups, "actor_targets": replace(targets, terms=terms)})


@pytest.mark.parametrize(
    ("pose_validity", "spec_name"), [(False, "holosoma-global"), (True, "holosoma-global-pose-validity")]
)
def test_export_carries_the_holosoma_global_contract(tmp_path: Path, pose_validity: bool, spec_name: str) -> None:
    from holosoma_tracker.config_values.experiment import holosoma_global
    from holosoma_tracker.export import configured_action_scales, tracker_contract_metadata

    robot, observation = holosoma_global.robot, holosoma_global.observation
    action = holosoma_global.action
    assert action is not None
    assert observation is not None
    if pose_validity:
        observation = _with_pose_validity(observation)
    metadata = tracker_contract_metadata(
        spec_name=spec_name,
        robot_preset="g1-29dof-model15",
        robot=robot,
        action=action,
        observation=observation,
        actor_obs_keys=["actor_obs", "actor_targets"],
        action_scale=configured_action_scales(robot, action),
    )
    transformer = replace(SMALL_TRANSFORMER, pose_validity_input=pose_validity)
    torch.manual_seed(0)
    network = HolosomaGlobalActor(LAYOUT.obs_dim + int(pose_validity), NUM_ACTIONS, transformer, [32])
    torch.nn.init.normal_(network.action_head[-1].weight)
    network.eval()
    path = tmp_path / "holosoma_global.onnx"
    export_tracker_onnx(network, path, metadata, observation_dim=network.obs_dim, action_dim=NUM_ACTIONS)
    model = onnx.load(str(path))
    assert {entry.key: entry.value for entry in model.metadata_props} == metadata

    ort = pytest.importorskip("onnxruntime")
    obs = _observation(1, sparse=False)
    if pose_validity:
        obs = torch.cat((obs, torch.ones(1, 1)), dim=-1)
    (onnx_action,) = ort.InferenceSession(str(path)).run(None, {"obs": obs.numpy()})
    torch.testing.assert_close(torch.from_numpy(onnx_action), network(obs), atol=1e-5, rtol=1e-4)
