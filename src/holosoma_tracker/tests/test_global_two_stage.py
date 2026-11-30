"""The two training stages of Holosoma-Global: ``exp:holosoma-global`` and ``exp:holosoma-global-superodom``.

Both presets resolve, the second stage changes exactly its listed leaves, and its warm start loads an expanded
checkpoint of the first stage through ``GlobalPPO.load``, with the first stage's actions for either validity value.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import pytest
import torch

from holosoma.agents.ppo.ppo import EmpiricalNormalization
from holosoma.config_values.experiment import get_annotated_experiment_config
from holosoma.utils.config_registry import parse_config
from holosoma_tracker.agents.global_ppo import GlobalPPO, PassthroughTailNormalization
from holosoma_tracker.agents.modules import TrackerCritic
from holosoma_tracker.global_checkpoint import expand_pose_validity
from holosoma_tracker.networks.global_tracker import HolosomaGlobalActor, HolosomaGlobalCritic, HolosomaGlobalPPOActor

MOTION = "command.setup_terms.motion_command.params.motion_config"
TARGETS = "observation.groups.actor_targets.terms."
# Every leaf stage 2 may change, with the stage-1 -> stage-2 values (None: any; new terms are listed by prefix).
STAGE2_CHANGES = {
    "training.name": ("holosoma_global", "holosoma_global_superodom"),
    "algo.config.transformer.pose_validity_input": (False, True),
    "reward.terms.motion_local_end_effectors.weight": (1.0, 2.0),
    "algo.config.num_learning_iterations": (35000, 3500),
    "algo.config.actor_learning_rate": (2e-5, 6e-6),
    "algo.config.min_actor_learning_rate": (1e-5, 3e-6),
    "algo.config.max_actor_learning_rate": (2e-4, 6e-5),
    "algo.config.critic_learning_rate": (1e-4, 3e-5),
    "algo.config.min_critic_learning_rate": (1e-4, 3e-5),
    "algo.config.max_critic_learning_rate": (1e-4, 3e-5),
    "algo.config.desired_kl": (0.01, 9e-4),
    "observation.groups.actor_obs.terms.obs5_base_lin_vel.": None,
    f"{TARGETS}obs0b_dense_root_pos.": None,
    f"{TARGETS}obs0c_dense_root_ori.": None,
    f"{TARGETS}obs1_sparse_poses.": None,
    f"{TARGETS}obs4_pose_validity.": None,
    "randomization.setup_terms.odometry_corruption.": None,
    "randomization.reset_terms.odometry_corruption.": None,
    "randomization.step_terms.odometry_corruption.": None,
}


def _flat(value: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for key, item in value.items():
            out.update(_flat(item, f"{prefix}.{key}" if prefix else str(key)))
        return out or {prefix: {}}
    return {prefix: json.loads(json.dumps(value, default=str))}


def _resolve(*args: str) -> Any:
    return parse_config(get_annotated_experiment_config, args=list(args))


@pytest.fixture(scope="module")
def stages() -> tuple[Any, Any]:
    return _resolve("exp:holosoma-global"), _resolve("exp:holosoma-global-superodom")


def test_stage1_is_the_final_stage_recipe(stages: tuple[Any, Any]) -> None:
    leaves = _flat(stages[0].to_serializable_dict())
    assert leaves["reward.terms.motion_anchored_body_pos.params.sigma"] == 0.05
    assert leaves[f"{MOTION}.time_warp_range"] == [1.0, 1.35]
    assert leaves[f"{MOTION}.oversample_spec"] == ""
    assert leaves["algo.config.num_learning_iterations"] == 35000
    assert leaves["termination.terms.bad_tracking.params.threshold"] == 0.5
    assert {k.split(".")[2] for k in leaves if k.startswith("termination.terms.")} == {"bad_tracking", "motion_end"}
    assert leaves["action.terms.joint_control.controller.control_mode"] == "explicit_torque"
    assert leaves["algo.config.transformer.pose_validity_input"] is False


def test_stage2_changes_only_its_listed_leaves(stages: tuple[Any, Any]) -> None:
    a = _flat(stages[0].to_serializable_dict())
    b = _flat(stages[1].to_serializable_dict())
    differences = {k: (a.get(k), b.get(k)) for k in set(a) | set(b) if a.get(k) != b.get(k)}
    unexpected = []
    for key, values in sorted(differences.items()):
        match = [p for p in STAGE2_CHANGES if key == p or (p.endswith(".") and key.startswith(p))]
        if not match:
            unexpected.append((key, values))
        elif (expected := STAGE2_CHANGES[match[0]]) is not None:
            assert list(values) == list(expected), key
    assert not unexpected, unexpected
    assert b[f"{TARGETS}obs4_pose_validity.func"].endswith(":pose_validity")
    assert b["randomization.setup_terms.odometry_corruption.params.crossfade.iterations"] == 500


def _modules(config: Any, obs_dim: int, critic_dim: int) -> dict[str, Any]:
    layers = config.module_dict.actor.layer_config
    network = HolosomaGlobalActor(obs_dim, 29, config.transformer, list(layers.hidden_dims), layers.activation)
    actor = HolosomaGlobalPPOActor(network, 29, init_noise_std=config.init_noise_std)
    critic_layers = config.module_dict.critic.layer_config
    critic = TrackerCritic(HolosomaGlobalCritic(critic_dim, list(critic_layers.hidden_dims), critic_layers.activation))
    categorical = network.layout.mode_select_dim + network.layout.pose_validity_dim
    return {
        "actor": actor,
        "critic": critic,
        "actor_norm": PassthroughTailNormalization(obs_dim, "cpu", categorical),
        "critic_norm": EmpiricalNormalization(shape=critic_dim, device="cpu"),
    }


def test_stage2_warm_starts_from_an_expanded_stage1_checkpoint(stages: tuple[Any, Any], tmp_path: Path) -> None:
    torch.manual_seed(0)
    config1, config2 = stages[0].algo.config, stages[1].algo.config
    critic_dim = 640
    one = _modules(config1, 1501, critic_dim)
    with torch.no_grad():  # a trained-looking stage-1 actor and normalizer statistics
        for parameter in one["actor"].parameters():
            parameter.add_(0.02 * torch.randn_like(parameter))
        for _ in range(3):
            one["actor_norm"](torch.randn(256, 1501) * 3 + 1)
            one["critic_norm"](torch.randn(256, critic_dim))
    adam = torch.optim.Adam(one["actor"].parameters(), lr=1e-4)
    stage1 = {
        "actor_model_state_dict": one["actor"].state_dict(),
        "critic_model_state_dict": one["critic"].state_dict(),
        "actor_optimizer_state_dict": adam.state_dict(),
        "critic_optimizer_state_dict": torch.optim.Adam(one["critic"].parameters()).state_dict(),
        "actor_obs_normalizer_state_dict": one["actor_norm"].state_dict(),
        "critic_obs_normalizer_state_dict": one["critic_norm"].state_dict(),
        "iter": 12345,
        "infos": None,
    }
    path = tmp_path / "stage2_init.pt"
    torch.save(expand_pose_validity(stage1), path)
    with pytest.raises(ValueError, match="already has a pose-validity input"):
        expand_pose_validity(torch.load(path, weights_only=False))

    two = _modules(config2, 1502, critic_dim)
    ppo = object.__new__(GlobalPPO)  # the real GlobalPPO.load on the stage-2 modules, without an environment
    ppo.config = dataclasses.replace(config2, checkpoint_load_mode="warm_start", load_optimizer=False)
    ppo.device = "cpu"
    ppo.actor, ppo.critic = two["actor"], two["critic"]
    ppo.actor_obs_normalizer, ppo.critic_obs_normalizer = two["actor_norm"], two["critic_norm"]
    ppo.empirical_normalization = True
    ppo.actor_optimizer = torch.optim.Adam(two["actor"].parameters(), lr=config2.actor_learning_rate)
    ppo.critic_optimizer = torch.optim.Adam(two["critic"].parameters(), lr=config2.critic_learning_rate)
    ppo.actor_learning_rate, ppo.critic_learning_rate = config2.actor_learning_rate, config2.critic_learning_rate
    GlobalPPO.load(ppo, str(path))
    assert ppo.current_learning_iteration == 0

    obs = torch.randn(64, 1502) * 2
    obs[:, 1499:1501] = torch.nn.functional.one_hot(torch.randint(0, 2, (64,)), 2).float()
    with torch.no_grad():
        reference = one["actor"].actor_module(one["actor_norm"](obs[:, :1501], update=False))
        for validity in (0.0, 1.0):
            obs[:, 1501] = validity
            normalized = two["actor_norm"](obs, update=False)
            assert torch.equal(normalized[:, :1501], one["actor_norm"](obs[:, :1501], update=False))
            assert torch.equal(normalized[:, 1501], obs[:, 1501])
            assert torch.equal(two["actor"].actor_module(normalized), reference)
    for name, tensor in one["critic"].state_dict().items():
        assert torch.equal(two["critic"].state_dict()[name], tensor), name
    assert torch.equal(two["actor"].std, one["actor"].std)
