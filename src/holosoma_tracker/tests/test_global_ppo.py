"""``GlobalPPO`` checkpoint loading (``checkpoint_load_mode``: resume or warm start), its loss and its saved config."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
from torch import nn

from holosoma.agents.ppo.ppo import EmpiricalNormalization
from holosoma.config_types.algo import ModuleConfig, PPOModuleDictConfig
from holosoma_tracker.agents.config import GlobalPPOAlgoConfig, GlobalPPOConfig
from holosoma_tracker.agents.global_ppo import GlobalPPO

CONFIGURED_LR = 2e-5
CHECKPOINT_LR = 7e-4


def _ppo(load_mode: str, load_optimizer: bool) -> Any:
    """A GlobalPPO instance with just the state ``load`` touches (no environment)."""
    agent: Any = GlobalPPO.__new__(GlobalPPO)
    agent.config = GlobalPPOConfig(
        module_dict=PPOModuleDictConfig(
            actor=ModuleConfig(type="HolosomaGlobal"), critic=ModuleConfig(type="HolosomaGlobalCritic")
        ),
        checkpoint_load_mode=load_mode,  # type: ignore[arg-type]
        load_optimizer=load_optimizer,
    )
    agent.device = "cpu"
    agent.actor = nn.Linear(3, 2)
    agent.critic = nn.Linear(3, 1)
    agent.empirical_normalization = True
    agent.actor_obs_normalizer = EmpiricalNormalization(shape=3, device="cpu")
    agent.critic_obs_normalizer = EmpiricalNormalization(shape=3, device="cpu")
    agent.actor_learning_rate = CONFIGURED_LR
    agent.critic_learning_rate = CONFIGURED_LR
    agent.actor_optimizer = torch.optim.Adam(agent.actor.parameters(), lr=CONFIGURED_LR)
    agent.critic_optimizer = torch.optim.Adam(agent.critic.parameters(), lr=CONFIGURED_LR)
    agent.current_learning_iteration = 0
    agent.restored_env_state = None
    agent._restore_env_state = lambda state: setattr(agent, "restored_env_state", state)
    return agent


def _checkpoint(tmp_path: Path) -> tuple[Path, Any]:
    source = _ppo("resume", load_optimizer=True)
    for param in [*source.actor.parameters(), *source.critic.parameters()]:
        nn.init.normal_(param)
    for optimizer, model in ((source.actor_optimizer, source.actor), (source.critic_optimizer, source.critic)):
        model(torch.randn(4, 3)).sum().backward()
        optimizer.step()
        for group in optimizer.param_groups:
            group["lr"] = CHECKPOINT_LR
    path = tmp_path / "model_02500.pt"
    torch.save(
        {
            "actor_model_state_dict": source.actor.state_dict(),
            "critic_model_state_dict": source.critic.state_dict(),
            "actor_obs_normalizer_state_dict": source.actor_obs_normalizer.state_dict(),
            "critic_obs_normalizer_state_dict": source.critic_obs_normalizer.state_dict(),
            "actor_optimizer_state_dict": source.actor_optimizer.state_dict(),
            "critic_optimizer_state_dict": source.critic_optimizer.state_dict(),
            "iter": 2500,
            "env_state": {"sampler": 1},
        },
        path,
    )
    return path, source


def test_resume_restores_progress(tmp_path: Path) -> None:
    path, _ = _checkpoint(tmp_path)
    agent = _ppo("resume", load_optimizer=True)
    GlobalPPO.load(agent, str(path))
    assert agent.current_learning_iteration == 2500
    assert agent.actor_learning_rate == pytest.approx(CHECKPOINT_LR)
    assert agent.restored_env_state == {"sampler": 1}


@pytest.mark.parametrize("load_optimizer", [True, False])
def test_warm_start_starts_a_new_run(tmp_path: Path, load_optimizer: bool) -> None:
    path, source = _checkpoint(tmp_path)
    agent = _ppo("warm_start", load_optimizer=load_optimizer)
    GlobalPPO.load(agent, str(path))

    torch.testing.assert_close(agent.actor.weight, source.actor.weight)
    assert agent.current_learning_iteration == 0
    assert agent.restored_env_state is None
    assert agent.actor_learning_rate == CONFIGURED_LR
    assert all(group["lr"] == CONFIGURED_LR for group in agent.actor_optimizer.param_groups)
    has_moments = bool(agent.actor_optimizer.state)
    assert has_moments == load_optimizer


@pytest.mark.parametrize("pose_validity_input", [False, True], ids=["mocap", "super_odometry"])
def test_a_saved_run_reloads_its_transformer(tmp_path: Path, pose_validity_input: bool) -> None:
    """A checkpoint's saved config reloads as ``GlobalPPOConfig`` with its own ``TransformerConfig``, so the actor
    accepts the run's observation (1502-D with the pose-validity input)."""
    from dataclasses import replace

    from holosoma.utils.eval_utils import CheckpointConfig, load_saved_experiment_config
    from holosoma_tracker.config_values.experiment import holosoma_global
    from holosoma_tracker.networks.global_tracker import HolosomaGlobalActor, HolosomaGlobalObservationLayout

    algo = holosoma_global.algo
    assert isinstance(algo, GlobalPPOAlgoConfig)
    transformer = replace(algo.config.transformer, pose_validity_input=pose_validity_input)
    experiment = replace(holosoma_global, algo=replace(algo, config=replace(algo.config, transformer=transformer)))
    path = tmp_path / "model_00000.pt"
    torch.save({"experiment_config": experiment.to_serializable_dict()}, path)
    reloaded, _ = load_saved_experiment_config(CheckpointConfig(checkpoint=str(path)))

    config = reloaded.algo.config
    assert isinstance(config, GlobalPPOConfig)
    assert config.transformer == transformer
    assert config == experiment.algo.config
    obs_dim = HolosomaGlobalObservationLayout(pose_validity_dim=int(pose_validity_input)).obs_dim
    assert obs_dim == (1502 if pose_validity_input else 1501)
    actor = HolosomaGlobalActor(obs_dim, 29, config.transformer, [32])  # the actor's observation-dimension check
    assert actor.obs_dim == obs_dim
