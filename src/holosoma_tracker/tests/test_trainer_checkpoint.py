"""A released training checkpoint converts into the file the trainer loads, and ``TrackerPPO.load`` /
``GlobalPPO.load`` restore its weights and normalizer statistics."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from _helpers import bare_global_ppo
from torch import nn

from holosoma.agents.modules.normalization import EmpiricalNormalization
from holosoma_tracker import trainer_checkpoint
from holosoma_tracker.agents.config import TrackerPPOConfig
from holosoma_tracker.agents.global_ppo import GlobalPPO
from holosoma_tracker.agents.modules import PassThroughNormalizer, RunningMeanStd
from holosoma_tracker.agents.ppo import TrackerPPO
from holosoma_tracker.config_values import experiment as presets


def _release(
    path: Path,
    experiment: str,
    critic_normalizer: dict[str, torch.Tensor],
    config: dict[str, Any] | None = None,
    **parts: Any,
) -> dict[str, Any]:
    """A released checkpoint as the release ships it: plain tensors and a plain config (``config`` adds to it)."""
    preset = getattr(presets, trainer_checkpoint.PRESETS[experiment])
    released = {
        "actor_model_state_dict": nn.Linear(4, 2).state_dict(),
        "critic_model_state_dict": nn.Linear(3, 1).state_dict(),
        "critic_obs_normalizer_state_dict": critic_normalizer,
        "experiment_config": {"experiment": experiment, "dof_names": list(preset.robot.dof_names), **(config or {})},
        **parts,
    }
    torch.save(released, path)
    return released


def _convert(tmp_path: Path) -> Path:
    trainer_checkpoint.main([str(tmp_path / "release.pt"), str(tmp_path / "trainer.pt")])
    return tmp_path / "trainer.pt"


def _same(module: nn.Module, state: dict[str, torch.Tensor]) -> None:
    for name, value in state.items():
        torch.testing.assert_close(module.state_dict()[name], value, msg=name)


def test_a_local_checkpoint_loads_in_tracker_ppo(tmp_path: Path) -> None:
    stats = {"running_mean": torch.randn(3), "running_var": torch.rand(3) + 0.5}
    released = _release(tmp_path / "release.pt", "exp:holosoma-local", stats, actor_obs_normalizer_state_dict={})
    config = presets.holosoma_local.algo.config
    assert isinstance(config, TrackerPPOConfig)
    ppo: Any = object.__new__(TrackerPPO)
    ppo.config = replace(config, load_optimizer=False)
    ppo.device = "cpu"
    ppo.actor, ppo.critic = nn.Linear(4, 2), nn.Linear(3, 1)
    ppo.actor_obs_normalizer, ppo.critic_obs_normalizer = PassThroughNormalizer(), RunningMeanStd(3)
    ppo.empirical_normalization = True
    ppo._trained_parameters = list(ppo.actor.parameters())
    ppo.actor_optimizer = torch.optim.Adam(ppo._trained_parameters)
    resumed: list[int] = []
    ppo.env = SimpleNamespace(resume_after_iteration=resumed.append)

    TrackerPPO.load(ppo, str(_convert(tmp_path)))

    _same(ppo.actor, released["actor_model_state_dict"])
    _same(ppo.critic, released["critic_model_state_dict"])
    _same(ppo.critic_obs_normalizer, stats)
    assert float(ppo.critic_obs_normalizer.count) == trainer_checkpoint.NORMALIZER_COUNT
    assert (resumed, ppo.current_learning_iteration) == ([0], 1)
    saved = torch.load(tmp_path / "trainer.pt", weights_only=True)["experiment_config"]
    assert saved == presets.holosoma_local.to_serializable_dict()


@pytest.mark.parametrize("experiment", ["exp:holosoma-global", "exp:holosoma-global-superodom"])
def test_a_global_checkpoint_loads_in_global_ppo(tmp_path: Path, experiment: str) -> None:
    def stats(width: int) -> dict[str, torch.Tensor]:
        var = torch.rand(1, width) + 0.5
        return {"_mean": torch.randn(1, width), "_var": var, "_std": var.sqrt()}

    actor_stats, critic_stats = stats(4), stats(3)
    released = _release(
        tmp_path / "release.pt",
        experiment,
        critic_stats,
        actor_obs_normalizer_state_dict=actor_stats,
        config={"actor_obs_raw_tail": 2},
    )
    preset = getattr(presets, trainer_checkpoint.PRESETS[experiment])
    modules = {
        "actor": nn.Linear(4, 2),
        "critic": nn.Linear(3, 1),
        "actor_norm": EmpiricalNormalization(shape=4, device="cpu", passthrough_tail=2),
        "critic_norm": EmpiricalNormalization(shape=3, device="cpu"),
    }
    ppo = bare_global_ppo(replace(preset.algo.config, load_optimizer=False), modules)

    GlobalPPO.load(ppo, str(_convert(tmp_path)))

    _same(ppo.actor, released["actor_model_state_dict"])
    _same(ppo.critic, released["critic_model_state_dict"])
    _same(ppo.actor_obs_normalizer, actor_stats)
    _same(ppo.critic_obs_normalizer, critic_stats)
    for normalizer in (ppo.actor_obs_normalizer, ppo.critic_obs_normalizer):
        assert int(normalizer.count) == trainer_checkpoint.NORMALIZER_COUNT
    assert ppo.actor_obs_normalizer._keep_raw.tolist() == [[False, False, True, True]]
    assert ppo.current_learning_iteration == 0


@pytest.mark.parametrize(
    ("experiment", "reverse_joints", "match"),
    [("exp:holosoma-local", True, "joint order"), ("exp:other", False, "unknown experiment")],
    ids=["another_joint_order", "unknown_experiment"],
)
def test_mismatched_checkpoints_are_refused(experiment: str, reverse_joints: bool, match: str) -> None:
    dof_names = list(presets.holosoma_local.robot.dof_names)
    config = {"experiment": experiment, "dof_names": dof_names[::-1] if reverse_joints else dof_names}
    with pytest.raises(ValueError, match=match):
        trainer_checkpoint.to_trainer_checkpoint({"experiment_config": config})
