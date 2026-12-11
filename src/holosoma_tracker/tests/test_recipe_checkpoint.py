"""Release checkpoints: a converted training checkpoint keeps the policy state and resumes in ``TrackerPPO``.

The released training checkpoint is converted as well when it is in ``fixtures/checkpoints/`` as
``holosoma_local.pt`` (never checked in).
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch

from holosoma.config_types.experiment import ExperimentConfig
from holosoma_tracker.agents.config import TrackerPPOConfig
from holosoma_tracker.agents.ppo import TrackerPPO
from holosoma_tracker.checkpoint import REQUIRED_KEYS, STATE_KEYS, convert_checkpoint
from holosoma_tracker.config_values.experiment import holosoma_local
from holosoma_tracker.envs.tracker_manager import TrackerManager
from holosoma_tracker.networks import local

CHECKPOINTS = Path(__file__).resolve().parent / "fixtures" / "checkpoints"
OBS_DIMS = {"actor_obs": 837, "actor_targets": 1430, "critic_obs": 425, "critic_history": 930}
CRITIC_DIM = OBS_DIMS["critic_obs"] + OBS_DIMS["critic_history"]


class _Env(TrackerManager):
    """The parts of the tracker environment ``TrackerPPO`` reads before it trains, without a simulator."""

    def __init__(self) -> None:
        self.num_envs = 4
        self.device = "cpu"
        self.observation_manager = cast(
            "Any", SimpleNamespace(cfg=holosoma_local.observation, get_obs_dims=OBS_DIMS.copy)
        )
        self.robot_config = holosoma_local.robot
        self.dim_actions = len(holosoma_local.robot.dof_names)
        self.training_config = cast("Any", SimpleNamespace(seed=0))
        self.resumed: list[int] = []
        self.restored: list[Any] = []

    def set_frame_order(self, frame_order: str) -> None:
        self.frame_order = frame_order

    def reset_all(self) -> dict[str, Any]:
        return {}

    def reset_envs_idx(self, *_args: Any, **_kwargs: Any) -> None:
        return None

    def compute_reset_observations(self, env_ids: Any = None) -> dict[str, Any]:
        return {}

    def resume_after_iteration(self, completed_iteration: int) -> None:
        self.resumed.append(completed_iteration)

    def load_checkpoint_state(self, state: dict[str, Any] | None) -> None:
        self.restored.append(state)

    def get_checkpoint_state(self) -> dict[str, Any]:
        return {}


def _ppo(log_dir: Path, experiment: ExperimentConfig = holosoma_local) -> tuple[TrackerPPO, _Env]:
    config = experiment.algo.config
    assert isinstance(config, TrackerPPOConfig)
    env = _Env()
    ppo = TrackerPPO(env, config, str(log_dir), device="cpu")
    ppo.setup()
    return ppo, env


def _train_one_minibatch(ppo: TrackerPPO, seed: int) -> None:
    generator = torch.Generator().manual_seed(seed)
    batch = 8
    actor_obs = 0.1 * torch.randn(batch, local.OBS_DIM, generator=generator)
    critic_obs = torch.randn(batch, CRITIC_DIM, generator=generator)
    ppo._eval_mode()
    with torch.no_grad():
        actions = ppo.actor.act({"actor_obs": actor_obs})
        log_prob = ppo.actor.get_actions_log_prob(actions).unsqueeze(1)
        mean, sigma = ppo.actor.action_mean.clone(), ppo.actor.action_std.clone()
        values = ppo.critic.evaluate({"critic_obs": ppo.critic_obs_normalizer(critic_obs, update=False)})
    minibatch = {
        "actor_obs": actor_obs,
        "critic_obs": critic_obs,
        "actions": actions,
        "rewards": torch.zeros(batch, 1),
        "dones": torch.zeros(batch, 1, dtype=torch.bool),
        "values": values,
        "returns": values + 0.1 * torch.randn(batch, 1, generator=generator),
        "advantages": torch.randn(batch, 1, generator=generator),
        "actions_log_prob": log_prob,
        "action_mean": mean,
        "action_sigma": sigma,
    }
    ppo._train_mode()
    ppo._update_minibatch(cast("Any", minibatch), {})
    ppo._raise_on_nonfinite()


def _training_checkpoint(ppo: TrackerPPO, iteration: int) -> dict[str, Any]:
    """What a training run saves, plus run-specific state a release must not carry."""
    return {
        "actor_model_state_dict": ppo.actor.state_dict(),
        "critic_model_state_dict": ppo.critic.state_dict(),
        "actor_optimizer_state_dict": ppo.actor_optimizer.state_dict(),
        "critic_optimizer_state_dict": ppo.critic_optimizer.state_dict(),
        "actor_obs_normalizer_state_dict": ppo.actor_obs_normalizer.state_dict(),
        "critic_obs_normalizer_state_dict": ppo.critic_obs_normalizer.state_dict(),
        "iter": iteration,
        "infos": {"note": "run"},
        "experiment_config": {"training": {"project": "a-private-project"}},
        "wandb_run_path": "entity/project/run",
        "env_state": {"sampler_counters": {"bins": torch.ones(3)}, "episode_statistics": {"mean": 1.0}},
    }


def _resume(
    converted: Path, tmp_path: Path, checkpoint: dict[str, Any], experiment: ExperimentConfig = holosoma_local
) -> TrackerPPO:
    ppo, env = _ppo(tmp_path / "resumed", experiment)
    ppo.load(str(converted))
    iteration = int(checkpoint["iter"])
    assert ppo.current_learning_iteration == iteration + 1
    assert env.resumed == [iteration]
    assert env.restored == []
    for name, value in checkpoint["actor_model_state_dict"].items():
        torch.testing.assert_close(ppo.actor.state_dict()[name], value, msg=name)
    torch.testing.assert_close(
        ppo.critic_obs_normalizer.running_var, checkpoint["critic_obs_normalizer_state_dict"]["running_var"]
    )
    moments = [state["exp_avg"] for state in ppo.actor_optimizer.state.values()]
    assert moments and all(bool(torch.isfinite(moment).all()) for moment in moments)
    before = [parameter.detach().clone() for parameter in ppo._trained_parameters]
    _train_one_minibatch(ppo, seed=1)
    assert any(not torch.equal(a, b) for a, b in zip(before, ppo._trained_parameters, strict=False))
    return ppo


def test_converted_checkpoint_keeps_the_policy_state_and_resumes(tmp_path: Path) -> None:
    trained, _ = _ppo(tmp_path / "trained")
    _train_one_minibatch(trained, seed=0)
    source = tmp_path / "model_00120.pt"
    checkpoint = _training_checkpoint(trained, 120)
    torch.save(checkpoint, source)

    report = convert_checkpoint(source, tmp_path / "release.pt")
    converted = torch.load(tmp_path / "release.pt", map_location="cpu", weights_only=True)
    assert set(converted) == {*STATE_KEYS, "iter", "infos", "experiment_config", "iteration"}
    assert report["dropped"] == ["env_state", "wandb_run_path"]
    assert report["dropped_env_state"] == ["episode_statistics", "sampler_counters"]
    assert converted["experiment_config"] == holosoma_local.to_serializable_dict()
    assert (converted["iter"], converted["iteration"], converted["infos"]) == (120, 120, None)
    _resume(tmp_path / "release.pt", tmp_path, checkpoint)


def test_conversion_refuses_a_checkpoint_of_other_networks(tmp_path: Path) -> None:
    trained, _ = _ppo(tmp_path / "trained")
    checkpoint = _training_checkpoint(trained, 3)
    checkpoint["actor_model_state_dict"] = {
        **checkpoint["actor_model_state_dict"],
        "actor_module.decoder_mlp.0.weight": torch.zeros(4, 4),
    }
    torch.save(checkpoint, tmp_path / "other.pt")
    with pytest.raises(RuntimeError, match="size mismatch"):
        convert_checkpoint(tmp_path / "other.pt", tmp_path / "release.pt")
    assert not (tmp_path / "release.pt").exists()
    del checkpoint["critic_obs_normalizer_state_dict"]
    torch.save(checkpoint, tmp_path / "partial.pt")
    with pytest.raises(ValueError, match="critic_obs_normalizer_state_dict"):
        convert_checkpoint(tmp_path / "partial.pt", tmp_path / "release.pt")
    assert "iter" in REQUIRED_KEYS


def test_released_training_checkpoint_converts_and_resumes(tmp_path: Path) -> None:
    name, experiment = "holosoma-local", holosoma_local
    source = CHECKPOINTS / f"{name.replace('-', '_')}.pt"
    if not source.is_file():
        pytest.skip(f"no released training checkpoint at {source}")
    report = convert_checkpoint(source, tmp_path / "release.pt", experiment=name)
    checkpoint = torch.load(source, map_location="cpu", weights_only=False)
    # A training checkpoint loses its environment state; an already converted release checkpoint has none to lose.
    assert report["dropped_env_state"] == sorted(checkpoint.get("env_state") or {})
    converted = torch.load(tmp_path / "release.pt", map_location="cpu", weights_only=True)
    assert "env_state" not in converted
    assert converted["experiment_config"] == experiment.to_serializable_dict()
    _resume(tmp_path / "release.pt", tmp_path, checkpoint, experiment)
