"""``exp:holosoma-local-fastsac``: the PPO recipe with the FastSAC learner, and the pieces of that learner.

``fixtures/holosoma_local_fastsac_reference_learner.json`` is the resolved learner config of the reference FastSAC
run, translated to release names: ``learner`` holds the fields the release keeps, ``built_in`` the switches of
features ``TrackerFastSAC`` always runs, and ``dropped`` the fields of features that were off in the run.
"""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
from tensordict import TensorDict

from holosoma.agents.fast_sac.fast_sac import Actor
from holosoma.agents.fast_sac.fast_sac_agent import FastSACAgent
from holosoma.agents.fast_sac.fast_sac_utils import SimpleReplayBuffer
from holosoma.config_values.experiment import get_annotated_experiment_config
from holosoma.utils.config_registry import parse_config
from holosoma.utils.robot_properties import resolve_dof_properties
from holosoma_inference.tracking.contract import parse_tracker_contract
from holosoma_tracker.agents.config import TrackerFastSACAlgoConfig, TrackerFastSACConfig
from holosoma_tracker.agents.fast_sac import (
    ClippedNormalization,
    HeldNoise,
    ReturnScale,
    TrackerFastSAC,
    tanh_bound,
    warmup_cosine,
)
from holosoma_tracker.agents.replay import CompactReplayBuffer, constant_actor_columns
from holosoma_tracker.config_values.experiment import holosoma_local, holosoma_local_fastsac
from holosoma_tracker.config_values.recipe import RESERVED_TARGET_DIMS, RESERVED_TARGET_NOISE, holosoma_local_action
from holosoma_tracker.envs.tracker_manager import TrackerManager
from holosoma_tracker.export import configured_action_scales, export_tracker_onnx
from holosoma_tracker.networks import local

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "holosoma_local_fastsac_reference_learner.json"
ROBOT = holosoma_local.robot
ACTION = holosoma_local_action
_CONTROLLER = ACTION.terms["joint_control"].controller
assert _CONTROLLER is not None
_PROPERTIES = resolve_dof_properties(ROBOT)
DOF_POS_LIMITS = torch.tensor([_PROPERTIES.position[name] for name in ROBOT.dof_names])
DEFAULTS = list(ROBOT.default_dof_positions().values())
EFFORTS = [_PROPERTIES.effort[name] for name in ROBOT.dof_names]
STIFFNESS = _CONTROLLER.resolve_gains(ROBOT)[0]
assert holosoma_local.observation is not None
OBSERVATION = holosoma_local.observation


def _tanh_bound(scales: torch.Tensor, leg_torque_headroom: bool) -> torch.Tensor:
    return tanh_bound(ROBOT.dof_names, DOF_POS_LIMITS, DEFAULTS, scales, EFFORTS, STIFFNESS, leg_torque_headroom)


def _config() -> TrackerFastSACConfig:
    config = holosoma_local_fastsac.algo.config
    assert isinstance(config, TrackerFastSACConfig)
    return config


def _differences(left: Any, right: Any, path: str = "") -> list[str]:
    if isinstance(left, dict) and isinstance(right, dict):
        found: list[str] = []
        for key in sorted(set(left) | set(right)):
            child = f"{path}.{key}" if path else key
            found.extend([child] if key not in left or key not in right else _differences(left[key], right[key], child))
        return found
    return [] if left == right else [path]


# --------------------------------------------------------------------------------------------------------- presets


def test_preset_is_the_ppo_recipe_with_the_fast_sac_learner() -> None:
    differences = _differences(holosoma_local_fastsac.to_serializable_dict(), holosoma_local.to_serializable_dict())
    assert differences
    assert all(path.startswith("algo.") for path in differences if path not in ("training.name", "training.num_envs"))
    assert holosoma_local_fastsac.training.num_envs == 512


def test_learner_is_the_reference_run_learner() -> None:
    reference = json.loads(FIXTURE.read_text(encoding="utf-8"))
    config = dataclasses.asdict(_config())
    differences = sorted(
        name
        for name, value in reference["learner"].items()
        if (list(config[name]) if isinstance(config[name], tuple) else config[name]) != value
    )
    # The preset stops at 100,000 iterations of the reference learner's 120,000-iteration learning-rate schedule.
    assert differences == ["num_learning_iterations"]
    assert config["num_learning_iterations"] == 100000
    assert config["lr_schedule_iterations"] == reference["learner"]["num_learning_iterations"] == 120000
    assert config["compile_mode"] is None, "the reference learner compiles in the default mode, without CUDA graphs"
    assert all(value in (True, "warmup_cosine") for value in reference["built_in"].values())
    assert reference["dropped"] == {
        "actor_mean_hinge_lambda": 0.0,
        "actor_mean_hinge_threshold": 2.0,
        "actor_mean_hinge_threshold_mode": "global",
        "actor_trunk": "mlp",
        "actor_use_layer_norm": config["use_layer_norm"],
        "adam_beta2": 0.95,  # the core's AdamW betas
        "critic_weight_decay": None,
        "memory_diagnostics_interval": 0,
    }


def test_cli_resolves_the_preset_with_its_typed_configs() -> None:
    parsed = parse_config(
        get_annotated_experiment_config, args=["exp:holosoma-local-fastsac", "--training.num_envs=32768"]
    )
    assert isinstance(parsed.algo, TrackerFastSACAlgoConfig)
    assert isinstance(parsed.algo.config, TrackerFastSACConfig)
    assert parsed.training.num_envs == 32768
    expected = dataclasses.replace(
        holosoma_local_fastsac, training=dataclasses.replace(holosoma_local_fastsac.training, num_envs=32768)
    )
    assert parsed.to_serializable_dict() == expected.to_serializable_dict()


# ---------------------------------------------------------------------------------------------- learner pieces

# Actor output at tanh = 1 of the reference learner, by joint.
REFERENCE_TANH_BOUND = {
    "hip_pitch": 13.1022,
    "waist_yaw": 4.7813,
    "hip_roll": 12.4614,
    "waist_roll": 1.6938,
    "hip_yaw": 9.0363,
    "waist_pitch": 1.6938,
    "knee": 10.3047,
    "shoulder_pitch": 7.4997,
    "ankle_pitch": 6.8879,
    "shoulder_roll": 4.6776,
    "ankle_roll": 0.8528,
    "shoulder_yaw": 5.9693,
    "elbow": 3.7558,
    "wrist_roll": 4.4969,
    "wrist_pitch": 5.5608,
    "wrist_yaw": 5.5608,
}


def _joint(name: str) -> str:
    return name.removeprefix("left_").removeprefix("right_").removesuffix("_joint")


def test_tanh_bound_reaches_the_furthest_limit_through_the_per_joint_scales() -> None:
    scales = torch.tensor(configured_action_scales(ROBOT, ACTION))
    bound = _tanh_bound(scales, leg_torque_headroom=True)
    expected = torch.tensor([REFERENCE_TANH_BOUND[_joint(name)] for name in ROBOT.dof_names])
    torch.testing.assert_close(bound, expected, rtol=0, atol=6e-4)
    plain = _tanh_bound(scales, leg_torque_headroom=False)
    default = torch.tensor(DEFAULTS)
    lower, upper = DOF_POS_LIMITS[:, 0], DOF_POS_LIMITS[:, 1]
    reach = plain * scales
    torch.testing.assert_close(reach, torch.maximum(default - lower, upper - default))
    legs = torch.tensor(
        [_joint(name) in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch") for name in ROBOT.dof_names]
    )
    assert bool((bound[legs] > plain[legs]).all()) and torch.equal(bound[~legs], plain[~legs])
    with pytest.raises(ValueError, match="positive action scales"):
        _tanh_bound(torch.zeros(len(ROBOT.dof_names)), leg_torque_headroom=True)


def test_learning_rate_warms_up_then_follows_a_cosine() -> None:
    assert warmup_cosine(0, 1000, 110000, 0.5) == 0.0
    assert warmup_cosine(500, 1000, 110000, 0.5) == 0.5
    assert warmup_cosine(1000, 1000, 110000, 0.5) == 1.0
    assert warmup_cosine(55500, 1000, 110000, 0.5) == pytest.approx(0.75)
    assert warmup_cosine(110000, 1000, 110000, 0.5) == 0.5
    assert warmup_cosine(200000, 1000, 110000, 0.5) == 0.5
    assert warmup_cosine(1001, 1000, 110000, 0.5) == pytest.approx(0.5 + 0.25 * (1 + math.cos(math.pi / 109000)))


def test_learning_rate_follows_the_schedule_horizon_not_the_run_length() -> None:
    long_run = _step_stub(0)
    for step in (1001, 30000, 99999):
        short = dataclasses.replace(_config(), lr_schedule_iterations=None)
        for config, horizon in ((_config(), 120000), (short, 100000)):
            long_run.config, long_run.global_step = config, step
            TrackerFastSAC._after_env_step(long_run, torch.ones(2), torch.zeros(2))
            expected = config.actor_learning_rate * warmup_cosine(step, 1000, horizon, 0.5)
            assert long_run.actor_optimizer.param_groups[0]["lr"] == pytest.approx(expected, rel=1e-12)


def test_held_noise_keeps_a_draw_for_its_hold_and_redraws_ended_episodes() -> None:
    torch.manual_seed(0)
    noise = HeldNoise(256, 3, mu=2.0, max_steps=4, device="cpu")
    assert int(noise.steps_left.min()) >= 1 and int(noise.steps_left.max()) <= 4
    previous, held = noise.noise.clone(), torch.zeros(256, dtype=torch.long)
    for _ in range(40):
        current = noise.step().clone()
        changed = (current != previous).any(-1)
        held = torch.where(changed, torch.zeros_like(held), held + 1)
        assert int(held.max()) < 4
        previous = current
    ended = torch.zeros(256, dtype=torch.bool)
    ended[:7] = True
    before = noise.noise.clone()
    noise.redraw(ended)
    assert bool((noise.noise[:7] != before[:7]).all()) and torch.equal(noise.noise[7:], before[7:])
    every_step = HeldNoise(8, 2, mu=2.0, max_steps=1, device="cpu")
    first = every_step.step().clone()
    assert bool((every_step.step() != first).all())
    # P(N = k) is proportional to k^-mu.
    torch.manual_seed(1)
    holds = HeldNoise(1, 1, mu=2.0, max_steps=4, device="cpu")._holds(200000).float()
    weights = torch.tensor([1.0, 1 / 4, 1 / 9, 1 / 16])
    observed = torch.stack([(holds == k).float().mean() for k in range(1, 5)])
    torch.testing.assert_close(observed, weights / weights.sum(), rtol=0, atol=5e-3)


def test_return_scale_is_the_inverse_rms_of_the_running_discounted_return() -> None:
    torch.manual_seed(0)
    scale = ReturnScale(4, gamma=0.9, eps=1e-4, device="cpu")
    returns, squares = np.zeros(4), []
    for step in range(30):
        rewards = torch.rand(4)
        dones = torch.tensor([step % 7 == 6, False, step % 5 == 4, False])
        scale.update(rewards, dones)
        returns = returns * 0.9 + rewards.numpy()
        squares.extend((returns**2).tolist())
        returns = returns * (1.0 - dones.numpy())
    rms = math.sqrt(sum(squares) / len(squares))
    assert int(scale.count) == len(squares)
    assert float(scale.scale) == pytest.approx(1.0 / (rms + 1e-4), rel=1e-5)
    assert "returns" not in scale.state_dict()


def test_clipped_normalization_clips_its_output_not_its_statistics() -> None:
    normalizer = ClippedNormalization(2, "cpu", clip=1.0)
    normalizer.train()
    batch = torch.tensor([[0.0, 0.0], [0.0, 10.0], [0.0, 20.0], [100.0, 30.0]])
    out = normalizer(batch)
    assert float(out.abs().max()) == 1.0
    torch.testing.assert_close(normalizer.mean, batch.mean(0))
    assert set(normalizer.state_dict()) == {"_mean", "_var", "_std", "count"}


def _step_stub(steps: int) -> Any:
    calls: list[int] = []
    parameter = torch.nn.Parameter(torch.zeros(1))
    stub: Any = SimpleNamespace(
        _training=True,
        config=_config(),
        global_step=0,
        return_scale=ReturnScale(2, 0.99, 1e-4, "cpu"),
        held_noise=HeldNoise(2, 1, 2.0, 16, "cpu"),
        actor_optimizer=torch.optim.AdamW([parameter]),
        q_optimizer=torch.optim.AdamW([parameter]),
        alpha_optimizer=torch.optim.AdamW([parameter]),
        unwrapped_env=SimpleNamespace(end_learning_iteration=calls.append),
        calls=calls,
    )
    for step in range(steps):
        stub.global_step = step
        TrackerFastSAC._after_env_step(stub, torch.ones(2), torch.zeros(2))
    return stub


def test_sampler_runs_every_24_env_steps_and_learning_rates_follow_the_global_step() -> None:
    stub = _step_stub(73)
    assert stub.calls == [0, 1, 2]
    factor = warmup_cosine(72, 1000, 120000, 0.5)
    assert stub.actor_optimizer.param_groups[0]["lr"] == pytest.approx(_config().actor_learning_rate * factor)
    assert stub.q_optimizer.param_groups[0]["lr"] == pytest.approx(_config().critic_learning_rate * factor)
    assert int(stub.return_scale.count) == 73 * 2
    stub._training = False
    TrackerFastSAC._after_env_step(stub, torch.ones(2), torch.zeros(2))
    assert int(stub.return_scale.count) == 73 * 2


def test_exploration_uses_the_held_noise_and_evaluation_the_mean() -> None:
    torch.manual_seed(0)
    indices = {"obs": {"start": 0, "end": 5, "size": 5}}
    actor = Actor(
        indices, ["obs"], n_act=3, num_envs=2, hidden_dim=16, log_std_max=0.0, log_std_min=-5.0, device="cpu",
        action_scale=torch.tensor([2.0, 3.0, 4.0]),
    )  # fmt: skip
    torch.nn.init.normal_(actor.fc_mu[0].weight)
    stub: Any = SimpleNamespace(actor=actor, held_noise=HeldNoise(2, 3, 2.0, 16, "cpu"))
    obs = torch.randn(2, 5)
    action, mean, log_std = actor(obs)
    torch.testing.assert_close(TrackerFastSAC._explore(stub, obs, True), action)
    explored = TrackerFastSAC._explore(stub, obs, False)
    held = stub.held_noise.noise
    torch.testing.assert_close(explored, torch.tanh(mean + log_std.exp() * held) * actor.action_scale)


def test_export_bakes_in_the_normalizer_and_carries_the_tracker_contract(tmp_path: Path) -> None:
    torch.manual_seed(0)
    indices = {"actor_obs": {"start": 0, "end": local.OBS_DIM, "size": local.OBS_DIM}}
    bound = _tanh_bound(torch.tensor(configured_action_scales(ROBOT, ACTION)), leg_torque_headroom=True)
    actor = Actor(
        indices, ["actor_obs"], n_act=29, num_envs=1, hidden_dim=64, log_std_max=0.0, log_std_min=-5.0,
        use_layer_norm=False, device="cpu", action_scale=bound,
    )  # fmt: skip
    torch.nn.init.normal_(actor.fc_mu[0].weight, std=0.1)
    normalizer = ClippedNormalization(local.OBS_DIM, "cpu", clip=10.0)
    normalizer.train()
    normalizer(torch.randn(64, local.OBS_DIM) * 3.0 + 1.0)
    actor.eval()
    normalizer.eval()
    env = SimpleNamespace(
        robot_config=ROBOT,
        action_scales=torch.tensor(configured_action_scales(ROBOT, ACTION)),
        action_manager=SimpleNamespace(cfg=ACTION),
        observation_manager=SimpleNamespace(cfg=OBSERVATION),
    )
    stub: Any = SimpleNamespace(
        actor=actor, obs_normalizer=normalizer, obs_normalization=True, config=_config(), unwrapped_env=env
    )
    metadata = TrackerFastSAC._export_metadata(stub)
    path = tmp_path / "fastsac.onnx"
    export_tracker_onnx(
        vars(FastSACAgent)["actor_onnx_wrapper"].fget(stub),
        path,
        metadata,
        observation_dim=local.OBS_DIM,
        action_dim=29,
    )
    parse_tracker_contract(
        {entry.key: entry.value for entry in onnx.load(str(path)).metadata_props},
        observation_dim=local.OBS_DIM,
        action_dim=29,
    )
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    for _ in range(4):  # the tracker contract's input is one observation
        obs = torch.randn(1, local.OBS_DIM) * 5.0
        (onnx_actions,) = session.run(None, {"obs": obs.numpy()})
        expected = actor(normalizer(obs, update=False))[0].detach().numpy()
        np.testing.assert_allclose(onnx_actions, expected, rtol=1e-5, atol=1e-5)


def test_tracker_manager_stores_terminal_observations_of_timeouts_once_enabled() -> None:
    stored: list[tuple[list[int], Any]] = []
    terminal = {"actor_obs": torch.ones(1, 2)}
    env: Any = TrackerManager.__new__(TrackerManager)
    env.time_out_buf = torch.tensor([False, True, False])
    env.termination_manager = SimpleNamespace(terminated=torch.zeros(3, dtype=torch.bool))
    env.observation_manager = SimpleNamespace(new_frame=lambda: None, step_terminal=lambda _ids: terminal)
    env.motion_command = lambda: SimpleNamespace(record_terminations=lambda _terminated: None)
    env._pre_compute_observations_callback = env._compute_reward = env._update_log_dict = lambda: None
    env._store_final_observations = lambda ids, obs: stored.append((ids.tolist(), obs))
    TrackerManager._evaluate_frame(env, torch.tensor([1]))
    assert stored == []
    env.enable_terminal_observations()
    TrackerManager._evaluate_frame(env, torch.tensor([1]))
    assert stored == [([1], terminal)]


# ------------------------------------------------------------------------------------------------- replay buffer


class _Observations:
    """The holosoma-local actor observation config with the per-frame term widths of its manager."""

    WIDTHS = {
        "obs0_projected_gravity": 3,
        "obs1_base_ang_vel": 3,
        "obs2_dof_pos": 29,
        "obs3_dof_vel": 29,
        "obs4_actions": 29,
        "obs05_motion_joint_pos_future": 145,
        "obs06_motion_joint_vel_future": 145,
        "obs07_motion_future_ref_ori_b": 30,
        **RESERVED_TARGET_DIMS,
        "obs15_encoder_index": 3,
    }
    cfg = OBSERVATION

    def term_shape(self, group: str, name: str) -> tuple[int]:
        return (self.WIDTHS[name],)


def test_reserved_actor_inputs_are_the_constant_columns() -> None:
    columns, values, noise = constant_actor_columns(_Observations(), ["actor_obs", "actor_targets"])
    assert columns.numel() == 1110 and int(columns[-1]) == local.OBS_DIM - 1
    assert int(columns[0]) == local.PROPRIO_IN_DIM + local.REFERENCE_DIM
    assert values[-3:].tolist() == [1.0, 0.0, 0.0] and not bool(values[:-3].any())
    noisy = sum(RESERVED_TARGET_DIMS[name] for name in RESERVED_TARGET_NOISE)
    assert int((noise == 0.05).sum()) == noisy and int((noise == 0.0).sum()) == 1110 - noisy


N_ENV, N_OBS, N_CRITIC, N_ACT = 3, 7, 4, 2
CONSTANT_COLUMNS, CONSTANT_VALUES, CONSTANT_NOISE = (
    torch.tensor([5, 6]),
    torch.tensor([0.0, 1.0]),
    torch.tensor([0.05, 0.0]),
)


def _buffers(size: int, n_steps: int) -> tuple[CompactReplayBuffer, SimpleReplayBuffer]:
    compact = CompactReplayBuffer(
        N_ENV, size, N_OBS, N_ACT, N_CRITIC,
        constant_columns=CONSTANT_COLUMNS, constant_values=CONSTANT_VALUES, constant_noise=CONSTANT_NOISE,
        n_steps=n_steps, gamma=0.9, dtype=torch.float32, device="cpu",
    )  # fmt: skip
    return compact, SimpleReplayBuffer(N_ENV, size, N_OBS, N_ACT, N_CRITIC, n_steps=n_steps, gamma=0.9, device="cpu")


def _observation(ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Actor and critic observations whose first column is ``ids``; the constant columns hold value plus noise."""
    actor = torch.randn(ids.numel(), N_OBS)
    actor[:, 0] = ids
    actor[:, CONSTANT_COLUMNS] = CONSTANT_VALUES + (torch.rand(ids.numel(), 2) * 2 - 1) * CONSTANT_NOISE
    critic = torch.randn(ids.numel(), N_CRITIC)
    critic[:, 0] = ids
    return actor, critic


def _stream(steps: int, timeout_every: int | None, seed: int = 0) -> list[TensorDict]:
    """Transitions of a learner loop: the next observation is the following one, or a terminal one at a time-out."""
    generator = torch.Generator().manual_seed(seed)
    obs, critic = _observation(torch.arange(N_ENV, dtype=torch.float))
    transitions = []
    for step in range(steps):
        ids = torch.arange(N_ENV, dtype=torch.float) + N_ENV * (step + 1)
        next_obs, next_critic = _observation(ids)
        dones = torch.rand(N_ENV, generator=generator) < 0.1
        truncations = torch.zeros(N_ENV, dtype=torch.bool)
        if timeout_every is not None:
            truncations = (torch.arange(N_ENV) + step) % timeout_every == 0
        dones = dones | truncations
        final_obs, final_critic = _observation(-ids)
        true_next = torch.where(truncations[:, None], final_obs, next_obs)
        true_next_critic = torch.where(truncations[:, None], final_critic, next_critic)
        transitions.append(
            TensorDict(
                {
                    "observations": obs,
                    "actions": torch.randn(N_ENV, N_ACT),
                    "critic_observations": critic,
                    "next": {
                        "observations": true_next,
                        "critic_observations": true_next_critic,
                        "rewards": torch.randn(N_ENV),
                        "dones": dones.long(),
                        "truncations": truncations.long(),
                    },
                },
                batch_size=(N_ENV,),
            )
        )
        obs, critic = next_obs, next_critic
    return transitions


def _assert_constant_columns(observations: torch.Tensor) -> None:
    deviation = (observations[:, CONSTANT_COLUMNS] - CONSTANT_VALUES).abs()
    assert bool((deviation <= CONSTANT_NOISE + 1e-6).all())


def test_compact_replay_samples_equal_the_core_buffer_at_the_same_starts() -> None:
    compact, core = _buffers(size=64, n_steps=3)
    for transition in _stream(40, timeout_every=None):
        compact.extend(transition)
        core.extend(transition)
    keep = [column for column in range(N_OBS) if column not in CONSTANT_COLUMNS.tolist()]
    for seed in range(3):
        torch.manual_seed(seed)
        expected = core.sample(16)
        torch.manual_seed(seed)
        sampled = compact.sample(16)
        for key in ("actions", "critic_observations", ("next", "critic_observations"), ("next", "rewards"),
                    ("next", "dones"), ("next", "truncations"), ("next", "effective_n_steps")):  # fmt: skip
            torch.testing.assert_close(sampled[key].float(), expected[key].float())
        for key in ("observations", ("next", "observations")):
            torch.testing.assert_close(sampled[key][:, keep], expected[key][:, keep])
            _assert_constant_columns(sampled[key])


@pytest.mark.parametrize("steps", [20, 150])
def test_compact_replay_keeps_terminal_observations_and_never_starts_at_a_dropped_reset(steps: int) -> None:
    size, n_steps = 32, 3
    compact, _ = _buffers(size=size, n_steps=n_steps)
    transitions = _stream(steps, timeout_every=5)
    for transition in transitions:
        compact.extend(transition)
    # Reference: per environment, transitions by the id of their observation.
    by_id = {}
    for step, transition in enumerate(transitions):
        for env in range(N_ENV):
            by_id[float(transition["observations"][env, 0])] = (env, step)
    oldest = max(0, steps - size + 1)  # the oldest transition's observation slot holds the newest next observation
    torch.manual_seed(0)
    sampled = compact.sample(64)
    for row in range(sampled.batch_size[0]):
        env, step = by_id[float(sampled["observations"][row, 0])]
        assert oldest <= step < steps
        assert step == 0 or not bool(transitions[step - 1]["next"]["truncations"][env]), "drawn at a dropped reset"
        reward, discount, last = 0.0, 1.0, step
        for offset in range(n_steps):
            last = step + offset
            if last >= steps:
                last -= 1
                break
            reward += discount * float(transitions[last]["next"]["rewards"][env])
            discount *= 0.9
            if bool(transitions[last]["next"]["dones"][env]) or last == steps - 1:
                break
        assert float(sampled["next"]["rewards"][row]) == pytest.approx(reward, abs=1e-5)
        expected_next = float(transitions[last]["next"]["observations"][env, 0])
        assert float(sampled["next"]["observations"][row, 0]) == expected_next
        assert float(sampled["next"]["critic_observations"][row, 0]) == expected_next
    _assert_constant_columns(sampled["observations"])


def test_compact_replay_rejects_inputs_that_are_not_constant() -> None:
    compact, _ = _buffers(size=8, n_steps=3)
    transition = _stream(1, timeout_every=None)[0]
    transition["observations"][0, 6] = 0.5
    with pytest.raises(RuntimeError, match="constant plus noise"):
        compact.extend(transition)
