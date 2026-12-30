"""PolicyTask resets on classic MuJoCo: immediate training resets and explicitly deferred resets."""

from dataclasses import replace

import pytest
import torch

from holosoma.config_types.command import CommandManagerCfg
from holosoma.config_types.curriculum import CurriculumManagerCfg
from holosoma.config_types.env import get_tyro_env_config
from holosoma.config_types.experiment import ExperimentConfig, TrainingConfig
from holosoma.config_types.observation import ObservationManagerCfg, ObsGroupCfg, ObsTermCfg
from holosoma.config_types.reward import RewardManagerCfg, RewardTermCfg
from holosoma.config_types.termination import TerminationManagerCfg, TerminationTermCfg
from holosoma.config_values import action, robot, simulator
from holosoma.envs.policy_task import PolicyTask
from holosoma.hooks import Phase
from holosoma.simulator.session import task_session

pytestmark = pytest.mark.mujoco_classic


class _DeferredResetTask(PolicyTask):
    def _reset_completed_envs(self, env_ids: torch.Tensor) -> None:
        self._end_episodes(env_ids[self._episode_open[env_ids]])

    def _capture_timeout_observations(self) -> None:
        pass


def _config(task_class: type[PolicyTask]) -> ExperimentConfig:
    native = simulator.mujoco
    return ExperimentConfig(
        env_class=f"{task_class.__module__}.{task_class.__qualname__}",
        training=TrainingConfig(num_envs=1, headless=True),
        robot=robot.t1_29dof_waist_wrist,
        simulator=replace(
            native,
            config=replace(
                native.config,
                sim=replace(native.config.sim, max_episode_length_s=0.04),
                bridge=replace(native.config.bridge, enabled=False),
                virtual_gantry=replace(native.config.virtual_gantry, enabled=False),
            ),
        ),
        action=action.t1_29dof_joint_pos,
        observation=ObservationManagerCfg(
            groups={
                "state": ObsGroupCfg(
                    history_length=3,
                    terms={"positions": ObsTermCfg(func="holosoma.managers.observation.terms.locomotion:dof_pos")},
                )
            }
        ),
        reward=RewardManagerCfg(
            terms={
                "action_rate": RewardTermCfg(
                    func="holosoma.managers.reward.terms.common:penalty_action_rate", weight=-1.0
                )
            }
        ),
        termination=TerminationManagerCfg(
            terms={
                "timeout": TerminationTermCfg(
                    func="holosoma.managers.termination.terms.common:timeout_exceeded", is_timeout=True
                )
            }
        ),
        command=CommandManagerCfg(),
        curriculum=CurriculumManagerCfg(),
    )


def _record_boundaries(task: PolicyTask) -> list[tuple[str, list[int]]]:
    """Record each ``("start" | "end", env_ids)`` episode boundary the task emits from now on."""
    boundaries: list[tuple[str, list[int]]] = []
    task.hooks.add(Phase.EPISODE_START, lambda ids: boundaries.append(("start", ids.tolist())))
    task.hooks.add(Phase.EPISODE_END, lambda ids: boundaries.append(("end", ids.tolist())))
    return boundaries


def test_default_policy_task_still_resets_after_capturing_timeout() -> None:
    with task_session(get_tyro_env_config(_config(PolicyTask)), PolicyTask) as task:
        boundaries = _record_boundaries(task)
        task.reset_envs_idx()
        task.compute_reset_observations()
        actions = torch.full_like(task.action_manager.action, 0.2)
        first, _, done, _ = task.step({"actions": actions})
        assert not done.any()
        first_snapshot = first["state"].clone()
        task.step({"actions": actions})
        observations, _, done, extras = task.step({"actions": actions})
        assert done.tolist() == [True]
        assert task.episode_length_buf.tolist() == [0]
        assert boundaries == [("start", [0]), ("end", [0]), ("start", [0])]
        final = extras["final_observations"]["state"]
        n = len(task.dof_names)
        # The history holds three frames of DOF positions, oldest first.
        torch.testing.assert_close(final[:, -3 * n : -2 * n], first_snapshot[:, -n:])
        assert bool(final[:, -n:].abs().any())
        torch.testing.assert_close(observations["state"], torch.zeros_like(observations["state"]))
        torch.testing.assert_close(task.action_manager.action, torch.zeros_like(actions))


def test_deferred_reset_keeps_stepping_until_explicit_reset() -> None:
    with task_session(get_tyro_env_config(_config(_DeferredResetTask)), _DeferredResetTask) as task:
        boundaries = _record_boundaries(task)
        task.reset_envs_idx()
        initial = task.compute_reset_observations([0])["state"]
        actions = torch.full_like(task.action_manager.action, 0.2)
        for _ in range(5):
            held, _, done, _ = task.step({"actions": actions})
        assert done.tolist() == [True]
        assert task.episode_length_buf.tolist() == [5]
        assert boundaries == [("start", [0]), ("end", [0])]
        assert task.extras["episode"]["rew_action_rate"].numel() == 0

        held_snapshot = held["state"].clone()
        task.reset_envs_idx(torch.tensor([0]))
        assert bool(task.extras["episode"]["rew_action_rate"].ne(0).all())
        reset = task.compute_reset_observations(torch.tensor([0]))["state"]
        assert boundaries[-1] == ("start", [0])
        assert task.episode_length_buf.tolist() == [0]
        torch.testing.assert_close(held["state"], held_snapshot)
        assert bool(held_snapshot.abs().any())
        torch.testing.assert_close(reset, initial)
