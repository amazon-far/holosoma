"""Native training regression: timeout capture, immediate reset, and action history."""

from dataclasses import replace

import pytest
import torch

from holosoma.config_types.command import CommandManagerCfg
from holosoma.config_types.curriculum import CurriculumManagerCfg
from holosoma.config_types.env import get_tyro_env_config
from holosoma.config_types.experiment import ExperimentConfig, TrainingConfig
from holosoma.config_types.observation import ObservationManagerCfg, ObsGroupCfg, ObsTermCfg
from holosoma.config_types.reward import RewardManagerCfg
from holosoma.config_types.termination import TerminationManagerCfg, TerminationTermCfg
from holosoma.config_values import action, robot, simulator
from holosoma.envs.policy_task import PolicyTask
from holosoma.simulator.base_simulator.hooks import Phase
from holosoma.simulator.session import task_session

pytestmark = pytest.mark.mujoco_classic


def test_default_policy_task_still_resets_after_capturing_timeout() -> None:
    native = simulator.mujoco
    config = ExperimentConfig(
        env_class="holosoma.envs.policy_task.PolicyTask",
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
        reward=RewardManagerCfg(),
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
    with task_session(get_tyro_env_config(config), PolicyTask) as task:
        boundaries = []
        task.hooks.add(Phase.EPISODE_START, lambda ids: boundaries.append(("start", ids.tolist())))
        task.hooks.add(Phase.EPISODE_END, lambda ids: boundaries.append(("end", ids.tolist())))
        task.reset_all()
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
        torch.testing.assert_close(final[:, -87:-58], first_snapshot[:, -29:])
        assert bool(final[:, -29:].abs().any())
        torch.testing.assert_close(observations["state"], torch.zeros_like(observations["state"]))
        torch.testing.assert_close(task.action_manager.action, torch.zeros_like(actions))
