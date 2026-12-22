"""The resolved hook order of a policy task's phases, and ordering against its steps (MuJoCo Classic)."""

from __future__ import annotations

import dataclasses

import pytest

pytest.importorskip("torch")
pytest.importorskip("mujoco")

pytestmark = pytest.mark.mujoco_classic

from holosoma.config_values import logger as logger_values  # noqa: E402
from holosoma.config_values import simulator as simulator_values  # noqa: E402
from holosoma.config_values.loco.g1.experiment import g1_29dof  # noqa: E402
from holosoma.envs.base_task.task_hooks import TASK_SLOT, FrameEnd  # noqa: E402
from holosoma.hooks import HookRef, Phase  # noqa: E402
from holosoma.managers.curriculum import CurriculumManager  # noqa: E402

FRAME_END = (
    "sensors.capture",
    "sensors.render",
    "task.frame_end.episode_length",
    "task.frame_end.termination",
    "task.frame_end.observation_new_frame",
    "task.frame_end.pre_compute_observations",
    "task.frame_end.rewards",
    "task.frame_end.update_log_dict",
    "task.frame_end.timeout_observations",
    "task.frame_end.reset_completed_envs",
    "curriculum.update",
    "task.frame_end.clear_episode_extras",
    "task.frame_end.commands",
    "task.frame_end.randomization",
    "task.frame_end.metrics",
    "task.frame_end.observations",
)
EPISODE_END = ("task.episode_end.rewards", "task.episode_end.commands", "curriculum.episode_end")
EPISODE_START = (
    "task.episode_start.write_state",
    "task.episode_start.count_episode",
    "task.episode_start.rewards",
    "task.episode_start.randomization",
    "task.episode_start.actions",
    "task.episode_start.commands",
    "task.episode_start.termination",
    "task.episode_start.forward_kinematics",
    "task.episode_start.pre_compute_observations",
    "task.episode_start.contacts",
    "task.episode_start.rerender_sensors",
    "task.episode_start.observations",
    "virtual_gantry.reanchor",
)


def test_policy_task_phases_resolve_in_the_lifecycle_order() -> None:
    config = dataclasses.replace(
        g1_29dof,
        simulator=simulator_values.mujoco,
        training=dataclasses.replace(g1_29dof.training, num_envs=1, headless=True),
        logger=logger_values.disabled,
    )
    with config.create_task() as task:
        # Attached the way the training loop attaches it.
        assert config.curriculum is not None
        CurriculumManager(config.curriculum, task).install()

        assert task.hooks.names(Phase.PRE_STEP)[0] == "task.pre_step.apply_actions"
        assert task.hooks.names(Phase.FRAME_END) == FRAME_END
        assert task.hooks.names(Phase.EPISODE_END) == EPISODE_END
        assert task.hooks.names(Phase.EPISODE_START) == EPISODE_START

        calls: list[None] = []
        task.hooks.add(
            Phase.FRAME_END,
            lambda: calls.append(None),
            name="test.after_reward",
            after=HookRef(TASK_SLOT, FrameEnd.REWARDS),
            before=HookRef(TASK_SLOT, FrameEnd.UPDATE_LOG_DICT),
        )
        names = task.hooks.names(Phase.FRAME_END)
        assert names[names.index("task.frame_end.rewards") + 1] == "test.after_reward"

        task.reset_envs_idx()
        task.compute_reset_observations()
        task.step({"actions": task.action_manager.action * 0})
        assert len(calls) == 1
