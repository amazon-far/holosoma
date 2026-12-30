"""Keys of the steps a task runs as hooks, one enum per phase, for ordering other hooks against them.

A step is named ``task.<phase>.<member>`` in lower case, e.g. ``task.episode_start.rerender_sensors``. Each
enum's declaration order is its phase's run order: a task supplies a callable per key it runs, and they are
registered in this order, chained with ``after``, so reordering members reorders the steps. Members marked
policy run only on policy tasks. A member named after a manager is that manager's work in the phase.
"""

from __future__ import annotations

from enum import Enum, auto

TASK_SLOT = "far/holosoma/task"
"""Slot the task publishes its step hooks under; order against one with ``HookRef(TASK_SLOT, EpisodeStart.X)``.

Namespaced ``<org>/<package>/<slot>`` so it cannot collide with a plugin's slot key.
"""


class PreStep(Enum):
    """``PRE_STEP`` steps, first in every physics substep."""

    APPLY_ACTIONS = auto()


class FrameEnd(Enum):
    """``FRAME_END`` steps, after the phase's other hooks."""

    EPISODE_LENGTH = auto()
    TERMINATION = auto()
    OBSERVATION_NEW_FRAME = auto()  # policy
    PRE_COMPUTE_OBSERVATIONS = auto()  # policy
    REWARDS = auto()  # policy
    UPDATE_LOG_DICT = auto()  # policy
    TIMEOUT_OBSERVATIONS = auto()  # policy
    RESET_COMPLETED_ENVS = auto()
    CLEAR_EPISODE_EXTRAS = auto()  # policy
    # After the resets, so termination checks see the tracking error before a motion command advances its clip.
    COMMANDS = auto()  # policy
    RANDOMIZATION = auto()
    METRICS = auto()  # policy
    OBSERVATIONS = auto()  # policy


class EpisodeEnd(Enum):
    """``EPISODE_END`` steps, after the phase's other hooks; they read the ended episodes and write no state."""

    REWARDS = auto()  # policy
    COMMANDS = auto()  # policy


class EpisodeStart(Enum):
    """``EPISODE_START`` steps, before the phase's other hooks; they write and reset the new episodes' state."""

    WRITE_STATE = auto()
    COUNT_EPISODE = auto()
    REWARDS = auto()  # policy
    RANDOMIZATION = auto()
    ACTIONS = auto()  # policy
    COMMANDS = auto()  # policy
    TERMINATION = auto()
    FORWARD_KINEMATICS = auto()
    PRE_COMPUTE_OBSERVATIONS = auto()  # policy
    CONTACTS = auto()
    RERENDER_SENSORS = auto()
    # Last, so stateful observation terms reset against the written state and re-rendered sensors.
    OBSERVATIONS = auto()  # policy
