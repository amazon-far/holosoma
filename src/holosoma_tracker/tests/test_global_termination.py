"""Tests for the multi-clip timeout and world-frame body termination terms."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from holosoma.managers.command.terms.wbt import MotionCommand
from holosoma_tracker.terms.termination import bad_global_body_position, motion_clip_ends


class _Command(MotionCommand):
    """A ``MotionCommand`` holding the given attributes; its reference and robot body positions are fixed tensors."""

    def __init__(self, **state: object) -> None:
        self.__dict__.update(state)

    body_pos_w = property(lambda self: self.__dict__["reference"])
    robot_body_pos_w = property(lambda self: self.__dict__["robot"])


def _env(command: _Command) -> SimpleNamespace:
    return SimpleNamespace(command_manager=SimpleNamespace(get_state=lambda _: command))


def test_motion_clip_ends_at_each_clips_last_frame() -> None:
    motion = SimpleNamespace(motion_end_idx=torch.tensor([10, 30]))
    command = _Command(motion=motion, motion_ids=torch.tensor([0, 0, 1, 1]), time_steps=torch.tensor([8, 9, 9, 29]))
    assert motion_clip_ends(_env(command)).tolist() == [False, True, False, True]


def test_bad_global_body_position() -> None:
    reference = torch.zeros(3, 2, 3)
    robot = reference.clone()
    robot[1, 1, 0] = 0.6  # one body 0.6 m away
    robot[2, 0, 2] = float("nan")
    command = _Command(reference=reference, robot=robot)
    assert bad_global_body_position(_env(command), threshold=0.5).tolist() == [False, True, True]
    assert bad_global_body_position(_env(command), threshold=0.7).tolist() == [False, False, True]
