"""Pure tests for policy-export metadata accessors."""

from __future__ import annotations

from types import SimpleNamespace
from typing import cast

import pytest

from holosoma.envs.policy_task import PolicyTask
from holosoma.utils.inference_helpers import get_action_scales_from_env

pytestmark = pytest.mark.no_sim


def test_action_scales_accessor_rejects_an_env_without_a_joint_action_term() -> None:
    env = cast("PolicyTask", SimpleNamespace())
    with pytest.raises(ValueError, match="active action term exposing action_scales"):
        get_action_scales_from_env(env)
