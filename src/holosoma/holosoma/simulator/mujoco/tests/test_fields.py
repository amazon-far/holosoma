"""Tests for MuJoCo Warp field preparation."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("mujoco")

from holosoma.config_types.simulator import MujocoBackend
from holosoma.simulator.mujoco.fields import prepare_fields

pytestmark = pytest.mark.mujoco


def _warp_sim(expanded: set[str]) -> Any:
    return SimpleNamespace(
        simulator_config=SimpleNamespace(mujoco_backend=MujocoBackend.WARP),
        num_envs=4,
        backend=SimpleNamespace(mjw_model=SimpleNamespace(_expanded_fields=expanded)),
    )


def test_prepare_fields_accepts_fields_expanded_before_capture() -> None:
    prepare_fields(_warp_sim({"body_mass", "geom_friction"}), ["body_mass"])


def test_prepare_fields_rejects_field_not_expanded_before_capture() -> None:
    with pytest.raises(ValueError, match=r"\['geom_margin'\].*_PER_WORLD_FIELDS"):
        prepare_fields(_warp_sim({"body_mass"}), ["body_mass", "geom_margin"])
