"""The Holosoma-Local observation and robot interface against the released ONNX and the deploy contract.

``fixtures/holosoma_local_actor_contract.json`` holds the metadata and the observation config that a Holosoma-Local
training ONNX records, with release names.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch

from holosoma_tracker.config_values.experiment import holosoma_local
from holosoma_tracker.config_values.recipe import holosoma_local_action
from holosoma_tracker.config_values.robot import G1_MODEL15_DOF_NAMES
from holosoma_tracker.contract import term_width
from holosoma_tracker.export import history_initialization
from holosoma_tracker.networks import local
from holosoma_tracker.robots import g1_model15
from holosoma_tracker.terms.observation import FUTURE_FRAMES
from holosoma_tracker.tools.tracker_specs import HOLOSOMA_LOCAL

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "holosoma_local_actor_contract.json"
ACTOR_GROUPS = ("actor_obs", "actor_targets")
KIND_BY_FUNC = {
    "holosoma.managers.observation.terms.wbt:projected_gravity": "projected_gravity",
    "holosoma.managers.observation.terms.wbt:base_ang_vel": "base_ang_vel",
    "holosoma.managers.observation.terms.wbt:dof_pos": "joint_pos",
    "holosoma.managers.observation.terms.wbt:dof_vel": "joint_vel",
    "holosoma.managers.observation.terms.wbt:actions": "last_action",
    "holosoma_tracker.terms.observation:motion_joint_pos_future": "ref_joint_pos",
    "holosoma_tracker.terms.observation:motion_joint_vel_future": "ref_joint_vel",
    "holosoma_tracker.terms.observation:motion_future_ref_ori_b": "ref_anchor_ori_6d",
    "holosoma_tracker.terms.observation:reserved_zeros": "zeros",
    "holosoma_tracker.terms.observation:constant": "constant",
}

assert holosoma_local.observation is not None
OBSERVATION = holosoma_local.observation


def _contract() -> dict[str, Any]:
    contract: dict[str, Any] = json.loads(FIXTURE.read_text(encoding="utf-8"))
    return contract


def _metadata(key: str) -> Any:
    value = _contract()["metadata"][key]
    return json.loads(value) if isinstance(value, str) and value[:1] in "[{" else value


def _release_terms(group: str) -> list[tuple[str, Any]]:
    terms = OBSERVATION.groups[group].terms
    return [(name, terms[name]) for name in sorted(terms)]


def test_observation_names_follow_the_released_onnx() -> None:
    names = [name for group in ACTOR_GROUPS for name, _ in _release_terms(group)]
    assert names == _metadata("observation_names")
    assert _contract()["metadata"]["history_initialization"] == "repeat_first"
    for group in ACTOR_GROUPS:
        recorded = _contract()["experiment_config"]["observation"]["groups"][group]
        release = OBSERVATION.groups[group]
        assert release.history_length == recorded["history_length"]
        assert sorted(release.terms) == sorted(recorded["terms"])
    assert OBSERVATION.groups["actor_obs"].history_initialization == "repeat_first_valid_obs"


def test_observation_layout_matches_the_deploy_contract_spec() -> None:
    spec_groups = {group["name"]: group for group in HOLOSOMA_LOCAL["groups"]}
    total = 0
    for group in ACTOR_GROUPS:
        config = OBSERVATION.groups[group]
        spec = spec_groups[group]
        assert config.history_length == spec["history_length"]
        release = _release_terms(group)
        assert len(release) == len(spec["terms"])
        for (name, term), spec_term in zip(release, spec["terms"], strict=False):
            kind = KIND_BY_FUNC[term.func]
            assert kind == spec_term["kind"], name
            dim = None
            if kind == "zeros":
                dim = term.params["dim"]
                assert dim == spec_term["dim"], name
            if kind == "constant":
                dim = len(term.params["value"])
                assert list(term.params["value"]) == spec_term["value"], name
            if "frames" in spec_term:
                assert list(FUTURE_FRAMES) == spec_term["frames"], name
            width = term_width(kind, num_dofs=len(G1_MODEL15_DOF_NAMES), frames=FUTURE_FRAMES, dim=dim)
            total += width * config.history_length
    assert total == local.OBS_DIM == _contract()["onnx_obs_dim"] == 2267
    assert OBSERVATION.clip_observations == HOLOSOMA_LOCAL["observation_clip"]
    assert holosoma_local_action.terms["joint_control"].clip == (
        -HOLOSOMA_LOCAL["action_clip"],
        HOLOSOMA_LOCAL["action_clip"],
    )
    assert history_initialization(OBSERVATION, ACTOR_GROUPS) == HOLOSOMA_LOCAL["history_initialization"]
    assert holosoma_local.command is not None
    motion_config = holosoma_local.command.setup_terms["motion_command"].params["motion_config"]
    assert motion_config.body_name_ref == [HOLOSOMA_LOCAL["anchor_body"]]
    sim = holosoma_local.simulator.config.sim
    assert sim.fps / sim.control_decimation_steps == HOLOSOMA_LOCAL["control_rate_hz"]


def test_actor_reads_the_released_history_frames_and_reference_block() -> None:
    columns = local.history_columns(local.HISTORY_FRAME_OFFSETS)
    assert len(columns) == local.PROPRIO_DIM == 465
    # Term-major history: joint positions (third term) of frames t-8, t-4, t-2, t-1, t.
    joint_pos_start = 6 * local.HISTORY_FRAMES_IN
    expected = [joint_pos_start + frame * 29 for frame in local.HISTORY_FRAME_OFFSETS]
    starts = columns[2 * 5 * 3 : 2 * 5 * 3 + 5 * 29 : 29]
    assert starts == expected

    # The released packing: row k is values 58k..58k+57 of the [joint pos x5, joint vel x5] block, then the
    # orientation of future frame k.
    reference = torch.arange(local.REFERENCE_DIM, dtype=torch.float32).unsqueeze(0)
    rows = local.pack_reference(reference).view(local.NUM_FUTURE_FRAMES, -1)
    command = 2 * 5 * 29
    for row in range(local.NUM_FUTURE_FRAMES):
        assert rows[row, :58].tolist() == list(range(58 * row, 58 * row + 58))
        assert rows[row, 58:].tolist() == list(range(command + 6 * row, command + 6 * row + 6))


def test_robot_metadata_matches_the_released_onnx() -> None:
    robot = holosoma_local.robot
    term = holosoma_local_action.terms["joint_control"]
    assert term.controller is not None
    assert list(robot.dof_names) == _metadata("dof_names") == list(G1_MODEL15_DOF_NAMES)
    kp, kd = term.controller.resolve_gains(robot)
    for name, release, released in (("kp", kp, _metadata("kp")), ("kd", kd, _metadata("kd"))):
        assert len(release) == len(released) == 29
        assert all(math.isclose(a, b, rel_tol=1e-6) for a, b in zip(release, released, strict=False)), name
    effort = g1_model15.joint_values("effort_limit", robot.dof_names)
    assert isinstance(term.scale, tuple)
    scales = list(term.scale)
    assert all(
        math.isclose(a, 0.25 * limit / gain, rel_tol=1e-6) for a, limit, gain in zip(scales, effort, kp, strict=False)
    )
    assert all(math.isclose(a, b, rel_tol=1e-6) for a, b in zip(scales, _metadata("action_scale"), strict=False))
    plant_scales = g1_model15.joint_values("action_scale", robot.dof_names)
    assert all(math.isclose(a, b, rel_tol=1e-5) for a, b in zip(scales, plant_scales, strict=False))
    defaults = list(robot.default_dof_positions().values())
    assert all(math.isclose(a, b, abs_tol=1e-6) for a, b in zip(defaults, _metadata("default_joint_pos"), strict=False))
