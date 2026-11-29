"""The low-posture parts of the Holosoma-Local recipe: reference-aware undesired contacts, the pelvis / hip_roll
self-collision filter and the oversampling prior of the corpus distribution."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch

from holosoma.config_types.reward import RewardTermCfg
from holosoma.managers.command.terms.wbt import MotionCommand
from holosoma.utils.path import resolve_asset_path
from holosoma_tracker.command.oversample import SPEC_DIR, clip_prior, load_spec, spec_path
from holosoma_tracker.command.sampler import CorpusPoolSampler
from holosoma_tracker.config_values.experiment import (
    holosoma_local,
    holosoma_local_base,
)
from holosoma_tracker.config_values.recipe import ALLOWED_CONTACTS_REGEX
from holosoma_tracker.config_values.robot import G1_MODEL15_BODY_NAMES, G1_PELVIS_HIP_ROLL_PAIRS, g1_29dof_model15
from holosoma_tracker.terms.reward import (
    DEFAULT_REFERENCE_CONTACT_MARGIN,
    ReferenceAwareUndesiredContacts,
    UndesiredContactsRecentSubsteps,
    urdf_collider_segments,
)

MOTION = "command.setup_terms.motion_command.params.motion_config"
URDF = resolve_asset_path(g1_29dof_model15.asset.urdf_file, g1_29dof_model15.asset.asset_root)

# ------------------------------------------------------------------------------------------------------ presets


def _paths(left: Any, right: Any, path: str = "") -> list[str]:
    if isinstance(left, dict) and isinstance(right, dict):
        found: list[str] = []
        for key in sorted(set(left) | set(right)):
            child = f"{path}.{key}" if path else key
            found.extend([child] if key not in left or key not in right else _paths(left[key], right[key], child))
        return found
    return [] if left == right else [path]


def test_the_recipe_differs_from_the_base_recipe_only_by_its_low_posture_parts() -> None:
    changed = _paths(holosoma_local.to_serializable_dict(), holosoma_local_base.to_serializable_dict())
    assert sorted(changed) == sorted(
        [
            "simulator._target_",
            "reward.terms.undesired_contacts.func",
            "reward.terms.undesired_contacts.params.reference_contact_margin",
            f"{MOTION}.oversample_spec",
            "training.name",
        ]
    )
    assert holosoma_local.simulator._target_ == "holosoma_tracker.simulator.filtered_pairs.IsaacSim"
    assert holosoma_local_base.simulator._target_ == "holosoma_tracker.simulator.isaacsim.IsaacSim"
    assert holosoma_local.command is not None and holosoma_local_base.command is not None
    motion_config = holosoma_local.command.setup_terms["motion_command"].params["motion_config"]
    base_motion_config = holosoma_local_base.command.setup_terms["motion_command"].params["motion_config"]
    assert motion_config.oversample_spec == "low_posture_oversample.json" and base_motion_config.oversample_spec == ""


def test_the_reference_aware_term_keeps_the_penalty_position_weight_and_bodies() -> None:
    assert holosoma_local.reward is not None and holosoma_local_base.reward is not None
    terms, base_terms = holosoma_local.reward.terms, holosoma_local_base.reward.terms
    assert list(terms) == list(base_terms)
    term, base_term = terms["undesired_contacts"], base_terms["undesired_contacts"]
    assert term.func == "holosoma_tracker.terms.reward:ReferenceAwareUndesiredContacts"
    assert term.weight == base_term.weight == -0.1
    assert {**term.params} == {**base_term.params, "reference_contact_margin": DEFAULT_REFERENCE_CONTACT_MARGIN}


# ------------------------------------------------------------------------------------------------- colliders


def test_urdf_colliders_are_the_primitives_isaacsim_builds() -> None:
    colliders = urdf_collider_segments(URDF)
    (pelvis,) = colliders["pelvis"]
    radius, start, end = pelvis  # type: ignore[misc]
    assert radius > 0.0 and start == end  # a sphere
    for side in ("left", "right"):
        segments = colliders[f"{side}_hip_roll_link"]
        assert segments and all(s is not None and s[1] != s[2] for s in segments)  # capsules
    assert any(s is None for s in colliders["left_wrist_yaw_link"])  # a mesh collider


def test_no_penalized_body_has_a_mesh_collider() -> None:
    colliders = urdf_collider_segments(URDF)
    penalized = [name for name in G1_MODEL15_BODY_NAMES if re.match(ALLOWED_CONTACTS_REGEX, name)]
    assert penalized
    assert not [name for name in penalized if any(s is None for s in colliders.get(name, []))]


# ------------------------------------------------------------------------------------- reference-aware contacts


def _contact_env(body_z: torch.Tensor, forces: torch.Tensor) -> SimpleNamespace:
    """Two environments on one 2-frame clip of the G1 bodies: the reference's bodies at heights ``body_z`` (frames,
    bodies) with identity orientations, and ``forces`` (envs, substeps, bodies, 3) recorded this control step."""
    bodies = len(G1_MODEL15_BODY_NAMES)
    command = MotionCommand.__new__(MotionCommand)
    position = torch.zeros(body_z.shape[0], bodies, 3)
    position[..., 2] = body_z
    quat = torch.zeros(body_z.shape[0], bodies, 4)
    quat[..., 3] = 1.0
    command.motion = cast(
        "Any", SimpleNamespace(_body_pos_w=position, _body_quat_w=quat, _body_indexes=torch.arange(bodies))
    )
    command.time_steps = torch.tensor([0, 1])
    return SimpleNamespace(
        device="cpu",
        num_envs=2,
        robot_config=g1_29dof_model15,
        simulator=SimpleNamespace(
            body_names=list(G1_MODEL15_BODY_NAMES), contact_recorder=SimpleNamespace(recorded_forces=forces)
        ),
        command_manager=SimpleNamespace(get_state=lambda _name: command),
    )


def _cfg(func: str) -> RewardTermCfg:
    return RewardTermCfg(
        func=func,
        params={"threshold": 1.0, "undesired_contacts_body_names": ALLOWED_CONTACTS_REGEX, "substeps": 3},
        weight=-0.1,
    )


def test_a_contact_the_reference_itself_makes_is_not_penalized() -> None:
    bodies = len(G1_MODEL15_BODY_NAMES)
    pelvis = G1_MODEL15_BODY_NAMES.index("pelvis")
    knee = G1_MODEL15_BODY_NAMES.index("left_knee_link")
    body_z = torch.full((2, bodies), 1.0)
    body_z[1, pelvis] = 0.0  # frame 1: the reference sits, its pelvis sphere well below the contact margin
    forces = torch.zeros(2, 4, bodies, 3)
    forces[:, -1, pelvis, 2] = 50.0  # both environments: pelvis contact
    forces[:, -1, knee, 2] = 50.0  # and a knee contact the reference does not make
    env = _contact_env(body_z, forces)
    plain = UndesiredContactsRecentSubsteps(_cfg("plain"), env)
    aware = ReferenceAwareUndesiredContacts(_cfg("aware"), env)
    assert plain(env).tolist() == [2, 2]
    assert aware(env).tolist() == [2, 1]  # env 1 is on frame 1: its pelvis contact is the reference's own
    lowest = aware.reference_lowest_collider_z()
    column = aware.penalized_body_names.index("pelvis")
    assert float(lowest[0, column]) > DEFAULT_REFERENCE_CONTACT_MARGIN >= float(lowest[1, column])


def test_contacts_older_than_the_last_substeps_are_not_counted() -> None:
    bodies = len(G1_MODEL15_BODY_NAMES)
    pelvis = G1_MODEL15_BODY_NAMES.index("pelvis")
    forces = torch.zeros(2, 4, bodies, 3)
    forces[:, 0, pelvis, 2] = 50.0
    env = _contact_env(torch.full((2, bodies), 1.0), forces)
    assert ReferenceAwareUndesiredContacts(_cfg("aware"), env)(env).tolist() == [0, 0]


def test_a_parameter_the_term_does_not_read_is_rejected() -> None:
    bodies = len(G1_MODEL15_BODY_NAMES)
    env = _contact_env(torch.full((2, bodies), 1.0), torch.zeros(2, 4, bodies, 3))
    stale = _cfg("aware")
    stale = RewardTermCfg(func=stale.func, params={**stale.params, "contact_margin_v0": 0.02}, weight=stale.weight)
    with pytest.raises(ValueError, match=r"\['contact_margin_v0'\].*earlier version"):
        ReferenceAwareUndesiredContacts(stale, env)


# ---------------------------------------------------------------------------------------------- oversampling


def _write_spec(tmp_path: Path, categories: dict[str, Any], count: int) -> str:
    path = tmp_path / "spec.json"
    path.write_text(json.dumps({"catalog_count": count, "categories": categories}), encoding="utf-8")
    return str(path)


def test_a_clip_gets_the_largest_factor_of_its_categories(tmp_path: Path) -> None:
    names = ["a--sit_01.npz", "a--sit_02.npz", "b--walk_01.npz", "b--reach_01.npz"]
    spec = _write_spec(
        tmp_path,
        {
            "sit": {"factor": 10.0, "count": 2, "regex": "^a\\-\\-sit_0[12]$"},
            "reach": {"factor": 4.0, "count": 2, "regex": "^(?:a\\-\\-sit_01|b\\-\\-reach_01)$"},
        },
        len(names),
    )
    prior = clip_prior(spec, names, "cpu")
    assert prior is not None and prior.dtype == torch.float32
    assert prior.tolist() == [10.0, 10.0, 1.0, 4.0]
    assert clip_prior("", names, "cpu") is None


def test_a_spec_of_another_catalog_is_rejected(tmp_path: Path) -> None:
    names = ["a--sit_01.npz", "b--walk_01.npz"]
    spec = _write_spec(tmp_path, {"sit": {"factor": 10.0, "count": 1, "regex": "^a\\-\\-sit_01$"}}, 3)
    with pytest.raises(RuntimeError, match="3-clip catalog"):
        clip_prior(spec, names, "cpu")
    spec = _write_spec(tmp_path, {"sit": {"factor": 10.0, "count": 2, "regex": "^a\\-\\-sit_01$"}}, 2)
    with pytest.raises(RuntimeError, match="matches 1 clips"):
        clip_prior(spec, names, "cpu")
    spec = _write_spec(tmp_path, {"sit": {"factor": 0.5, "count": 1, "regex": "^a\\-\\-sit_01$"}}, 2)
    with pytest.raises(ValueError, match="at least 1"):
        clip_prior(spec, names, "cpu")


def test_the_shipped_spec_belongs_to_the_released_catalog() -> None:
    assert spec_path("low_posture_oversample.json") == SPEC_DIR / "low_posture_oversample.json"
    spec = load_spec("low_posture_oversample.json")
    assert spec["catalog_count"] == 174753
    assert set(spec["categories"]) == {"low_posture", "reach_stoop", "reach_squat"}
    for category in spec["categories"].values():
        assert category["factor"] == 10.0 and category["count"] > 0
        # anchored: each category matches its listed clip names exactly, never a clip that merely contains one
        assert category["regex"].startswith("^") and category["regex"].endswith("$")
    with pytest.raises(FileNotFoundError, match="earlier version"):
        load_spec("not_shipped_oversample.json")


# ------------------------------------------------------------------------------------------------- sampler prior


def _sampler(prior: torch.Tensor | None) -> CorpusPoolSampler:
    return CorpusPoolSampler(
        torch.tensor([120, 50, 75, 300]),
        catalog_fingerprint=1,
        device="cpu",
        env_fps=50,
        bin_size_frames=50,
        init_num_failures=1.0,
        pre_failure_window_frames=10,
        uniform_ratio=0.1,
        failure_rate_max_over_mean=200.0,
        motion_prior=prior,
    )


def test_the_prior_shapes_the_corpus_distribution_but_not_the_pool_distribution() -> None:
    prior = torch.tensor([1.0, 10.0, 1.0, 1.0])
    plain, weighted = _sampler(None), _sampler(prior)
    expected = plain.corpus_motion_probabilities() * prior
    torch.testing.assert_close(weighted.corpus_motion_probabilities(), expected / expected.sum())
    for sampler in (plain, weighted):
        sampler.replace_loaded_pool(torch.tensor([0, 120]), torch.tensor([120, 170]), torch.tensor([0, 1]))
    torch.testing.assert_close(weighted._active_bin_probabilities, plain._active_bin_probabilities)


def test_the_first_pool_of_a_weighted_run_is_drawn_from_length_over_bins_times_the_prior() -> None:
    prior = torch.tensor([1.0, 10.0, 1.0, 1.0])
    lengths = torch.tensor([120, 50, 75, 300])
    bins = torch.div(lengths + 49, 50, rounding_mode="floor")
    scores = lengths.float() / bins.float()
    expected = scores / scores.sum() * prior
    assert torch.equal(_sampler(prior).initial_clip_probabilities(), expected / expected.sum())
    plain = _sampler(None)
    assert plain.initial_clip_probabilities() is plain.corpus_motion_probabilities()
    torch.manual_seed(3)
    first = plain.draw_initial_clips(64)
    torch.manual_seed(3)
    assert torch.equal(first, plain.draw_clips(64))


def test_an_invalid_prior_is_rejected() -> None:
    with pytest.raises(ValueError, match="one factor per corpus clip"):
        _sampler(torch.ones(3))
    with pytest.raises(ValueError, match="at least 1"):
        _sampler(torch.tensor([1.0, 0.5, 1.0, 1.0]))


# ------------------------------------------------------------------------------------------- filtered pairs


def test_the_filter_targets_both_hip_roll_links_from_the_pelvis() -> None:
    filtered_pairs = pytest.importorskip("holosoma_tracker.simulator.filtered_pairs", reason="needs Isaac Lab")
    assert filtered_pairs.expected_targets(G1_PELVIS_HIP_ROLL_PAIRS) == {
        "pelvis": ["left_hip_roll_link", "right_hip_roll_link"]
    }
    assert filtered_pairs.IsaacSim.filtered_body_pairs == G1_PELVIS_HIP_ROLL_PAIRS
    assert filtered_pairs.IsaacSim.__name__ == "IsaacSim"
