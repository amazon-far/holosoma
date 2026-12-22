"""``reset_terms`` keeps configuring episode terms, with a deprecation warning, until it is removed."""

from __future__ import annotations

import pytest

from holosoma.config_types.command import CommandManagerCfg, CommandTermCfg
from holosoma.config_types.curriculum import CurriculumManagerCfg, CurriculumTermCfg

pytestmark = pytest.mark.no_sim


def test_reset_terms_move_onto_the_field_that_replaced_them() -> None:
    command_term = CommandTermCfg(func="m:f")
    curriculum_term = CurriculumTermCfg(func="m:g")

    with pytest.warns(FutureWarning, match=r"CommandManagerCfg\.reset_terms is deprecated; use episode_start_terms"):
        command = CommandManagerCfg(reset_terms={"t": command_term})
    with pytest.warns(FutureWarning, match=r"use episode_end_terms"):
        curriculum = CurriculumManagerCfg(reset_terms={"t": curriculum_term})

    assert (command.episode_start_terms, command.reset_terms) == ({"t": command_term}, {})
    assert (curriculum.episode_end_terms, curriculum.reset_terms) == ({"t": curriculum_term}, {})


def test_setting_both_names_is_rejected() -> None:
    term = CommandTermCfg(func="m:f")

    with pytest.raises(ValueError, match="sets both reset_terms and episode_start_terms"):
        CommandManagerCfg(reset_terms={"a": term}, episode_start_terms={"b": term})
