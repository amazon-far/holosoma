"""``get_state`` keeps working, with a deprecation warning, until it is removed."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from holosoma.config_types.command import CommandManagerCfg, CommandTermCfg
from holosoma.managers.command.base import CommandTermBase
from holosoma.managers.command.manager import CommandManager

pytestmark = pytest.mark.no_sim


class _Term(CommandTermBase):
    def setup(self) -> None:
        pass

    def on_episode_start(self, env_ids: Any) -> None:
        pass

    def step(self) -> None:
        pass


def test_get_state_warns_and_returns_the_term_get_term_returns() -> None:
    cfg = CommandManagerCfg(setup_terms={"t": CommandTermCfg(func=f"{__name__}:_Term")})
    manager = CommandManager(cfg, SimpleNamespace(), "cpu")

    with pytest.warns(FutureWarning, match=r"CommandManager\.get_state is deprecated; use get_term"):
        assert manager.get_state("t") is manager.get_term("t")
