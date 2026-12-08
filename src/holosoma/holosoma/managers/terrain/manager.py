"""Terrain manager coordinating terrain hooks."""

from __future__ import annotations

from collections.abc import ItemsView
from typing import Any

from holosoma.config_types.terrain import TerrainManagerCfg
from holosoma.managers.utils import resolve_callable, warn_get_state_deprecated

from .base import TerrainTermBase


class TerrainManager:
    """Drive terrain terms at setup, reset, and step boundaries.

    Parameters
    ----------
    cfg : TerrainManagerCfg
        Terrain manager configuration specifying terms and parameters.
    env : Any
        Environment instance operated on by terrain terms.
    device : str
        Device identifier used by terrain terms.
    """

    def __init__(self, cfg: TerrainManagerCfg, env: Any, device: str):
        self.cfg = cfg
        self.env = env
        self.device = device
        self.logger = getattr(env, "logger", None)

        self.terrain_term: TerrainTermBase = resolve_callable(self.cfg.terrain_term.func, context="terrain term")(
            self.cfg.terrain_term, self.env
        )

    def setup(self) -> None:
        """Run setup hooks.

        Calls setup() on the terrain term.
        """
        self.terrain_term.setup()

    def iter_terms(self) -> ItemsView[str, TerrainTermBase]:
        """Iterate over ``(name, instance)`` for the single terrain term, named ``terrain_term``."""
        return {"terrain_term": self.terrain_term}.items()

    def get_term(self, term_name: str) -> TerrainTermBase:
        """Return the terrain term; the manager has one, so ``term_name`` is not checked."""
        del term_name
        return self.terrain_term

    def get_state(self, term_name: str) -> TerrainTermBase:
        """Deprecated, removed after 2027-03-01: use :meth:`get_term`."""
        warn_get_state_deprecated(self)
        return self.get_term(term_name)
