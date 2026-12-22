"""The deprecated ``reset_terms`` field of the staged-term manager configs."""

from __future__ import annotations

import warnings
from typing import Any

from holosoma.utils.deprecations import REMOVAL_DATE


def fold_reset_terms(cfg: Any, field_name: str) -> None:
    """Move ``cfg.reset_terms`` onto ``cfg.<field_name>`` with a deprecation warning; ``cfg`` is a frozen config.

    Raises
    ------
    ValueError
        If both fields are set.
    """
    if not cfg.reset_terms:
        return
    name = type(cfg).__name__
    if getattr(cfg, field_name):
        raise ValueError(f"{name} sets both reset_terms and {field_name}; set only {field_name}.")
    warnings.warn(
        f"{name}.reset_terms is deprecated; use {field_name}. It will be removed after {REMOVAL_DATE}.",
        FutureWarning,
        stacklevel=3,
    )
    object.__setattr__(cfg, field_name, cfg.reset_terms)
    object.__setattr__(cfg, "reset_terms", {})
