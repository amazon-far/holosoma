"""The deprecated ``reset_terms`` field of the staged-term manager configs."""

from __future__ import annotations

import datetime
import warnings
from typing import Any

RESET_TERMS_REMOVAL_DATE = datetime.date(2027, 3, 1)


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
        f"{name}.reset_terms is deprecated; use {field_name}. It will be removed after {RESET_TERMS_REMOVAL_DATE}.",
        FutureWarning,
        stacklevel=3,
    )
    object.__setattr__(cfg, field_name, cfg.reset_terms)
    object.__setattr__(cfg, "reset_terms", {})
