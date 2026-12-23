"""The deprecated ``reset_terms`` synonym of the staged-term manager configs."""

from __future__ import annotations

import datetime
import warnings
from typing import Any

from pydantic_core import ArgsKwargs

RESET_TERMS_REMOVAL_DATE = datetime.date(2027, 3, 1)


def fold_reset_terms(cls: type, data: Any, field_name: str) -> Any:
    """Move a ``reset_terms`` argument in ``data`` onto ``field_name``, with a deprecation warning.

    For a config's ``model_validator(mode="before")``; ``data`` is the constructor's ``ArgsKwargs`` or a dict.

    Raises
    ------
    ValueError
        If both are set.
    """
    kwargs = data.kwargs if isinstance(data, ArgsKwargs) else data
    if not isinstance(kwargs, dict) or "reset_terms" not in kwargs:
        return data
    kwargs = dict(kwargs)
    terms = kwargs.pop("reset_terms")
    if terms:
        if kwargs.get(field_name):
            raise ValueError(f"{cls.__name__} sets both reset_terms and {field_name}; set only {field_name}.")
        _warn(cls, field_name, stacklevel=5)
        kwargs[field_name] = terms
    return ArgsKwargs(data.args, kwargs) if isinstance(data, ArgsKwargs) else kwargs


def read_reset_terms(cfg: Any, field_name: str) -> Any:
    """Return ``cfg.<field_name>``, for a config's deprecated ``reset_terms`` property."""
    _warn(type(cfg), field_name, stacklevel=4)
    return getattr(cfg, field_name)


def _warn(cls: type, field_name: str, stacklevel: int) -> None:
    warnings.warn(
        f"{cls.__name__}.reset_terms is deprecated; use {field_name}. "
        f"It will be removed after {RESET_TERMS_REMOVAL_DATE}.",
        FutureWarning,
        stacklevel=stacklevel,
    )
