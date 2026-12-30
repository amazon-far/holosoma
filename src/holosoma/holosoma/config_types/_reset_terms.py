"""The deprecated ``reset_terms`` synonym of the staged-term manager configs."""

from __future__ import annotations

import datetime
import warnings
from typing import Any

from pydantic_core import ArgsKwargs

RESET_TERMS_REMOVAL_DATE = datetime.date(2027, 3, 1)


def fold_reset_terms(cls: type, data: Any, field_name: str) -> Any:
    """Move a ``reset_terms`` argument onto ``field_name``, for a config's ``model_validator(mode="before")``.

    ``data`` is the constructor's ``ArgsKwargs``, or a dict when the config is validated from one.

    Raises
    ------
    ValueError
        If both are set.
    """
    args, kwargs = (data.args, data.kwargs) if isinstance(data, ArgsKwargs) else (None, data)
    if not isinstance(kwargs, dict) or "reset_terms" not in kwargs:
        return data
    kwargs = {**kwargs}
    if terms := kwargs.pop("reset_terms"):
        if kwargs.get(field_name):
            raise ValueError(f"{cls.__name__} sets both reset_terms and {field_name}; set only {field_name}.")
        warn_reset_terms(cls, field_name, stacklevel=5)
        kwargs[field_name] = terms
    return kwargs if args is None else ArgsKwargs(args, kwargs)


def warn_reset_terms(cls: type, field_name: str, stacklevel: int = 3) -> None:
    """Warn that ``cls.reset_terms`` is deprecated; the default ``stacklevel`` suits a call from a property."""
    warnings.warn(
        f"{cls.__name__}.reset_terms is deprecated; use {field_name}. "
        f"It will be removed after {RESET_TERMS_REMOVAL_DATE}.",
        FutureWarning,
        stacklevel=stacklevel,
    )
