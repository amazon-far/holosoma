"""The deprecated ``reset_terms`` synonym of the staged-term manager configs."""

from __future__ import annotations

import datetime
import warnings
from typing import Any, ClassVar

from pydantic import model_validator
from pydantic.dataclasses import dataclass
from pydantic_core import ArgsKwargs

RESET_TERMS_REMOVAL_DATE = datetime.date(2027, 3, 1)


@dataclass(frozen=True)
class RenamedResetTerms:
    """Base of a manager config that accepts ``reset_terms`` as a deprecated synonym of ``_reset_terms_field``.

    ``reset_terms`` is not a field: passed to the constructor it is moved onto ``_reset_terms_field`` with a
    ``FutureWarning``, and reading it returns that field.
    """

    _reset_terms_field: ClassVar[str]

    @model_validator(mode="before")
    @classmethod
    def _fold_reset_terms(cls, data: Any) -> Any:
        kwargs = data.kwargs if isinstance(data, ArgsKwargs) else data
        if not isinstance(kwargs, dict) or "reset_terms" not in kwargs:
            return data
        kwargs = dict(kwargs)
        terms = kwargs.pop("reset_terms")
        if terms:
            if kwargs.get(cls._reset_terms_field):
                raise ValueError(
                    f"{cls.__name__} sets both reset_terms and {cls._reset_terms_field}; "
                    f"set only {cls._reset_terms_field}."
                )
            _warn(cls)
            kwargs[cls._reset_terms_field] = terms
        return ArgsKwargs(data.args, kwargs) if isinstance(data, ArgsKwargs) else kwargs

    @property
    def reset_terms(self) -> Any:
        """Deprecated, removed after 2027-03-01: use ``_reset_terms_field``."""
        _warn(type(self), stacklevel=3)
        return getattr(self, self._reset_terms_field)


def _warn(cls: type[RenamedResetTerms], stacklevel: int = 4) -> None:
    warnings.warn(
        f"{cls.__name__}.reset_terms is deprecated; use {cls._reset_terms_field}. "
        f"It will be removed after {RESET_TERMS_REMOVAL_DATE}.",
        FutureWarning,
        stacklevel=stacklevel,
    )
