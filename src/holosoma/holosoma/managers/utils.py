"""Common utilities for manager implementations."""

from __future__ import annotations

import datetime
import importlib
import warnings
from typing import Any

GET_STATE_REMOVAL_DATE = datetime.date(2027, 3, 1)


def warn_get_state_deprecated(manager: object) -> None:
    """Warn that ``manager.get_state`` is deprecated in favour of ``get_term``."""
    warnings.warn(
        f"{type(manager).__name__}.get_state is deprecated; use get_term. "
        f"It will be removed after {GET_STATE_REMOVAL_DATE}.",
        FutureWarning,
        stacklevel=3,
    )


TERM_RESET_REMOVAL_DATE = datetime.date(2027, 3, 1)


class LegacyResetAlias:
    """Term and manager mixin: ``on_episode_start`` is the episode-start hook, ``reset`` its deprecated name.

    A subclass that overrides only ``reset`` has it called as ``on_episode_start``. ``reset`` called on a term,
    including ``super().reset()`` from such an override, runs the nearest ``on_episode_start`` defined above
    every class that overrides only ``reset``.
    """

    _legacy_reset: bool = False

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        own = vars(cls)
        if "reset" in own and "on_episode_start" not in own:
            warnings.warn(
                f"{cls.__name__}.reset is deprecated; rename it on_episode_start. "
                f"It will be removed after {TERM_RESET_REMOVAL_DATE}.",
                FutureWarning,
                stacklevel=2,
            )
            cls.on_episode_start = own["reset"]  # type: ignore[attr-defined]
            cls._legacy_reset = True

    def reset(self, *args: Any, **kwargs: Any) -> Any:
        """Deprecated, removed after 2027-03-01: use ``on_episode_start``."""
        warnings.warn(
            f"{type(self).__name__}.reset is deprecated; call on_episode_start. "
            f"It will be removed after {TERM_RESET_REMOVAL_DATE}.",
            FutureWarning,
            stacklevel=2,
        )
        mro = type(self).__mro__
        last_legacy = max((i for i, c in enumerate(mro) if vars(c).get("_legacy_reset")), default=-1)
        for owner in mro[last_legacy + 1 :]:
            if "on_episode_start" in vars(owner):
                return vars(owner)["on_episode_start"](self, *args, **kwargs)
        return None


def resolve_callable(path: Any | str, context: str = "term") -> Any:
    """Resolve a callable (function or class) from a string path.

    Parameters
    ----------
    path : Any or str
        Callable reference or string path like "module.path:callable_name".
        If not a string, returns as-is (assumed to be already a callable).
    context : str, optional
        Context name for error messages (e.g., "term", "function", "class").
        Default is "term".

    Returns
    -------
    Any
        Resolved callable (function or class)

    Raises
    ------
    ValueError
        If string path is malformed or callable cannot be imported

    Examples
    --------
    >>> # Resolve a function
    >>> func = resolve_callable("holosoma.managers.reward.terms.locomotion:tracking_lin_vel")

    >>> # Resolve a class
    >>> cls = resolve_callable("holosoma.managers.action.terms.joint_control:JointPositionAction")

    >>> # Pass through an already-resolved callable
    >>> func = resolve_callable(my_function)  # Returns my_function as-is
    """
    # If already a callable, return as-is
    if not isinstance(path, str):
        return path

    # Parse string path
    if ":" not in path:
        raise ValueError(f"{context.capitalize()} path must be in format 'module:callable', got: {path}")

    module_path, callable_name = path.split(":", 1)

    try:
        module = importlib.import_module(module_path)
        return getattr(module, callable_name)
    except (ImportError, AttributeError) as exc:
        raise ValueError(f"Failed to import {context} '{path}': {exc}") from exc


def resolve_term(name: str, func: Any, *, term_base: type[Any], context: str) -> Any:
    """Resolve the term ``name`` from ``func``: a function, or a class that must inherit from ``term_base``.

    Raises
    ------
    TypeError
        If ``func`` resolves to a class that does not inherit from ``term_base``.
    """
    resolved = resolve_callable(func, context=context)
    if isinstance(resolved, type) and not issubclass(resolved, term_base):
        raise TypeError(f"Class-based {context} '{name}' must inherit from {term_base.__name__}.")
    return resolved
