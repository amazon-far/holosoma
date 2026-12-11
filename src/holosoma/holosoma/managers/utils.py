"""Common utilities for manager implementations."""

from __future__ import annotations

import importlib
from collections.abc import Sequence
from typing import Any

import torch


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
    >>> cls = resolve_callable("holosoma.managers.action.terms.joint_control:JointPositionActionTerm")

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


def ensure_env_ids_tensor(
    env_ids: torch.Tensor | Sequence[int] | None, num_envs: int, device: str | torch.device
) -> torch.Tensor:
    """Return ``env_ids`` as a long tensor on ``device``; ``None`` selects all ``num_envs`` environments."""
    if env_ids is None:
        return torch.arange(num_envs, device=device, dtype=torch.long)
    if isinstance(env_ids, torch.Tensor):
        return env_ids.to(device=device, dtype=torch.long)
    return torch.as_tensor(env_ids, device=device, dtype=torch.long)
