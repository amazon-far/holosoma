"""Locomotion-specific termination terms."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from holosoma.utils.safe_torch_import import torch


def contact_forces_exceeded(env: Any, bodies: Sequence[str], force_threshold: float = 1.0) -> torch.Tensor:
    """Terminate when any of ``bodies`` (exact names or ``#tag`` references) has a contact force above threshold.

    Note: If you want to disable contact termination, simply don't add this term to your
    termination config instead of using a flag.
    """
    indices = env.robot_names.resolve_body_indices(bodies)
    contact_forces = env.simulator.contact_forces[:, indices, :]
    return torch.any(torch.norm(contact_forces, dim=-1) > force_threshold, dim=1)
