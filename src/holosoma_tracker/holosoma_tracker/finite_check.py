"""Finite-value check for Holosoma tracker training, enabled with ``plugin.finite_check:finite-check``."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

from holosoma.config_types.frequency import DecimationLike
from holosoma.config_types.plugin import PluginConfig
from holosoma.hooks import Phase


@dataclass(frozen=True)
class FiniteCheckPluginConfig(PluginConfig):
    """Raise ``FloatingPointError`` when the actions, an action term's processed actions or the reward are
    non-finite."""

    every: DecimationLike = 1
    """How often to check, as a frame decimation or a frequency string. Each check syncs with the device."""

    def get_cls(self) -> Callable[..., Any]:
        return FiniteCheckPlugin


class FiniteCheckPlugin:
    """Checks at the start of every ``every``-th frame: the frame's actions before they reach the simulator, and the
    reward of the frame before."""

    def __init__(self, cfg: FiniteCheckPluginConfig, task: Any) -> None:
        self.task = task
        task.hooks.add(Phase.FRAME_BEGIN, self.check, name="finite_check", every=cfg.every)

    def check(self) -> None:
        actions = self.task.action_manager
        raise_if_non_finite(actions.action, "actions")
        for name in actions.active_terms:
            raise_if_non_finite(actions.get_term(name).processed_actions, f"processed actions of '{name}'")
        raise_if_non_finite(self.task.rew_buf, "rewards")


def raise_if_non_finite(values: torch.Tensor, description: str, hint: str = "", *, synchronize: bool = True) -> None:
    """Raise a ``FloatingPointError`` naming the environments (the first axis) whose ``values`` are not finite, followed
    by ``hint``. With ``synchronize=False`` a CUDA tensor is checked by an asynchronous device assert instead, which
    adds no host sync but names no environment."""
    if not synchronize and values.device.type == "cuda":
        torch._assert_async(torch.isfinite(values).all(), f"Non-finite {description}")
        return
    finite = torch.isfinite(values.reshape(values.shape[0], -1)).all(dim=1)
    if bool(finite.all()):
        return
    env_ids = torch.nonzero(~finite).flatten()
    shown = env_ids[:10].tolist()
    more = "" if env_ids.numel() <= len(shown) else f" (and {env_ids.numel() - len(shown)} more)"
    raise FloatingPointError(f"Non-finite {description} in envs {shown}{more}" + (f": {hint}" if hint else ""))


finite_check = FiniteCheckPluginConfig()

__all__ = ["FiniteCheckPlugin", "FiniteCheckPluginConfig", "finite_check", "raise_if_non_finite"]
