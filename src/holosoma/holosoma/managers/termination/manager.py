"""Termination manager for aggregating termination conditions."""

from __future__ import annotations

from collections.abc import ItemsView
from typing import Any

from holosoma.config_types.termination import TerminationManagerCfg
from holosoma.managers.called_terms import CalledTerms
from holosoma.utils.safe_torch_import import torch

from .base import TerminationTermBase


class TerminationManager:
    """Evaluate termination terms and aggregate reset/timeout flags.

    The termination manager runs the configured termination terms each
    step, combining their boolean outputs into ``reset`` and ``timeout``
    masks. Terms can be functions or subclasses of
    :class:`TerminationTermBase`, allowing environments to avoid
    duplicating termination logic.

    Parameters
    ----------
    cfg : TerminationManagerCfg
        Termination manager configuration describing available terms.
    env : Any
        Environment instance whose state is evaluated for termination.
    device : str
        Device identifier for tensors created in the manager.
    """

    def __init__(self, cfg: TerminationManagerCfg, env: Any, device: str):
        self.cfg = cfg
        self.env = env
        self.device = device
        self.logger = getattr(env, "logger", None)

        # Expose non-timeout / timeout termination masks so that downstream
        # consumers (e.g. adaptive motion sampling in MotionCommand) can
        # distinguish failure-triggered resets from timeouts.  This mirrors
        # IsaacLab's TerminationManager API which provides the same fields.
        # Keeping this here avoids duplicating termination logic in individual
        # command or reward terms and prevents synchronisation issues that
        # would arise from maintaining a parallel copy.
        self.terminated = torch.zeros(self.env.num_envs, dtype=torch.bool, device=self.device)
        self.time_outs = torch.zeros_like(self.terminated)

        self._terms = CalledTerms(cfg.terms, env, term_base=TerminationTermBase, context="termination term")

    def iter_terms(self) -> ItemsView[str, TerminationTermBase]:
        """Iterate over ``(name, instance)`` for the class terms."""
        return self._terms.instances.items()

    def check(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate termination terms.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            reset_flags, timeout_flags
        """
        reset_flags = torch.zeros(self.env.num_envs, dtype=torch.bool, device=self.device)
        timeout_flags = torch.zeros_like(reset_flags)

        for term_name, term, term_cfg in self._terms:
            result = term(self.env, **term_cfg.params)

            if result.dtype != torch.bool:
                raise TypeError(
                    f"Termination term '{term_name}' returned dtype {result.dtype}, expected torch.bool tensor."
                )

            if term_cfg.is_timeout:
                timeout_flags |= result
            else:
                reset_flags |= result

        self.terminated = reset_flags.clone()
        self.time_outs = timeout_flags.clone()
        return reset_flags, timeout_flags

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        """Reset stateful terms.

        Parameters
        ----------
        env_ids : torch.Tensor or None, optional
            Environment IDs to reset. If ``None``, reset all environments.
        """
        for instance in self._terms.instances.values():
            instance.reset(env_ids=env_ids)

        if env_ids is None:
            self.terminated.zero_()
            self.time_outs.zero_()
        else:
            self.terminated[env_ids] = False
            self.time_outs[env_ids] = False
