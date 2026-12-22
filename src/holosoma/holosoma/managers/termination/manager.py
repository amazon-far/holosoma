"""Termination manager for aggregating termination conditions."""

from __future__ import annotations

from collections.abc import ItemsView, Iterable
from typing import Any

from holosoma.config_types.termination import TerminationManagerCfg
from holosoma.managers.called_terms import CalledTerms
from holosoma.managers.utils import LegacyResetAlias
from holosoma.utils.safe_torch_import import torch

from .base import TIMEOUT_REASON, TerminationTermBase


class TerminationManager(LegacyResetAlias):
    """Evaluate termination terms and request the episode ends they flag.

    The termination manager runs the configured termination terms each
    step and submits each term's flags with its reasons to
    ``env.request_episode_end``. Terms can be functions or subclasses of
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

        # Rows reset since the last check, so terminated/time_outs report an ended episode to its reset only once.
        self._reset_since_check = torch.ones(self.env.num_envs, dtype=torch.bool, device=self.device)

        self._terms = CalledTerms(cfg.terms, env, term_base=TerminationTermBase, context="termination term")

    def iter_terms(self) -> ItemsView[str, TerminationTermBase]:
        """Iterate over ``(name, instance)`` for the class terms."""
        return self._terms.instances.items()

    @property
    def has_terms(self) -> bool:
        """Whether this manager evaluates any configured termination terms."""
        return bool(self._terms.cfgs)

    @property
    def time_outs(self) -> torch.Tensor:
        """IsaacLab-style alias: ``env.time_out_buf`` without the envs reset since the last check."""
        return self.env.time_out_buf & ~self._reset_since_check

    @property
    def terminated(self) -> torch.Tensor:
        """IsaacLab-style alias: envs a request without ``TIMEOUT_REASON`` ended, without those reset since.

        An env that also timed out on that frame is in both this and :attr:`time_outs`.
        """
        return self.env._terminated_buf & ~self._reset_since_check

    def check(self) -> None:
        """Evaluate termination terms and submit each term's flags to ``env.request_episode_end``.

        A term returns a bool mask, or a dict from reason to bool mask to pick each episode's reason. With
        ``is_timeout``, every episode the term ends also gets ``TIMEOUT_REASON``.
        """
        self._reset_since_check.zero_()
        for term_name, term, term_cfg in self._terms:
            result = term(self.env, **term_cfg.params)

            timeout = (TIMEOUT_REASON,) if term_cfg.is_timeout else ()
            outcomes: Iterable[tuple[str | None, torch.Tensor]] = (
                result.items() if isinstance(result, dict) else [(None, result)]
            )
            for reason, mask in outcomes:
                if mask.dtype != torch.bool:
                    raise TypeError(
                        f"Termination term '{term_name}' returned dtype {mask.dtype}, expected torch.bool tensor."
                    )
                self.env.request_episode_end(mask, reasons=timeout if reason is None else (reason, *timeout))

    def on_episode_start(self, env_ids: torch.Tensor | None = None) -> None:
        """Reset stateful terms and clear the termination flags when episodes start in ``env_ids``.

        Parameters
        ----------
        env_ids : torch.Tensor or None, optional
            Environments starting new episodes. If ``None``, all environments.
        """
        for instance in self._terms.instances.values():
            instance.on_episode_start(env_ids=env_ids)

        if env_ids is None:
            self._reset_since_check.fill_(True)
        else:
            self._reset_since_check[env_ids] = True
