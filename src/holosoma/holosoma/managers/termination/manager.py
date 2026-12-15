"""Termination manager for aggregating termination conditions."""

from __future__ import annotations

import importlib
from collections.abc import Iterable
from typing import Any

from holosoma.config_types.termination import TerminationManagerCfg, TerminationTermCfg
from holosoma.utils.safe_torch_import import torch

from .base import TIMEOUT_REASON, TerminationTermBase


class TerminationManager:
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

        self._term_funcs: dict[str, Any] = {}
        self._term_instances: dict[str, TerminationTermBase] = {}
        self._term_names: list[str] = []
        self._term_cfgs: list[TerminationTermCfg] = []

        # Rows reset since the last check, so terminated/time_outs report an ended episode to its reset only once.
        self._reset_since_check = torch.ones(self.env.num_envs, dtype=torch.bool, device=self.device)

        self._initialize_terms()

    def _initialize_terms(self) -> None:
        for term_name, term_cfg in self.cfg.terms.items():
            func = self._resolve_function(term_cfg.func)

            if isinstance(func, type) and issubclass(func, TerminationTermBase):
                instance = func(term_cfg, self.env)
                self._term_instances[term_name] = instance
            else:
                self._term_funcs[term_name] = func

            self._term_names.append(term_name)
            self._term_cfgs.append(term_cfg)

    def _resolve_function(self, func: Any | str) -> Any:
        if isinstance(func, str):
            if ":" not in func:
                raise ValueError(f"Function string must be in format 'module:function', got: {func}")

            module_path, func_name = func.split(":", 1)
            try:
                module = importlib.import_module(module_path)
                return getattr(module, func_name)
            except (ImportError, AttributeError) as exc:
                raise ValueError(f"Failed to import termination function '{func}': {exc}") from exc
        return func

    @property
    def has_terms(self) -> bool:
        """Whether this manager evaluates any configured termination terms."""
        return bool(self._term_names)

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
        for term_name, term_cfg in zip(self._term_names, self._term_cfgs, strict=False):
            if term_name in self._term_instances:
                result = self._term_instances[term_name](self.env, **term_cfg.params)
            else:
                result = self._term_funcs[term_name](self.env, **term_cfg.params)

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

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        """Reset stateful terms.

        Parameters
        ----------
        env_ids : torch.Tensor or None, optional
            Environment IDs to reset. If ``None``, reset all environments.
        """
        for instance in self._term_instances.values():
            instance.reset(env_ids=env_ids)

        if env_ids is None:
            self._reset_since_check.fill_(True)
        else:
            self._reset_since_check[env_ids] = True
