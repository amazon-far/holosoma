"""Terms called as ``term(env, **params)``, shared by the reward and termination managers."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from typing import Any, Generic, Protocol, TypeVar

from holosoma.managers.utils import resolve_callable


class _TermCfg(Protocol):
    @property
    def func(self) -> Any: ...

    @property
    def params(self) -> dict[str, Any]: ...


CfgT = TypeVar("CfgT", bound=_TermCfg)


class CalledTerms(Generic[CfgT]):
    """Terms configured under one ``terms`` mapping, each a function or a subclass of ``term_base``.

    Class terms are instantiated once with ``(term_cfg, env)``; both kinds are called as
    ``term(env, **term_cfg.params)``.

    Parameters
    ----------
    terms : Mapping[str, CfgT]
        Term configs by name, in call order.
    env : Any
        Task passed to class-term constructors.
    term_base : type
        Base class every class term must inherit from.
    context : str
        Term kind named in error messages, e.g. ``"reward term"``.

    Raises
    ------
    TypeError
        If a class term does not inherit from ``term_base``.
    """

    def __init__(self, terms: Mapping[str, CfgT], env: Any, *, term_base: type[Any], context: str) -> None:
        self.callables: dict[str, Callable[..., Any]] = {}
        """Every term by name, in call order: the function, or the class term's instance."""
        self.cfgs: dict[str, CfgT] = {}
        """Every term's config by name, in call order."""
        self.instances: dict[str, Any] = {}
        """Class terms by name."""

        for name, term_cfg in terms.items():
            resolved = resolve_callable(term_cfg.func, context=context)
            if isinstance(resolved, type):
                if not issubclass(resolved, term_base):
                    raise TypeError(f"Class-based {context} '{name}' must inherit from {term_base.__name__}.")
                resolved = self.instances[name] = resolved(term_cfg, env)
            self.callables[name] = resolved
            self.cfgs[name] = term_cfg

    def __iter__(self) -> Iterator[tuple[str, Callable[..., Any], CfgT]]:
        """Yield ``(name, term, term_cfg)`` in call order, reading each term's current config."""
        for name, term in self.callables.items():
            yield name, term, self.cfgs[name]
