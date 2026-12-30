"""Term collections shared by the managers.

``StagedTerms`` holds the setup, episode and step terms of the command, randomization and curriculum managers;
``CalledTerms`` holds the terms the reward and termination managers call as ``term(env, **params)``.
"""

from __future__ import annotations

from collections.abc import Callable, ItemsView, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any, Generic, Literal, Protocol, TypeVar

from loguru import logger

from holosoma.managers.utils import resolve_term

Stage = Literal["setup", "episode_start", "episode_end", "step"]
STAGES: tuple[Stage, ...] = ("setup", "episode_start", "episode_end", "step")


@dataclass
class _ClassTerm:
    instance: Any
    stages: set[Stage] = field(default_factory=set)


class StagedTerms:
    """Terms configured under ``setup_terms``, ``episode_start_terms`` or ``episode_end_terms``, and ``step_terms``.

    Each term is a function or a subclass of ``term_base``. A class listed under several stages is one
    shared instance. :meth:`classes` yields a stage's class terms in the order they were first listed and
    :meth:`functions` its function terms in config order; managers run the class terms first.

    Parameters
    ----------
    cfg : Any
        Manager config with a ``<stage>_terms`` mapping for each of its stages; stages it lacks have no terms.
    env : Any
        Task passed to class-term constructors.
    term_base : type
        Base class every class term must inherit from.
    context : str
        Term kind named in error messages, e.g. ``"command term"``.
    owner : Any
        Manager assigned to each class term's ``manager`` attribute.

    Raises
    ------
    TypeError
        If a class term does not inherit from ``term_base``.
    ValueError
        If one name is listed with different implementations.
    """

    def __init__(
        self,
        cfg: Any,
        env: Any,
        *,
        term_base: type[Any],
        context: str,
        owner: Any,
    ) -> None:
        self._class_terms: dict[str, _ClassTerm] = {}
        self._functions: dict[Stage, list[tuple[str, Callable[..., Any], Any]]] = {stage: [] for stage in STAGES}
        self._function_names: set[str] = set()
        self.context = context
        self.instances: dict[str, Any] = {}
        """Class terms by name, in the order they were first listed."""

        for stage in STAGES:
            for name, term_cfg in getattr(cfg, f"{stage}_terms", {}).items():
                resolved = resolve_term(name, term_cfg.func, term_base=term_base, context=context)
                if isinstance(resolved, type):
                    self._add_class(name, resolved, term_cfg, stage, env, context, owner)
                else:
                    self._add_function(name, resolved, term_cfg, stage, context)

    def _add_class(
        self,
        name: str,
        term_class: type[Any],
        term_cfg: Any,
        stage: Stage,
        env: Any,
        context: str,
        owner: Any,
    ) -> None:
        if name in self._function_names:
            raise ValueError(f"{context.capitalize()} '{name}' is listed as both a function and a class.")
        entry = self._class_terms.get(name)
        if entry is None:
            instance: Any = term_class(term_cfg, env)
            instance.manager = owner
            entry = self._class_terms[name] = _ClassTerm(instance)
            self.instances[name] = instance
        elif type(entry.instance) is not term_class:
            raise ValueError(
                f"{context.capitalize()} '{name}' is listed with conflicting classes "
                f"{type(entry.instance).__name__} and {term_class.__name__}."
            )
        entry.stages.add(stage)

    def _add_function(self, name: str, func: Callable[..., Any], term_cfg: Any, stage: Stage, context: str) -> None:
        if name in self._class_terms:
            raise ValueError(f"{context.capitalize()} '{name}' is listed as both a function and a class.")
        self._function_names.add(name)
        self._functions[stage].append((name, func, term_cfg))

    def classes(self, stage: Stage) -> Iterator[tuple[str, Any]]:
        """Yield ``(name, instance)`` for the class terms that run in ``stage``."""
        for name, entry in self._class_terms.items():
            if stage in entry.stages:
                yield name, entry.instance

    def functions(self, stage: Stage) -> list[tuple[str, Callable[..., Any], Any]]:
        """Return ``(name, function, term_cfg)`` for the function terms listed under ``stage``."""
        return self._functions[stage]


TermT = TypeVar("TermT")


class StagedTermsManager(Generic[TermT]):
    """Manager mixin: look up, iterate and checkpoint the class terms of the manager's ``staged_terms``."""

    staged_terms: StagedTerms

    def get_term(self, term_name: str) -> TermT | None:
        """Return the class term named ``term_name``, or ``None`` if there is none."""
        return self.staged_terms.instances.get(term_name)

    def iter_terms(self) -> ItemsView[str, TermT]:
        """Iterate over ``(name, instance)`` for the class terms."""
        return self.staged_terms.instances.items()

    def state_dict(self) -> dict[str, dict[str, Any]]:
        """Collect checkpoint state from class terms by name; terms without ``state_dict`` or with no state are left
        out."""
        return {
            name: state
            for name, term in self.staged_terms.instances.items()
            if callable(getattr(term, "state_dict", None)) and (state := term.state_dict())
        }

    def load_state_dict(self, state: Mapping[str, dict[str, Any]]) -> None:
        """Restore term state returned by :meth:`state_dict`; state for an unknown term is ignored with a warning."""
        for name, term_state in state.items():
            term = self.staged_terms.instances.get(name)
            if term is None or not callable(getattr(term, "load_state_dict", None)):
                logger.warning(f"Checkpoint has state for unknown {self.staged_terms.context} '{name}'; ignoring it.")
                continue
            term.load_state_dict(term_state)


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
            resolved = resolve_term(name, term_cfg.func, term_base=term_base, context=context)
            if isinstance(resolved, type):
                resolved = self.instances[name] = resolved(term_cfg, env)
            self.callables[name] = resolved
            self.cfgs[name] = term_cfg

    def __iter__(self) -> Iterator[tuple[str, Callable[..., Any], CfgT]]:
        """Yield ``(name, term, term_cfg)`` in call order, reading each term's current config."""
        for name, term in self.callables.items():
            yield name, term, self.cfgs[name]
