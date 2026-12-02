"""Declarative problem specifications and their registry.

Adapted from WSmart-Route ``logic/src/envs/spec.py``. Each problem module registers its
:class:`ProblemSpec` in :data:`PROBLEMS` at import time; :func:`src.envs.routing.load_all` imports them all, so
the registry needs no hard-coded table of targets.

Attributes:
    ProblemSpec: Frozen description of one problem (objective, metrics, env class target).
    ProblemRegistry: Name -> :class:`ProblemSpec` mapping.
    PROBLEMS: The global registry instance.
    import_target: Resolve a ``"package.module:Attribute"`` string.

Example:
    >>> from src.envs.routing import load_all
    >>> from src.envs.routing.spec import PROBLEMS
    >>> _ = load_all()
    >>> PROBLEMS["tsp"].get_env(num_loc=5).name
    'tsp'
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ...exceptions import ConfigurationError


def import_target(target: str) -> Any:
    """Import ``"package.module:Attribute"`` and return the attribute.

    Args:
        target: Import target string.

    Returns:
        The resolved attribute.

    Raises:
        ConfigurationError: If the string has no ``:`` separator.
    """
    module_name, sep, attr = target.partition(":")
    if not sep:
        raise ConfigurationError(f"Import target must look like 'module:Attribute', got {target!r}")
    return getattr(importlib.import_module(module_name), attr)


@dataclass(frozen=True)
class ProblemSpec:
    """Declarative specification of a routing problem.

    Attributes:
        name: Canonical problem identifier (e.g. ``"tsp"``).
        objective: Objective function over physical outcomes.
        constraints: Resource constraints of the problem.
        repair: Optional repair operator for infeasible tours.
        metrics: Metric names reported by the problem's ``evaluate_tour``.
        env_target: Lazy import target of the environment class.
        features: Optional feature specification for embeddings.
        expand_pool: Whether visiting customers is optional (OP, PCTSP) rather than mandatory (TSP, CVRP).
    """

    name: str
    objective: Callable[..., Any]
    constraints: tuple[Any, ...] = ()
    repair: Callable[[Any, Any], Any] | None = None
    metrics: tuple[str, ...] = ()
    env_target: str = ""
    features: Any | None = None
    expand_pool: bool = True

    def get_env_class(self) -> type[Any]:
        """Resolve the environment class.

        Returns:
            The environment class.

        Raises:
            ConfigurationError: If the spec has no ``env_target``.
        """
        if not self.env_target:
            raise ConfigurationError(f"No env_target specified for ProblemSpec '{self.name}'.")
        return import_target(self.env_target)

    def get_env(self, **kwargs: Any) -> Any:
        """Instantiate the environment of this problem.

        Args:
            kwargs: Environment constructor arguments.

        Returns:
            The environment instance.
        """
        return self.get_env_class()(**kwargs)


class ProblemRegistry:
    """Registry mapping problem names to :class:`ProblemSpec` instances."""

    def __init__(self) -> None:
        """Create an empty registry."""
        self._specs: dict[str, ProblemSpec] = {}

    def register(self, spec: ProblemSpec) -> ProblemSpec:
        """Register a problem specification.

        Args:
            spec: Specification to register (keyed by ``spec.name.lower()``).

        Returns:
            The registered spec (so the call can be used inline).
        """
        self._specs[spec.name.lower()] = spec
        return spec

    def get(self, name: str) -> ProblemSpec:
        """Return the specification called ``name``, importing every problem module on a miss.

        Args:
            name: Problem name (case-insensitive).

        Returns:
            The specification.

        Raises:
            ConfigurationError: If no problem of that name exists.
        """
        key = name.lower()
        if key not in self._specs:
            from . import load_all

            load_all()
        if key not in self._specs:
            raise ConfigurationError(f"Unknown problem specification: {name!r}. Available: {sorted(self._specs)}")
        return self._specs[key]

    def __contains__(self, name: object) -> bool:
        """Return whether ``name`` is registered (without importing).

        Args:
            name: Problem name.

        Returns:
            True when registered.
        """
        return isinstance(name, str) and name.lower() in self._specs

    def __getitem__(self, name: str) -> ProblemSpec:
        """Alias of :meth:`get`.

        Args:
            name: Problem name.

        Returns:
            The specification.
        """
        return self.get(name)

    def keys(self) -> list[str]:
        """Registered problem names.

        Returns:
            Sorted names.
        """
        return sorted(self._specs)

    def values(self) -> list[ProblemSpec]:
        """Registered specifications.

        Returns:
            Specifications sorted by name.
        """
        return [self._specs[k] for k in self.keys()]

    def items(self) -> list[tuple[str, ProblemSpec]]:
        """Registered ``(name, spec)`` pairs.

        Returns:
            Pairs sorted by name.
        """
        return [(k, self._specs[k]) for k in self.keys()]


PROBLEMS = ProblemRegistry()

__all__ = ["PROBLEMS", "ProblemRegistry", "ProblemSpec", "import_target"]
