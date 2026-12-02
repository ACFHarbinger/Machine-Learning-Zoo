"""Name registries of the embedding modules.

Every embedding family has a dict ``name -> class`` filled by a decorator; ``get_*`` builds an instance and
raises :class:`~src.exceptions.ConfigurationError` for an unknown name. Adding an embedding for a new problem
means decorating its class; nothing else changes.

Attributes:
    INIT_EMBEDDING_REGISTRY, CONTEXT_EMBEDDING_REGISTRY, STATE_EMBEDDING_REGISTRY, EDGE_EMBEDDING_REGISTRY,
    DYNAMIC_EMBEDDING_REGISTRY, POSITIONAL_EMBEDDING_REGISTRY: The registries.
    register_embedding: Class decorator ``register_embedding(registry, *names)``.
    build_embedding: Instantiate a registered class.

Example:
    >>> @register_embedding(INIT_EMBEDDING_REGISTRY, "my_problem")
    ... class MyInit(nn.Module): ...
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeVar

from torch import nn

from .....exceptions import ConfigurationError

INIT_EMBEDDING_REGISTRY: dict[str, type[nn.Module]] = {}
CONTEXT_EMBEDDING_REGISTRY: dict[str, type[nn.Module]] = {}
STATE_EMBEDDING_REGISTRY: dict[str, type[nn.Module]] = {}
EDGE_EMBEDDING_REGISTRY: dict[str, type[nn.Module]] = {}
DYNAMIC_EMBEDDING_REGISTRY: dict[str, type[nn.Module]] = {}
POSITIONAL_EMBEDDING_REGISTRY: dict[str, type[nn.Module]] = {}

ModuleT = TypeVar("ModuleT", bound=type[nn.Module])


def register_embedding(registry: dict[str, type[nn.Module]], *names: str) -> Callable[[ModuleT], ModuleT]:
    """Register a class under one or more names.

    Args:
        registry: Target registry.
        names: Names (lower case).

    Returns:
        Class decorator.
    """

    def wrapper(cls: ModuleT) -> ModuleT:
        for name in names:
            registry[name.lower()] = cls
        return cls

    return wrapper


def build_embedding(registry: dict[str, type[nn.Module]], kind: str, name: str, **kwargs: Any) -> nn.Module:
    """Instantiate ``registry[name]``.

    Args:
        registry: Registry.
        kind: Family name for the error message.
        name: Registered name.
        kwargs: Constructor arguments.

    Returns:
        The module.

    Raises:
        ConfigurationError: For an unknown name.
    """
    key = name.lower()
    if key not in registry:
        raise ConfigurationError(f"Unknown {kind} embedding: {name}. Available: {sorted(registry)}")
    return registry[key](**kwargs)


__all__ = [
    "CONTEXT_EMBEDDING_REGISTRY",
    "DYNAMIC_EMBEDDING_REGISTRY",
    "EDGE_EMBEDDING_REGISTRY",
    "INIT_EMBEDDING_REGISTRY",
    "POSITIONAL_EMBEDDING_REGISTRY",
    "STATE_EMBEDDING_REGISTRY",
    "build_embedding",
    "register_embedding",
]
