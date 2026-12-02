"""Component factories and encoders by name.

Upstream (WSmart-Route ``logic/src/models/subnets/factories/__init__.py``) exposed the factory classes as lazy
module attributes; models picked a factory class in code. Here the factories are also looked up by name, so a
configuration can say ``encoder: tgc``. The table is a plain dict filled at import time (so a lookup works without
importing any model package first); the MoE, MDAM and NAR factories import their encoders from other model packages
only when an encoder is built.

Attributes:
    COMPONENT_FACTORY_REGISTRY: Name -> factory class.
    register_component_factory: Add or replace a factory.
    get_component_factory: Instantiate a factory by name.
    list_component_factories: Registered names.
    create_encoder: Build an encoder by factory name.

Example:
    >>> encoder = create_encoder("tgc", n_heads=8, embed_dim=128, n_layers=2, n_sublayers=1)
"""

from __future__ import annotations

import warnings
from typing import Any

from torch import nn

from .....exceptions import ConfigurationError
from .attention import AttentionComponentFactory
from .base import NeuralComponentFactory
from .gac import GACComponentFactory
from .gcn import GCNComponentFactory
from .ggac import GGACComponentFactory
from .mdam import MDAMComponentFactory
from .mlp import MLPComponentFactory
from .moe import MoEComponentFactory
from .nar import NARComponentFactory
from .tgc import TGCComponentFactory

COMPONENT_FACTORY_REGISTRY: dict[str, type[NeuralComponentFactory]] = {
    "attention": AttentionComponentFactory,
    "gat": AttentionComponentFactory,
    "gac": GACComponentFactory,
    "gcn": GCNComponentFactory,
    "ggac": GGACComponentFactory,
    "mlp": MLPComponentFactory,
    "tgc": TGCComponentFactory,
    "moe": MoEComponentFactory,
    "mdam": MDAMComponentFactory,
    "nar": NARComponentFactory,
}


def register_component_factory(name: str, factory: type[NeuralComponentFactory]) -> None:
    """Add or replace a factory (a different class under an existing name warns).

    Args:
        name: Name (lower case).
        factory: Factory class.
    """
    key = name.lower()
    previous = COMPONENT_FACTORY_REGISTRY.get(key)
    if previous is not None and previous is not factory:
        warnings.warn(
            f"component factory {key!r} re-registered: {previous.__name__} replaced by {factory.__name__}",
            RuntimeWarning,
            stacklevel=2,
        )
    COMPONENT_FACTORY_REGISTRY[key] = factory


def list_component_factories() -> list[str]:
    """Registered factory names.

    Returns:
        Sorted names.
    """
    return sorted(COMPONENT_FACTORY_REGISTRY)


def get_component_factory(name: str, **kwargs: Any) -> NeuralComponentFactory:
    """Instantiate a factory by name.

    Args:
        name: Factory name (case-insensitive).
        kwargs: Factory constructor arguments (e.g. ``num_experts`` for ``"moe"``).

    Returns:
        The factory.

    Raises:
        ConfigurationError: For an unknown name.
    """
    factory = COMPONENT_FACTORY_REGISTRY.get(name.lower())
    if factory is None:
        raise ConfigurationError(f"Unknown component factory {name!r}; available: {list_component_factories()}")
    return factory(**kwargs)


def create_encoder(name: str, **kwargs: Any) -> nn.Module:
    """Build an encoder with the factory registered as ``name``.

    Args:
        name: Factory name.
        kwargs: Encoder configuration.

    Returns:
        The encoder.
    """
    return get_component_factory(name).create_encoder(**kwargs)


__all__ = [
    "COMPONENT_FACTORY_REGISTRY",
    "create_encoder",
    "get_component_factory",
    "list_component_factories",
    "register_component_factory",
]
