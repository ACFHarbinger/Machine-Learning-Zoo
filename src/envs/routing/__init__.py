"""Plain-torch routing environments for neural combinatorial optimisation (NCO).

Adapted from WSmart-Route ``logic/src/envs``. Every module of this package is imported by :func:`load_all`;
problem modules register their environment and generator classes with
:func:`~src.envs.routing.registry.register_routing_env` / ``register_routing_generator`` and their
:class:`~src.envs.routing.spec.ProblemSpec` in :data:`~src.envs.routing.spec.PROBLEMS`. Adding a problem
therefore means adding one module: no list here or anywhere else needs editing.

Attributes:
    load_all: Import every module of the package (fills the registries).
    get_env: Build an environment by name.
    get_generator: Build an instance generator by name.
    list_envs: Registered environment names.

Example:
    >>> from src.envs.routing import get_env
    >>> env = get_env("tsp", num_loc=10, seed=0)
    >>> td = env.reset(batch_size=[4])
"""

from __future__ import annotations

import importlib
import pkgutil
from typing import Any

from ...exceptions import ConfigurationError
from .base import RoutingEnvBase, as_batch_nodes
from .generators import Generator, RoutingGenerator
from .registry import (
    ROUTING_ENV_REGISTRY,
    ROUTING_GENERATOR_REGISTRY,
    register_routing_env,
    register_routing_generator,
)
from .routing import RoutingEnv
from .spec import PROBLEMS, ProblemSpec
from .utils import random_feasible_rollout, rollout_actions

_LOADED = False


def load_all() -> list[str]:
    """Import every module of :mod:`src.envs.routing` so their registrations run.

    Returns:
        Registered environment names (sorted).
    """
    global _LOADED
    if not _LOADED:
        for info in pkgutil.iter_modules(__path__):
            importlib.import_module(f"{__name__}.{info.name}")
        _LOADED = True
    return list_envs()


def list_envs() -> list[str]:
    """Registered environment names.

    Returns:
        Sorted names.
    """
    return sorted(ROUTING_ENV_REGISTRY.list_available())


def get_env(name: str, **kwargs: Any) -> RoutingEnvBase:
    """Build the environment registered as ``name``.

    Args:
        name: Environment name (e.g. ``"tsp"``, ``"cvrp"``, ``"op"``, ``"pctsp"``).
        kwargs: Constructor arguments (generator parameters such as ``num_loc`` and ``seed``, ``device``).

    Returns:
        The environment.

    Raises:
        ConfigurationError: If no environment of that name exists.
    """
    load_all()
    key = name.lower()
    if key not in ROUTING_ENV_REGISTRY.registry:
        raise ConfigurationError(f"Unknown routing environment {name!r}. Available: {list_envs()}")
    return ROUTING_ENV_REGISTRY.get(key)(**kwargs)


def get_generator(name: str, **kwargs: Any) -> Generator:
    """Build the instance generator registered as ``name``.

    Args:
        name: Problem name.
        kwargs: Generator parameters.

    Returns:
        The generator.

    Raises:
        ConfigurationError: If no generator of that name exists.
    """
    load_all()
    key = name.lower()
    if key not in ROUTING_GENERATOR_REGISTRY.registry:
        raise ConfigurationError(
            f"Unknown routing generator {name!r}. Available: {sorted(ROUTING_GENERATOR_REGISTRY.list_available())}"
        )
    return ROUTING_GENERATOR_REGISTRY.get(key)(**kwargs)


__all__ = [
    "PROBLEMS",
    "ROUTING_ENV_REGISTRY",
    "ROUTING_GENERATOR_REGISTRY",
    "Generator",
    "ProblemSpec",
    "RoutingEnv",
    "RoutingEnvBase",
    "RoutingGenerator",
    "as_batch_nodes",
    "get_env",
    "get_generator",
    "list_envs",
    "load_all",
    "random_feasible_rollout",
    "register_routing_env",
    "register_routing_generator",
    "rollout_actions",
]
