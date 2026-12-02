"""Registries of the NCO routing environments and instance generators.

Problem modules in :mod:`src.envs.routing` register themselves with the decorators below at import time.
:func:`src.envs.routing.load_all` imports every module of the package, so adding a problem means adding a
file: no shared list has to be edited.

Attributes:
    ROUTING_ENV_REGISTRY: Problem name -> environment class.
    ROUTING_GENERATOR_REGISTRY: Problem name -> instance generator class.
    register_routing_env: Class decorator ``@register_routing_env("tsp")``.
    register_routing_generator: Class decorator ``@register_routing_generator("tsp")``.

Example:
    >>> from src.envs.routing.registry import register_routing_env
    >>> @register_routing_env("my_problem")
    ... class MyProblemEnv(RoutingEnv): ...
"""

from __future__ import annotations

from typing import Any

from ...utils.registry import Registry

ROUTING_ENV_REGISTRY: Registry[Any] = Registry("NCORoutingEnv")
ROUTING_GENERATOR_REGISTRY: Registry[Any] = Registry("NCORoutingGenerator")

register_routing_env = ROUTING_ENV_REGISTRY.register
register_routing_generator = ROUTING_GENERATOR_REGISTRY.register

__all__ = [
    "ROUTING_ENV_REGISTRY",
    "ROUTING_GENERATOR_REGISTRY",
    "register_routing_env",
    "register_routing_generator",
]
