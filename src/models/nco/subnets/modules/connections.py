"""Residual and hyper-connection wrappers.

Adapted from WSmart-Route ``logic/src/models/subnets/modules/connections.py``. The wrapped modules are the
zoo's :class:`~src.models.modules.skip_connection.SkipConnection` and
:mod:`~src.models.modules.hyper_connection` classes (identical algorithms). Differences from the zoo's own
``get_connection_module``: the ``"residual"`` alias, and ``expansion_rate`` is passed to the dynamic
hyper-connection as its ``n`` (upstream passed ``expansion_rate`` through, which that class does not accept).

Attributes:
    CONNECTION_TYPES: Accepted connection names.
    get_connection_module: Wrap a module in a residual or hyper connection.

Example:
    >>> layer = get_connection_module(nn.Linear(128, 128), 128, connection_type="skip")
"""

from __future__ import annotations

from typing import Any

from torch import nn

from .....exceptions import ConfigurationError
from ....modules.hyper_connection import DynamicHyperConnection, StaticHyperConnection
from ....modules.skip_connection import SkipConnection

CONNECTION_TYPES = ("skip", "residual", "static_hyper", "dynamic_hyper")


def get_connection_module(module: nn.Module, embed_dim: int, connection_type: str = "skip", **kwargs: Any) -> nn.Module:
    """Wrap ``module`` in a connection.

    Args:
        module: Module to wrap (attention, feed-forward, ...).
        embed_dim: Feature dimension.
        connection_type: ``"skip"`` / ``"residual"`` (``x + f(x)``), ``"static_hyper"`` or ``"dynamic_hyper"``
            (inputs ``[..., embed_dim, expansion_rate]``).
        kwargs: ``expansion_rate`` (default 4) for the hyper connections.

    Returns:
        The wrapped module.

    Raises:
        ConfigurationError: For an unknown connection type.
    """
    if connection_type in {"skip", "residual"}:
        return SkipConnection(module)
    expansion_rate = int(kwargs.get("expansion_rate", kwargs.get("n", 4)))
    if connection_type == "static_hyper":
        return StaticHyperConnection(module, embed_dim, expansion_rate=expansion_rate)
    if connection_type == "dynamic_hyper":
        return DynamicHyperConnection(module, embed_dim, n=expansion_rate)
    raise ConfigurationError(f"Unknown connection type: {connection_type}. Available: {CONNECTION_TYPES}")


__all__ = [
    "CONNECTION_TYPES",
    "DynamicHyperConnection",
    "SkipConnection",
    "StaticHyperConnection",
    "get_connection_module",
]
