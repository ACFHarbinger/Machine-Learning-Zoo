"""Embeddings of the NCO models, registered by problem name.

Adapted from WSmart-Route ``logic/src/models/subnets/embeddings`` (see each module for the mapping). Every
family has a registry and a builder:

==========================  =============================  =========================================
family                      builder                        registered names
==========================  =============================  =========================================
init (node) embeddings      :func:`get_init_embedding`     tsp, cvrp, op, pctsp, pdp, spctsp, op_required
context embedders           :func:`get_context_embedding`  tsp, cvrp, op, pctsp, pdp, spctsp, op_required
state embeddings            :func:`get_state_embedding`    tsp, cvrp, op, pctsp, pdp, spctsp, op_required
edge embeddings             :func:`get_edge_embedding`     tsp, cvrp, op, pctsp, pdp, spctsp, op_required, none
dynamic key/value updates   :func:`get_dynamic_embedding`  static, dynamic
positional embeddings       :func:`pos_init_embedding`     APE, CPE
==========================  =============================  =========================================

A new problem registers its classes with ``@register_embedding(INIT_EMBEDDING_REGISTRY, "<env name>")``.

Attributes:
    get_init_embedding, get_context_embedding, get_state_embedding, get_edge_embedding,
    get_dynamic_embedding: Builders.
"""

from __future__ import annotations

from typing import Any

from torch import nn

from . import pdp_spctsp as pdp_spctsp  # registers the pdp/spctsp embeddings
from .context import (
    ContextEmbedder,
    CVRPContextEmbedder,
    GenericContextEmbedder,
    OPContextEmbedder,
    PCTSPContextEmbedder,
    RoutingContextEmbedder,
    TSPContextEmbedder,
)
from .edges import EdgeEmbedding, NoEdgeEmbedding, TSPEdgeEmbedding
from .init import CVRPInitEmbedding, OPInitEmbedding, PCTSPInitEmbedding, RoutingInitEmbedding, TSPInitEmbedding
from .positional import AbsolutePositionalEmbedding, CyclicPositionalEmbedding, pos_init_embedding
from .registry import (
    CONTEXT_EMBEDDING_REGISTRY,
    DYNAMIC_EMBEDDING_REGISTRY,
    EDGE_EMBEDDING_REGISTRY,
    INIT_EMBEDDING_REGISTRY,
    POSITIONAL_EMBEDDING_REGISTRY,
    STATE_EMBEDDING_REGISTRY,
    build_embedding,
    register_embedding,
)
from .state import CVRPState, EnvState, OPState, PCTSPState, TSPState
from .static import DynamicEmbedding, StaticEmbedding


def get_init_embedding(env_name: str, embed_dim: int = 128, **kwargs: Any) -> nn.Module:
    """Initial node embedding of a problem.

    Args:
        env_name: Problem name.
        embed_dim: Embedding dimension.
        kwargs: Constructor arguments.

    Returns:
        Module ``td -> [B, N + 1, embed_dim]``.
    """
    return build_embedding(INIT_EMBEDDING_REGISTRY, "init", env_name, embed_dim=embed_dim, **kwargs)


def get_context_embedding(env_name: str, embed_dim: int = 128, **kwargs: Any) -> nn.Module:
    """Context embedder of a problem.

    Args:
        env_name: Problem name.
        embed_dim: Embedding dimension.
        kwargs: Constructor arguments.

    Returns:
        Module (``forward(td)`` init embeddings, ``forward(embeddings, state)`` step context ``[B, 1, E]``).
    """
    return build_embedding(CONTEXT_EMBEDDING_REGISTRY, "context", env_name, embed_dim=embed_dim, **kwargs)


def get_state_embedding(env_name: str, embed_dim: int = 128, **kwargs: Any) -> nn.Module:
    """State embedding of a problem.

    Args:
        env_name: Problem name.
        embed_dim: Embedding dimension.
        kwargs: Constructor arguments.

    Returns:
        Module ``(embeddings, td) -> [B, embed_dim]``.
    """
    return build_embedding(STATE_EMBEDDING_REGISTRY, "state", env_name, embed_dim=embed_dim, **kwargs)


def get_edge_embedding(env_name: str, embed_dim: int = 128, **kwargs: Any) -> nn.Module:
    """Edge embedding of a problem.

    Args:
        env_name: Problem name or ``"none"``.
        embed_dim: Edge embedding dimension.
        kwargs: Constructor arguments.

    Returns:
        Module ``(td, init_embeddings) -> GraphBatch``.
    """
    return build_embedding(EDGE_EMBEDDING_REGISTRY, "edge", env_name, embed_dim=embed_dim, **kwargs)


def get_dynamic_embedding(name: str = "static", **kwargs: Any) -> nn.Module:
    """Dynamic key/value update module.

    Args:
        name: ``"static"`` or ``"dynamic"``.
        kwargs: Constructor arguments.

    Returns:
        Module ``td -> (glimpse_key, glimpse_val, logit_key)``.
    """
    return build_embedding(DYNAMIC_EMBEDDING_REGISTRY, "dynamic", name, **kwargs)


__all__ = [
    "CONTEXT_EMBEDDING_REGISTRY",
    "DYNAMIC_EMBEDDING_REGISTRY",
    "EDGE_EMBEDDING_REGISTRY",
    "INIT_EMBEDDING_REGISTRY",
    "POSITIONAL_EMBEDDING_REGISTRY",
    "STATE_EMBEDDING_REGISTRY",
    "AbsolutePositionalEmbedding",
    "CVRPContextEmbedder",
    "CVRPInitEmbedding",
    "CVRPState",
    "ContextEmbedder",
    "CyclicPositionalEmbedding",
    "DynamicEmbedding",
    "EdgeEmbedding",
    "EnvState",
    "GenericContextEmbedder",
    "NoEdgeEmbedding",
    "OPContextEmbedder",
    "OPInitEmbedding",
    "OPState",
    "PCTSPContextEmbedder",
    "PCTSPInitEmbedding",
    "PCTSPState",
    "RoutingContextEmbedder",
    "RoutingInitEmbedding",
    "StaticEmbedding",
    "TSPContextEmbedder",
    "TSPEdgeEmbedding",
    "TSPInitEmbedding",
    "TSPState",
    "get_context_embedding",
    "get_dynamic_embedding",
    "get_edge_embedding",
    "get_init_embedding",
    "get_state_embedding",
    "pos_init_embedding",
    "register_embedding",
]
