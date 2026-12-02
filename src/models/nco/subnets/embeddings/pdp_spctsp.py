"""Embeddings of the PDP and SPCTSP environments (:mod:`src.envs.routing.pdp`, :mod:`src.envs.routing.spctsp`).

Upstream (WSmart-Route ``logic/src/models/subnets/embeddings``) registers no embedding for either problem, so a
model built for them could not be constructed there. The port registers the closest existing classes and adds no
new input features:

* ``"pdp"``: the TSP classes (customer coordinates, depot coordinates, current-node step context, distance edges).
  The pickup/delivery pairing is not an input feature; the environment's action mask enforces it.
* ``"spctsp"``: the PCTSP classes (coordinates, *deterministic* (expected) prize and penalty; step context = prize
  still required). The stochastic prize is never an input, because it is revealed only when a customer is
  visited; the prize collected so far (which is stochastic) enters through the remaining-prize context.

This module is imported by the model subpackages that support these problems. To make the registrations
unconditional, ``src/models/nco/subnets/embeddings/__init__.py`` should import it (see the integration notes).

Attributes:
    PDPInitEmbedding, PDPContextEmbedder, PDPState: PDP classes (TSP behaviour).
    SPCTSPInitEmbedding, SPCTSPContextEmbedder, SPCTSPState: SPCTSP classes (PCTSP behaviour).

Example:
    >>> from src.models.nco.subnets.embeddings import get_init_embedding
    >>> import src.models.nco.subnets.embeddings.pdp_spctsp  # noqa: F401
    >>> get_init_embedding("pdp", embed_dim=16)
"""

from __future__ import annotations

from .context import PCTSPContextEmbedder, TSPContextEmbedder
from .edges import TSPEdgeEmbedding
from .init import PCTSPInitEmbedding, TSPInitEmbedding
from .registry import (
    CONTEXT_EMBEDDING_REGISTRY,
    EDGE_EMBEDDING_REGISTRY,
    INIT_EMBEDDING_REGISTRY,
    STATE_EMBEDDING_REGISTRY,
    register_embedding,
)
from .state import PCTSPState, TSPState


@register_embedding(INIT_EMBEDDING_REGISTRY, "pdp")
class PDPInitEmbedding(TSPInitEmbedding):
    """PDP: coordinates only (as TSP)."""


@register_embedding(CONTEXT_EMBEDDING_REGISTRY, "pdp")
class PDPContextEmbedder(TSPContextEmbedder):
    """PDP: current node embedding (as TSP)."""

    init_embedding_cls = PDPInitEmbedding


@register_embedding(STATE_EMBEDDING_REGISTRY, "pdp")
class PDPState(TSPState):
    """PDP: current node embedding only (as TSP)."""


@register_embedding(INIT_EMBEDDING_REGISTRY, "spctsp")
class SPCTSPInitEmbedding(PCTSPInitEmbedding):
    """SPCTSP: coordinates, deterministic (expected) prize and penalty (as PCTSP)."""


@register_embedding(CONTEXT_EMBEDDING_REGISTRY, "spctsp")
class SPCTSPContextEmbedder(PCTSPContextEmbedder):
    """SPCTSP: current node embedding and prize still required (as PCTSP)."""

    init_embedding_cls = SPCTSPInitEmbedding


@register_embedding(STATE_EMBEDDING_REGISTRY, "spctsp")
class SPCTSPState(PCTSPState):
    """SPCTSP: prize still required (as PCTSP)."""


register_embedding(EDGE_EMBEDDING_REGISTRY, "pdp", "spctsp")(TSPEdgeEmbedding)

__all__ = [
    "PDPContextEmbedder",
    "PDPInitEmbedding",
    "PDPState",
    "SPCTSPContextEmbedder",
    "SPCTSPInitEmbedding",
    "SPCTSPState",
]
