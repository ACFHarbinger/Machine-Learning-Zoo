"""NAR-GNN: non-autoregressive edge-heatmap policy with a plain-torch anisotropic GNN encoder.

Adapted from WSmart-Route ``logic/src/models/core/nargnn``, ``subnets/encoders/nargnn``, ``subnets/decoders/nar``
and ``subnets/factories/nar.py``.

Attributes:
    NARGNNPolicy: The policy (registered as ``"nco_nargnn"``).
    NARGNNEncoder, NARGNNNodeEncoder: Encoders.
    SimpleNARDecoder: Heatmap step decoder.
    SimplifiedEdgeEmbedding, GNNLayer, SimplifiedGNNEncoder, EdgeHeatmapGenerator: Graph blocks.
    NARComponentFactory: Component factory.

Example:
    >>> from src.models.nco.nargnn import NARGNNPolicy
    >>> policy = NARGNNPolicy(env_name="tsp", embed_dim=16, num_layers_graph_encoder=2)
"""

from __future__ import annotations

from .decoder import SimpleNARDecoder
from .encoder import NARGNNEncoder, NARGNNNodeEncoder
from .factory import NARComponentFactory, create_heatmap_decoder
from .graph import EdgeHeatmapGenerator, GNNLayer, SimplifiedEdgeEmbedding, SimplifiedGNNEncoder
from .policy import SUPPORTED_ENVS, NARGNNPolicy

__all__ = [
    "SUPPORTED_ENVS",
    "EdgeHeatmapGenerator",
    "GNNLayer",
    "NARComponentFactory",
    "NARGNNEncoder",
    "NARGNNNodeEncoder",
    "NARGNNPolicy",
    "SimpleNARDecoder",
    "SimplifiedEdgeEmbedding",
    "SimplifiedGNNEncoder",
    "create_heatmap_decoder",
]
