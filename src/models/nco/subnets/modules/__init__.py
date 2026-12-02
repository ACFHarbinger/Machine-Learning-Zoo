"""Building blocks of the NCO models (attention, normalization, graph layers, connections).

Adapted from WSmart-Route ``logic/src/models/subnets/modules``. Multi-head self-attention and the
skip/hyper connections are the zoo's own modules (identical algorithms), re-exported here.

Attributes:
    ActivationConfig, NormalizationConfig: Layer configurations.
    ActivationFunction, Normalization, FeedForward: Basic layers.
    MultiHeadAttention: Zoo self-attention (``forward(q, h=None, mask=None)``, mask True = blocked).
    MultiHeadCrossAttention: Cross-attention (mask True = blocked).
    MultiHeadFlashAttention: SDPA multi-head attention (mask True = blocked).
    SparseDispatcher, MoE, MoEFeedForward, PointerAttnMoE: Sparsely-gated mixture of experts.
    SkipConnection, StaticHyperConnection, DynamicHyperConnection, get_connection_module: Connections.
    GraphConvolution, GatedGraphConvolution, EfficientGraphConvolution: Graph layers (plain torch).
    MessagePassingLayer, MPNNEncoder: Message passing with edge updates (plain torch).
    GraphBatch, get_distance_matrix, sparsify_graph, get_full_graph_edge_index, scatter_reduce_rows: Graph ops.
    SubproblemAdapter, SubproblemMapping: Subproblem adapter base.
"""

from __future__ import annotations

from ....attention.multi_head_attention import MultiHeadAttention
from .activation import ActivationFunction
from .adapter_base import SubproblemAdapter, SubproblemMapping
from .configs import NORM_EPSILON, ActivationConfig, NormalizationConfig
from .connections import (
    CONNECTION_TYPES,
    DynamicHyperConnection,
    SkipConnection,
    StaticHyperConnection,
    get_connection_module,
)
from .cross_attention import MultiHeadCrossAttention
from .efficient_graph_convolution import EGC_AGGREGATORS, EfficientGraphConvolution, gcn_norm
from .feed_forward import FeedForward
from .flash_attention import MultiHeadFlashAttention
from .gated_graph_convolution import GatedGraphConvolution
from .graph_convolution import GraphConvolution
from .graph_ops import GraphBatch, get_distance_matrix, get_full_graph_edge_index, scatter_reduce_rows, sparsify_graph
from .moe_dispatcher import SparseDispatcher
from .moe_feed_forward import MoEFeedForward
from .moe_layer import MoE
from .mpnn import MessagePassingLayer, MPNNEncoder
from .normalization import Normalization
from .pointer_attn_moe import PointerAttnMoE

__all__ = [
    "CONNECTION_TYPES",
    "EGC_AGGREGATORS",
    "NORM_EPSILON",
    "ActivationConfig",
    "ActivationFunction",
    "DynamicHyperConnection",
    "EfficientGraphConvolution",
    "FeedForward",
    "GatedGraphConvolution",
    "GraphBatch",
    "GraphConvolution",
    "MPNNEncoder",
    "MessagePassingLayer",
    "MoE",
    "MoEFeedForward",
    "MultiHeadAttention",
    "MultiHeadCrossAttention",
    "MultiHeadFlashAttention",
    "Normalization",
    "NormalizationConfig",
    "PointerAttnMoE",
    "SkipConnection",
    "SparseDispatcher",
    "StaticHyperConnection",
    "SubproblemAdapter",
    "SubproblemMapping",
    "gcn_norm",
    "get_connection_module",
    "get_distance_matrix",
    "get_full_graph_edge_index",
    "scatter_reduce_rows",
    "sparsify_graph",
]
