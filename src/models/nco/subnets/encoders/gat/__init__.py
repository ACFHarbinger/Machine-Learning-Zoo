"""Graph attention encoder.

Adapted from WSmart-Route ``logic/src/models/subnets/encoders/gat``.

Attributes:
    GraphAttentionEncoder: Stack of transformer encoder layers.
    GATMultiHeadAttentionLayer: One layer.
    GATFeedForwardSubLayer: Feed-forward sublayer.
"""

from __future__ import annotations

from .encoder import GraphAttentionEncoder
from .gat_feed_forward_sublayer import GATFeedForwardSubLayer
from .gat_multi_head_attention_layer import GATMultiHeadAttentionLayer

__all__ = ["GATFeedForwardSubLayer", "GATMultiHeadAttentionLayer", "GraphAttentionEncoder"]
