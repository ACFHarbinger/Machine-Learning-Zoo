"""Transformer graph convolution (TGC) encoder.

Adapted from WSmart-Route ``logic/src/models/subnets/encoders/tgc``.

Attributes:
    TransGraphConvEncoder: Attention layers followed by graph convolution layers.
    TGCMultiHeadAttentionLayer: Attention layer.
    TGCFeedForwardSubLayer: Feed-forward sublayer.
    GraphConvolutionLayer: Graph convolution layer.
    FFConvSubLayer: Graph convolution sublayer (shared with the GAC encoder).
"""

from __future__ import annotations

from .conv_layer import GraphConvolutionLayer
from .conv_sublayer import FFConvSubLayer
from .encoder import TransGraphConvEncoder
from .ff_sublayer import TGCFeedForwardSubLayer
from .mha_layer import TGCMultiHeadAttentionLayer

__all__ = [
    "FFConvSubLayer",
    "GraphConvolutionLayer",
    "TGCFeedForwardSubLayer",
    "TGCMultiHeadAttentionLayer",
    "TransGraphConvEncoder",
]
