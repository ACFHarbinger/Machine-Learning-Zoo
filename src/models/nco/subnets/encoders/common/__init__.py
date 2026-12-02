"""Shared encoder components.

Adapted from WSmart-Route ``logic/src/models/subnets/encoders/common``.

Attributes:
    TransformerEncoderBase: Abstract layer stack.
    MultiHeadAttentionEncoder: Concrete attention stack.
    MultiHeadAttentionLayerBase: Transformer encoder layer.
    EncoderFeedForwardSubLayer: Feed-forward sublayer.
"""

from __future__ import annotations

from .encoder_base import MultiHeadAttentionEncoder, TransformerEncoderBase
from .feed_forward_sublayer import EncoderFeedForwardSubLayer
from .multi_head_attention_layer import MultiHeadAttentionLayerBase

__all__ = [
    "EncoderFeedForwardSubLayer",
    "MultiHeadAttentionEncoder",
    "MultiHeadAttentionLayerBase",
    "TransformerEncoderBase",
]
