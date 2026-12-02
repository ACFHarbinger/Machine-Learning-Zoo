"""Graph attention convolution (GAC) encoder.

Adapted from WSmart-Route ``logic/src/models/subnets/encoders/gac``.

Attributes:
    GraphAttConvEncoder: Stack of attention + graph convolution layers.
    AttentionConvolutionLayer: One layer.
    FFConvSubLayer: Graph convolution sublayer.
"""

from __future__ import annotations

from .attention_convolution_layer import AttentionConvolutionLayer
from .encoder import GraphAttConvEncoder
from .ff_conv_sublayer import FFConvSubLayer

__all__ = ["AttentionConvolutionLayer", "FFConvSubLayer", "GraphAttConvEncoder"]
