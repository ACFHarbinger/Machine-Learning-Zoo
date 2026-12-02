"""Gated graph attention convolution (GGAC) encoder.

Adapted from WSmart-Route ``logic/src/models/subnets/encoders/ggac``.

Attributes:
    GatedGraphAttConvEncoder: Stack of attention + gated graph convolution layers.
    AttentionGatedConvolutionLayer: One layer.
"""

from __future__ import annotations

from .attention_gated_convolution_layer import AttentionGatedConvolutionLayer
from .encoder import GatedGraphAttConvEncoder

__all__ = ["AttentionGatedConvolutionLayer", "GatedGraphAttConvEncoder"]
