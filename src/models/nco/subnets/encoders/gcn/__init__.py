"""Graph convolution encoder.

Adapted from WSmart-Route ``logic/src/models/subnets/encoders/gcn``.

Attributes:
    GraphConvolutionEncoder: Stacked gated graph convolutions.
"""

from __future__ import annotations

from .encoder import GraphConvolutionEncoder

__all__ = ["GraphConvolutionEncoder"]
