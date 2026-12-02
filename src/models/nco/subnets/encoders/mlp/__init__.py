"""MLP encoder.

Adapted from WSmart-Route ``logic/src/models/subnets/encoders/mlp``.

Attributes:
    MLPEncoder: Stack of residual MLP layers.
    MLPLayer: One layer.
"""

from __future__ import annotations

from .encoder import MLPEncoder
from .mlp_layer import MLPLayer

__all__ = ["MLPEncoder", "MLPLayer"]
