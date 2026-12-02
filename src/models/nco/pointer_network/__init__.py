"""Pointer Network policy.

Adapted from WSmart-Route ``logic/src/models/core/pointer_network``, ``logic/src/models/subnets/encoders/ptr`` and
``logic/src/models/subnets/decoders/ptr``. Importing the package registers ``"nco_pointer_network"`` with the zoo
model registry.

Attributes:
    PointerNetworkPolicy: The policy.
    PointerNetworkEncoder: Coordinate embedding plus LSTM.
    PointerNetworkDecoder, PointerAttention: LSTM-cell pointer decoder.
"""

from __future__ import annotations

from .decoder import PointerAttention, PointerNetworkDecoder
from .encoder import PointerNetworkEncoder
from .policy import PointerNetworkPolicy

__all__ = ["PointerAttention", "PointerNetworkDecoder", "PointerNetworkEncoder", "PointerNetworkPolicy"]
