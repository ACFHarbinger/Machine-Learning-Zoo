"""PolyNet: diverse solution strategies from one network via binary strategy vectors.

Adapted from WSmart-Route ``logic/src/models/core/polynet``, ``subnets/decoders/polynet`` and
``subnets/modules/polynet_attention.py``. Paper: "PolyNet: Learning Diverse Solution Strategies for Neural
Combinatorial Optimization" (2024, arXiv:2402.14048). Training: :class:`src.pipeline.nco.polynet.PolyNet`
(registered algorithm ``"polynet"``).

Attributes:
    PolyNetPolicy: The policy (registered as ``"nco_polynet"``).
    PolyNetEncoder: Init embedding plus attention encoder.
    PolyNetDecoder, PolyNetDecoderCache: Decoder.
    PolyNetAttention: Strategy-conditioned pointer attention.
"""

from __future__ import annotations

from .attention import PolyNetAttention
from .decoder import PolyNetDecoder, PolyNetDecoderCache
from .policy import PolyNetEncoder, PolyNetPolicy

__all__ = ["PolyNetAttention", "PolyNetDecoder", "PolyNetDecoderCache", "PolyNetEncoder", "PolyNetPolicy"]
