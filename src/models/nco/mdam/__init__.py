"""MDAM: multi-decoder attention model with embedding glimpse.

Adapted from WSmart-Route ``logic/src/models/core/mdam``, ``subnets/encoders/mdam``, ``subnets/decoders/mdam`` and
``subnets/modules/mdam_attention.py``. Paper: "Multi-Decoder Attention Model with Embedding Glimpse for Solving
Vehicle Routing Problems" (AAAI 2021, arXiv:2012.10638). Training: :class:`src.pipeline.nco.mdam.MDAM`
(registered algorithm ``"mdam"``).

Attributes:
    MDAMPolicy: The policy (registered as ``"nco_mdam"``).
    MDAMGraphAttentionEncoder: Encoder.
    MDAMDecoder, MDAMPath, MDAMDecoderCache: Decoder.
    MultiHeadAttentionMDAM, compute_mdam_logits: Attention blocks.
"""

from __future__ import annotations

from .attention import MultiHeadAttentionMDAM, compute_mdam_logits
from .decoder import MDAMDecoder, MDAMDecoderCache, MDAMPath
from .encoder import MDAMGraphAttentionEncoder
from .policy import MDAMPolicy

__all__ = [
    "MDAMDecoder",
    "MDAMDecoderCache",
    "MDAMGraphAttentionEncoder",
    "MDAMPath",
    "MDAMPolicy",
    "MultiHeadAttentionMDAM",
    "compute_mdam_logits",
]
