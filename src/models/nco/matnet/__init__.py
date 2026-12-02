"""MatNet: matrix encoding network for matrix-input routing problems (ATSP).

Adapted from WSmart-Route ``logic/src/models/core/matnet``, ``subnets/encoders/matnet``,
``subnets/decoders/matnet``, ``subnets/embeddings/matnet.py`` and ``subnets/modules/matnet_attention.py``. Paper:
"Matrix Encoding Networks for Neural Combinatorial Optimization" (2021, arXiv:2106.11113).

Attributes:
    MatNetPolicy: The policy (registered as ``"nco_matnet"``).
    MatNetEncoder, MatNetEncoderLayer, MatNetInitEmbedding: Encoder parts.
    MatNetDecoder: Step decoder.
    MixedScoreMHA: Mixed-score attention.
"""

from __future__ import annotations

from .attention import MixedScoreMHA
from .decoder import MatNetDecoder, make_heads, one_to_many_logits
from .encoder import MatNetEncoder, MatNetEncoderLayer, MatNetInitEmbedding, get_matrix
from .policy import MatNetPolicy

__all__ = [
    "MatNetDecoder",
    "MatNetEncoder",
    "MatNetEncoderLayer",
    "MatNetInitEmbedding",
    "MatNetPolicy",
    "MixedScoreMHA",
    "get_matrix",
    "make_heads",
    "one_to_many_logits",
]
