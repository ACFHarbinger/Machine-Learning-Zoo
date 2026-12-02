"""N2S: neural neighbourhood search with request removal and reinsertion moves.

Adapted from WSmart-Route ``logic/src/models/core/n2s``. Paper: "Efficient Neural Neighborhood Search for Pickup
and Delivery Problems" (2022, arXiv:2204.11399). Importing this package registers :class:`N2SPolicy` as
``"nco_n2s"``.

Attributes:
    N2S: Model wrapper.
    N2SPolicy: The policy.
    N2SEncoder: Neighbourhood-masked encoder.
    N2SDecoder: Removal + reinsertion decoder.
    execute_n2s_request_move: Move executor.
"""

from __future__ import annotations

from .decoder import N2SDecoder
from .encoder import N2SEncoder
from .model import N2S
from .partners import execute_n2s_request_move, pdp_precedence_ok
from .policy import N2SPolicy, update_n2s_history

__all__ = [
    "N2S",
    "N2SDecoder",
    "N2SEncoder",
    "N2SPolicy",
    "execute_n2s_request_move",
    "pdp_precedence_ok",
    "update_n2s_history",
]
