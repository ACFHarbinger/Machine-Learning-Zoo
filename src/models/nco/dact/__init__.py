"""DACT: dual-aspect collaborative transformer for iterative 2-opt improvement of TSP tours.

Adapted from WSmart-Route ``logic/src/models/core/dact``. Paper: "Learning to Iteratively Solve Routing Problems
with Dual-Aspect Collaborative Transformer" (2021, arXiv:2110.02544). Importing this package registers
:class:`DACTPolicy` as ``"nco_dact"``.

Attributes:
    DACT: Model wrapper (policy + batch-mean REINFORCE loss).
    DACTPolicy: The policy.
    DACTEncoder, DACAttLayer: Dual-aspect encoder.
    DACTDecoder: Pairwise move decoder.
"""

from __future__ import annotations

from .decoder import DACTDecoder
from .encoder import DACAttLayer, DACTEncoder
from .model import DACT
from .policy import DACTPolicy

__all__ = ["DACT", "DACAttLayer", "DACTDecoder", "DACTEncoder", "DACTPolicy"]
