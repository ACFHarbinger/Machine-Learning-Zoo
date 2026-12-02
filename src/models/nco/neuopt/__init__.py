"""NeuOpt: flexible neural k-opt with a recurrent dual-stream decoder.

Adapted from WSmart-Route ``logic/src/models/core/neuopt``. Paper: "Learning to Search Feasible and Infeasible
Regions of Routing Problems with Flexible Neural k-Opt" (2023, arXiv:2310.18264). Importing this package registers
:class:`NeuOptPolicy` as ``"nco_neuopt"``.

Attributes:
    NeuOpt: Model wrapper.
    NeuOptPolicy: The policy.
    NeuOptEncoder: Transformer encoder.
    NeuOptDecoder: RDS basis-move decoder.
    execute_neuopt_basis_sequence: Move executor.
"""

from __future__ import annotations

from .decoder import NeuOptDecoder
from .encoder import NeuOptEncoder
from .model import NeuOpt
from .policy import NeuOptPolicy, execute_neuopt_basis_sequence

__all__ = ["NeuOpt", "NeuOptDecoder", "NeuOptEncoder", "NeuOptPolicy", "execute_neuopt_basis_sequence"]
