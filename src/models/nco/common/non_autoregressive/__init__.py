"""Non-autoregressive (heatmap) model bases.

Attributes:
    NonAutoregressivePolicy, NonAutoregressiveEncoder, NonAutoregressiveDecoder: Bases.
"""

from __future__ import annotations

from .decoder import NonAutoregressiveDecoder
from .encoder import NonAutoregressiveEncoder
from .policy import NonAutoregressivePolicy

__all__ = ["NonAutoregressiveDecoder", "NonAutoregressiveEncoder", "NonAutoregressivePolicy"]
