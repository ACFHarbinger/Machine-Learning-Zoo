"""GFACS: GFlowNet-trained ant colony sampling (TSP). Train it with ``src.pipeline.nco.gfacs.GFACS``.

Adapted from WSmart-Route ``logic/src/models/core/gfacs``, ``subnets/encoders/gfacs`` and
``subnets/factories/gfacs.py``.

Attributes:
    GFACSPolicy: The policy (registered as ``"nco_gfacs"``).
    GFACSEncoder: Heatmap encoder.
    GFACSComponentFactory: Component factory.

Example:
    >>> from src.models.nco.gfacs import GFACSPolicy
    >>> policy = GFACSPolicy(embed_dim=16, num_encoder_layers=1, num_heads=2, n_ants=4)
"""

from __future__ import annotations

from .encoder import GFACSEncoder
from .factory import GFACSComponentFactory
from .policy import GFACSPolicy

__all__ = ["GFACSComponentFactory", "GFACSEncoder", "GFACSPolicy"]
