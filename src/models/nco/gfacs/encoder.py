"""GFACS heatmap encoder.

Adapted from WSmart-Route ``logic/src/models/subnets/encoders/gfacs/encoder.py``, which is a verbatim copy of
the DeepACO encoder kept as its own class "for future divergence". The port subclasses
:class:`~src.models.nco.deepaco.DeepACOEncoder` instead of duplicating it (same layers, same defaults).

Attributes:
    GFACSEncoder: ``td -> heatmap [B, N, N]``.

Example:
    >>> enc = GFACSEncoder(embed_dim=16, num_layers=1, num_heads=2, feedforward_dim=32)
"""

from __future__ import annotations

from ..deepaco.encoder import DeepACOEncoder


class GFACSEncoder(DeepACOEncoder):
    """Attention encoder with an edge predictor (identical to :class:`DeepACOEncoder`)."""


__all__ = ["GFACSEncoder"]
