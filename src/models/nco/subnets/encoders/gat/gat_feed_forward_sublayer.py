"""Feed-forward sublayer of the graph attention encoder.

Adapted from WSmart-Route ``logic/src/models/subnets/encoders/gat/gat_feed_forward_sublayer.py``. It is the same
``Linear -> activation -> Linear`` block as the shared
:class:`~src.models.nco.subnets.encoders.common.EncoderFeedForwardSubLayer`, so it subclasses it.

Attributes:
    GATFeedForwardSubLayer: ``Linear -> activation -> Linear`` (a single ``Linear`` when hidden is 0).

Example:
    >>> GATFeedForwardSubLayer(128, 512)(torch.randn(2, 10, 128)).shape
    torch.Size([2, 10, 128])
"""

from __future__ import annotations

from ..common import EncoderFeedForwardSubLayer


class GATFeedForwardSubLayer(EncoderFeedForwardSubLayer):
    """Feed-forward sublayer of the graph attention encoder (identical to the shared encoder sublayer)."""


__all__ = ["GATFeedForwardSubLayer"]
