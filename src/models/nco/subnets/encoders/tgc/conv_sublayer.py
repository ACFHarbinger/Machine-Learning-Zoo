"""Feed-forward graph convolution sublayer of the TGC encoder.

Adapted from WSmart-Route ``logic/src/models/subnets/encoders/tgc/conv_sublayer.py``, which is identical to the
GAC encoder's sublayer; this module re-exports
:class:`~src.models.nco.subnets.encoders.gac.ff_conv_sublayer.FFConvSubLayer`.

Attributes:
    FFConvSubLayer: ``FF(act(GraphConvolution(h, adj)))``.
"""

from __future__ import annotations

from ..gac.ff_conv_sublayer import FFConvSubLayer

__all__ = ["FFConvSubLayer"]
