"""Component factory of GFACS.

Adapted from WSmart-Route ``logic/src/models/subnets/factories/gfacs.py``.

Attributes:
    GFACSComponentFactory: ``create_encoder`` -> :class:`GFACSEncoder`, ``create_decoder`` -> :class:`ACODecoder`.

Example:
    >>> factory = GFACSComponentFactory()
    >>> decoder = factory.create_decoder(n_ants=4)
"""

from __future__ import annotations

from typing import Any

from torch import nn

from ..deepaco.decoder import ACODecoder
from .encoder import GFACSEncoder


class GFACSComponentFactory:
    """Factory of the GFACS components."""

    def create_encoder(self, **kwargs: Any) -> nn.Module:
        """Build a :class:`GFACSEncoder`.

        Args:
            kwargs: Encoder arguments.

        Returns:
            The encoder.
        """
        return GFACSEncoder(**kwargs)

    def create_decoder(self, decoder_type: str = "aco", **kwargs: Any) -> nn.Module:
        """Build an :class:`ACODecoder` (the only GFACS decoder; ``decoder_type`` is accepted as upstream).

        Args:
            decoder_type: Ignored.
            kwargs: Decoder arguments.

        Returns:
            The decoder.
        """
        return ACODecoder(**kwargs)


__all__ = ["GFACSComponentFactory"]
