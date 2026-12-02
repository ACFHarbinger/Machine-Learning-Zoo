"""Component factory of the non-autoregressive heatmap models (NAR-GNN encoder plus a heatmap decoder).

Adapted from WSmart-Route ``logic/src/models/subnets/factories/nar.py``. Upstream resolved the decoder through a
shared table of every decoder of the code base; here only the heatmap decoders of this unit are offered
(``"nar"`` -> :class:`SimpleNARDecoder`, ``"aco"`` -> :class:`~src.models.nco.deepaco.ACODecoder`). The
autoregressive decoders of that table belong to their own model packages.

Attributes:
    NARComponentFactory: ``create_encoder`` / ``create_decoder``.

Example:
    >>> factory = NARComponentFactory()
    >>> encoder = factory.create_encoder(embed_dim=16, env_name="tsp", num_layers_graph_encoder=2)
    >>> decoder = factory.create_decoder("nar")
"""

from __future__ import annotations

from typing import Any

from torch import nn

from ....exceptions import ConfigurationError
from .decoder import SimpleNARDecoder
from .encoder import NARGNNEncoder

#: Decoder types this factory builds.
NAR_DECODER_TYPES = ("nar", "aco")


def create_heatmap_decoder(decoder_type: str = "aco", **kwargs: Any) -> nn.Module:
    """Build a heatmap decoder by type name.

    Args:
        decoder_type: ``"nar"`` or ``"aco"`` (case-insensitive).
        kwargs: Decoder constructor arguments.

    Returns:
        The decoder.

    Raises:
        ConfigurationError: For another type.
    """
    key = decoder_type.lower()
    if key == "nar":
        return SimpleNARDecoder(**kwargs)
    if key == "aco":
        from ..deepaco.decoder import ACODecoder

        return ACODecoder(**kwargs)
    raise ConfigurationError(f"Unknown heatmap decoder_type {decoder_type!r}; choose from {NAR_DECODER_TYPES}")


class NARComponentFactory:
    """Factory of the NAR models (DeepACO, GFACS, NAR-GNN)."""

    def create_encoder(self, **kwargs: Any) -> nn.Module:
        """Build a :class:`NARGNNEncoder`.

        Args:
            kwargs: Encoder arguments.

        Returns:
            The encoder.
        """
        return NARGNNEncoder(**kwargs)

    def create_decoder(self, decoder_type: str = "aco", **kwargs: Any) -> nn.Module:
        """Build a heatmap decoder.

        Args:
            decoder_type: ``"aco"`` (upstream default) or ``"nar"``.
            kwargs: Decoder arguments.

        Returns:
            The decoder.
        """
        return create_heatmap_decoder(decoder_type, **kwargs)


__all__ = ["NAR_DECODER_TYPES", "NARComponentFactory", "create_heatmap_decoder"]
