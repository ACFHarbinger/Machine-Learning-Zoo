"""Feed-forward sublayer of the transformer graph convolution (TGC) encoder.

Adapted from WSmart-Route ``logic/src/models/subnets/encoders/tgc/ff_sublayer.py``: the shared encoder
feed-forward sublayer built from individual activation arguments.

Attributes:
    TGCFeedForwardSubLayer: ``Linear -> activation -> Linear`` (a single ``Linear`` when hidden is 0).

Example:
    >>> layer = TGCFeedForwardSubLayer(16, 32, "gelu", 1.0, 6.0, 6.0, 3, [0.125, 1 / 3])
    >>> layer(torch.randn(2, 5, 16)).shape
    torch.Size([2, 5, 16])
"""

from __future__ import annotations

from collections.abc import Sequence

from ...modules import ActivationConfig
from ..common import EncoderFeedForwardSubLayer


class TGCFeedForwardSubLayer(EncoderFeedForwardSubLayer):
    """Feed-forward sublayer with an activation given by its individual arguments."""

    def __init__(
        self,
        embed_dim: int,
        feed_forward_hidden: int,
        activation: str,
        af_param: float,
        threshold: float,
        replacement_value: float,
        n_params: int,
        dist_range: Sequence[float],
        bias: bool = True,
    ) -> None:
        """Build the sublayer.

        Args:
            embed_dim: Input and output width.
            feed_forward_hidden: Hidden width (0: a single linear map).
            activation: Activation name.
            af_param: Activation parameter.
            threshold: Activation clipping threshold.
            replacement_value: Activation clipping value.
            n_params: Activation parameter count.
            dist_range: Activation ``[lower, upper]`` bounds.
            bias: Bias in the linear maps.
        """
        super().__init__(
            embed_dim,
            feed_forward_hidden,
            activation_config=ActivationConfig(
                name=activation,
                param=af_param,
                threshold=threshold,
                replacement_value=replacement_value,
                n_params=n_params,
                range=list(dist_range),
            ),
            bias=bias,
        )


__all__ = ["TGCFeedForwardSubLayer"]
