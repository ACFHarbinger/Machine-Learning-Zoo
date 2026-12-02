"""Feed-forward sublayer of the decoders.

Adapted from WSmart-Route ``logic/src/models/subnets/decoders/common/feed_forward_sublayer.py``.

Attributes:
    FeedForwardSubLayer: ``Linear -> activation -> Linear`` (a single ``Linear`` when hidden is 0).

Example:
    >>> FeedForwardSubLayer(128, 512)(torch.randn(2, 1, 128)).shape
    torch.Size([2, 1, 128])
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from ...modules import ActivationConfig, ActivationFunction, FeedForward


class FeedForwardSubLayer(nn.Module):
    """Feed-forward sublayer.

    Attributes:
        sub_layers: The layers.
    """

    def __init__(
        self,
        embed_dim: int,
        feed_forward_hidden: int,
        activation_config: ActivationConfig | None = None,
        bias: bool = True,
        **kwargs: Any,
    ) -> None:
        """Build the sublayer.

        Args:
            embed_dim: Model dimension.
            feed_forward_hidden: Hidden dimension (0: a single linear map).
            activation_config: Activation.
            bias: Bias in the linear maps.
            kwargs: Ignored.
        """
        super().__init__()
        cfg = activation_config if activation_config is not None else ActivationConfig()
        self.sub_layers: nn.Module
        if feed_forward_hidden > 0:
            self.sub_layers = nn.Sequential(
                FeedForward(embed_dim, feed_forward_hidden, bias=bias),
                ActivationFunction(
                    cfg.name,
                    cfg.param,
                    cfg.threshold,
                    cfg.replacement_value,
                    cfg.n_params,
                    (cfg.range[0], cfg.range[1]) if cfg.range else None,
                ),
                FeedForward(feed_forward_hidden, embed_dim, bias=bias),
            )
        else:
            self.sub_layers = FeedForward(embed_dim, embed_dim, bias=bias)

    def forward(self, h: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Apply the sublayer.

        Args:
            h: ``[..., embed_dim]``.
            mask: Unused.

        Returns:
            ``[..., embed_dim]``.
        """
        return self.sub_layers(h)


__all__ = ["FeedForwardSubLayer"]
