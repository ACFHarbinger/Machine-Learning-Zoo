"""MLP encoder: node-wise residual MLP layers (no graph structure).

Adapted from WSmart-Route ``logic/src/models/subnets/encoders/mlp/encoder.py``.

Attributes:
    MLPEncoder: Stack of :class:`MLPLayer`.

Example:
    >>> enc = MLPEncoder(n_layers=3, feed_forward_hidden=32)
    >>> enc(torch.randn(2, 5, 32)).shape
    torch.Size([2, 5, 32])
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from ...modules import ActivationConfig, NormalizationConfig
from .mlp_layer import MLPLayer


class MLPEncoder(nn.Module):
    """Stack of residual MLP layers; the width is ``feed_forward_hidden``.

    Attributes:
        norm_config: Normalization configuration.
        activation_config: Activation configuration.
        n_layers: Number of layers.
        hidden_dim: Width.
        embed_dim: Same as ``hidden_dim`` (the encoder width).
        layers: The layers.
    """

    def __init__(
        self,
        n_layers: int,
        feed_forward_hidden: int,
        norm: str = "layer",
        learn_affine: bool = True,
        track_norm: bool = False,
        activation: str = "relu",
        *args: Any,
        **kwargs: Any,
    ) -> None:
        """Build the encoder.

        Args:
            n_layers: Number of layers.
            feed_forward_hidden: Width.
            norm: Normalization name.
            learn_affine: Affine normalization.
            track_norm: Track running statistics.
            activation: Activation name.
            args: Ignored.
            kwargs: Ignored.
        """
        super().__init__()
        self.norm_config = NormalizationConfig(norm_type=norm, learn_affine=learn_affine, track_stats=track_norm)
        self.activation_config = ActivationConfig(name=activation)
        self.n_layers = n_layers
        self.hidden_dim = feed_forward_hidden
        self.embed_dim = feed_forward_hidden
        self.layers = nn.ModuleList(
            [MLPLayer(feed_forward_hidden, self.norm_config, self.activation_config) for _ in range(n_layers)]
        )

    def forward(self, x: torch.Tensor, graph: Any = None) -> torch.Tensor:
        """Encode.

        Args:
            x: ``[B, N, H]``.
            graph: Ignored (API compatibility with the graph encoders).

        Returns:
            ``[B, N, H]``.
        """
        for layer in self.layers:
            x = layer(x)
        return x


__all__ = ["MLPEncoder"]
