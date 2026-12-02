"""Gated graph attention convolution (GGAC) encoder: attention, gated graph convolution with distance-initialised
edge features, and a feed-forward sublayer per layer.

Adapted from WSmart-Route ``logic/src/models/subnets/encoders/ggac/encoder.py``.

``forward(x, edges=None, mask=None, dist=None)`` keeps upstream's arguments: ``mask`` ``[B, N, N]`` is **True for a
masked (absent) edge** and is used by both the attention and the gated convolution (default: complete graph);
``dist`` ``[B, N, N]`` (or ``[N, N]``) initialises the edge features (default: zeros); ``edges`` is unused.

Attributes:
    GatedGraphAttConvEncoder: Stack of :class:`AttentionGatedConvolutionLayer`.

Example:
    >>> enc = GatedGraphAttConvEncoder(n_heads=2, embed_dim=16, n_layers=2, feed_forward_hidden=32)
    >>> locs = torch.rand(2, 5, 2)
    >>> enc(torch.randn(2, 5, 16), dist=torch.cdist(locs, locs)).shape
    torch.Size([2, 5, 16])
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from ...modules import ActivationConfig, NormalizationConfig
from ..common import TransformerEncoderBase
from .attention_gated_convolution_layer import AttentionGatedConvolutionLayer


class GatedGraphAttConvEncoder(TransformerEncoderBase):
    """GGAC encoder.

    Attributes:
        aggregate: Gated convolution aggregation.
        n_sublayers: Unused (API compatibility).
        dist_norm: Batch norm of the raw distances.
        init_edge_embed: Distance -> edge feature projection.
    """

    def __init__(
        self,
        n_heads: int,
        embed_dim: int,
        n_layers: int,
        n_sublayers: int | None = None,
        feed_forward_hidden: int = 512,
        normalization: str = "batch",
        epsilon_alpha: float = 1e-05,
        learn_affine: bool = True,
        track_stats: bool = False,
        momentum_beta: float = 0.1,
        locresp_k: float = 1.0,
        n_groups: int = 3,
        activation: str = "gelu",
        af_param: float = 1.0,
        threshold: float = 6.0,
        replacement_value: float = 6.0,
        n_params: int = 3,
        uniform_range: list[float] | None = None,
        dropout_rate: float = 0.1,
        agg: str = "sum",
        **kwargs: Any,
    ) -> None:
        """Build the encoder.

        Args:
            n_heads: Attention heads.
            embed_dim: Model dimension.
            n_layers: Number of layers.
            n_sublayers: Unused.
            feed_forward_hidden: Feed-forward hidden dimension.
            normalization: ``"batch"``, ``"layer"``, ``"instance"`` or ``"group"``.
            epsilon_alpha: Normalization epsilon.
            learn_affine: Affine normalization.
            track_stats: Track running statistics.
            momentum_beta: Normalization momentum.
            locresp_k: Local response normalization ``k``.
            n_groups: Group normalization groups.
            activation: Activation name.
            af_param: Activation parameter.
            threshold: Activation clipping threshold.
            replacement_value: Activation clipping value.
            n_params: Activation parameter count.
            uniform_range: Activation bounds (default ``[0.125, 1/3]``).
            dropout_rate: Output dropout.
            agg: ``"sum"``, ``"mean"`` or ``"max"``.
            kwargs: Passed to the base class.
        """
        # The base class builds the layers, which read these.
        self.aggregate = agg
        self.n_sublayers = n_sublayers
        norm_config = NormalizationConfig(
            norm_type=normalization,
            epsilon=epsilon_alpha,
            learn_affine=learn_affine,
            track_stats=track_stats,
            momentum=momentum_beta,
            k_lrnorm=locresp_k,
            n_groups=n_groups,
        )
        activation_config = ActivationConfig(
            name=activation,
            param=af_param,
            threshold=threshold,
            replacement_value=replacement_value,
            n_params=n_params,
            range=list(uniform_range) if uniform_range is not None else [0.125, 1 / 3],
        )
        super().__init__(
            n_heads=n_heads,
            embed_dim=embed_dim,
            n_layers=n_layers,
            feed_forward_hidden=feed_forward_hidden,
            norm_config=norm_config,
            activation_config=activation_config,
            dropout_rate=dropout_rate,
            **kwargs,
        )
        self.dist_norm = nn.BatchNorm1d(1)
        self.init_edge_embed = nn.Linear(1, embed_dim)

    def _create_layer(self, layer_idx: int) -> nn.Module:
        """Build one layer.

        Args:
            layer_idx: Layer index (unused).

        Returns:
            The layer.
        """
        return AttentionGatedConvolutionLayer(
            self.n_heads,
            self.embed_dim,
            self.feed_forward_hidden,
            self.norm_config.norm_type,
            self.norm_config.epsilon,
            self.norm_config.learn_affine,
            self.norm_config.track_stats,
            self.norm_config.momentum,
            self.norm_config.k_lrnorm,
            self.norm_config.n_groups,
            self.activation_config.name,
            self.activation_config.param,
            self.activation_config.threshold,
            self.activation_config.replacement_value,
            self.activation_config.n_params,
            self.activation_config.range,
            gated=True,
            agg=self.aggregate,
        )

    def forward(
        self,
        x: torch.Tensor,
        edges: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        dist: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode.

        Args:
            x: ``[B, N, E]``.
            edges: Unused (API compatibility).
            mask: ``[B, N, N]``, True = masked edge (default: complete graph).
            dist: Distances ``[B, N, N]`` or ``[N, N]`` (default: zero edge features).

        Returns:
            ``[B, N, E]``.
        """
        batch_size, num_nodes, _ = x.size()
        if dist is None:
            e = torch.zeros(batch_size, num_nodes, num_nodes, self.embed_dim, device=x.device, dtype=x.dtype)
        else:
            if dist.dim() == 2:
                dist = dist.unsqueeze(0)
            dist = dist.unsqueeze(-1)
            b, n1, n2, _ = dist.shape
            normed = self.dist_norm(dist.reshape(-1, 1))
            e = self.init_edge_embed(normed.view(b, n1, n2, 1))
            if b != batch_size:
                e = e.expand(batch_size, -1, -1, -1)
        if mask is None:
            mask = torch.zeros(batch_size, num_nodes, num_nodes, dtype=torch.bool, device=x.device)
        for layer in self.layers:
            x, e = layer(x, e, mask=mask)
        return self.dropout(x)


__all__ = ["GatedGraphAttConvEncoder"]
