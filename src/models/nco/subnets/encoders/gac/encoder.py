"""Graph attention convolution (GAC) encoder: layers of complete-graph attention followed by a graph convolution.

Adapted from WSmart-Route ``logic/src/models/subnets/encoders/gac/encoder.py``.

``forward(x, edges)``: each layer attends over the complete graph, then convolves over ``edges``, an adjacency with
True/1 for an edge (``[B, N, N]`` or ``[N, N]``), as upstream's float adjacency for this encoder. Calling it with
``mask=`` only uses the mask as both the attention mask and the adjacency, as upstream.

Difference from upstream: ``aggregate="max"`` with per-instance adjacencies raises a
:class:`~src.exceptions.ConfigurationError` (the dense ``max`` convolution needs one adjacency for the batch);
identical adjacencies are reduced to one.

Attributes:
    GraphAttConvEncoder: Stack of :class:`AttentionConvolutionLayer`.

Example:
    >>> enc = GraphAttConvEncoder(n_heads=2, embed_dim=16, n_layers=2, feed_forward_hidden=32)
    >>> enc(torch.randn(2, 5, 16), edges=torch.ones(2, 5, 5, dtype=torch.bool)).shape
    torch.Size([2, 5, 16])
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from ...modules import ActivationConfig, NormalizationConfig
from ..common import TransformerEncoderBase
from ..graph_inputs import shared_adjacency
from .attention_convolution_layer import AttentionConvolutionLayer


class GraphAttConvEncoder(TransformerEncoderBase):
    """GAC encoder.

    Attributes:
        aggregate: Graph convolution aggregation.
        n_sublayers: Unused (API compatibility).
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
        aggregate: str = "sum",
        **kwargs: Any,
    ) -> None:
        """Build the encoder.

        Args:
            n_heads: Attention heads.
            embed_dim: Model dimension.
            n_layers: Number of layers.
            n_sublayers: Unused.
            feed_forward_hidden: Width of the convolution sublayers.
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
            aggregate: ``"sum"``, ``"mean"`` or ``"max"``.
            kwargs: Passed to the base class (``connection_type``, ``expansion_rate``, ...).
        """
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
        # The base class builds the layers, which read these.
        self.aggregate = aggregate
        self.n_sublayers = n_sublayers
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

    def _create_layer(self, layer_idx: int) -> nn.Module:
        """Build one layer.

        Args:
            layer_idx: Layer index.

        Returns:
            The layer.
        """
        return AttentionConvolutionLayer(
            self.n_heads,
            self.embed_dim,
            self.feed_forward_hidden,
            self.aggregate,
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
        )

    def forward(
        self, x: torch.Tensor, edges: torch.Tensor | None = None, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Encode.

        Args:
            x: ``[B, N, E]``.
            edges: Adjacency (True/1 = edge).
            mask: Attention mask (True = blocked), used as the adjacency when ``edges`` is None.

        Returns:
            ``[B, N, E]``.
        """
        if self.aggregate == "max" and edges is not None:
            edges = shared_adjacency(edges, type(self).__name__)
        return super().forward(x, edges, mask)


__all__ = ["GraphAttConvEncoder"]
