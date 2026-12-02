"""Transformer graph convolution (TGC) encoder: ``n_layers`` attention layers, then ``n_sublayers`` graph
convolution layers.

Adapted from WSmart-Route ``logic/src/models/subnets/encoders/tgc/encoder.py``.

``forward(x, edges)``: ``edges`` is an adjacency ``[B, N, N]`` (or ``[N, N]``) with **True/1 for an edge**, the
float adjacency upstream built for this encoder. The convolution layers aggregate over it.

Differences from upstream:

* Upstream passed the same ``edges`` tensor to the attention layers as their mask, whose convention is
  True = blocked; with the float adjacency it was built from, the attention's boolean indexing fails. The port
  gives the attention layers the complement, ``~adjacency``: a node attends to its graph neighbours (the same
  convention as the GGAC encoder, where one "masked edge" tensor serves both the attention and the convolution).
  A node without neighbours gets a zero attention output (the attention module zeroes fully masked rows).
* ``agg="max"`` with per-instance adjacencies raises a :class:`~src.exceptions.ConfigurationError` (the dense
  ``max`` convolution needs one adjacency for the batch).

Attributes:
    TransGraphConvEncoder: Attention layers followed by graph convolution layers.

Example:
    >>> enc = TransGraphConvEncoder(n_heads=2, embed_dim=16, n_layers=1, n_sublayers=1, feed_forward_hidden=32)
    >>> enc(torch.randn(2, 5, 16), torch.ones(2, 5, 5, dtype=torch.bool)).shape
    torch.Size([2, 5, 16])
"""

from __future__ import annotations

import torch
from torch import nn

from ..graph_inputs import shared_adjacency
from .conv_layer import GraphConvolutionLayer
from .mha_layer import TGCMultiHeadAttentionLayer


class TransGraphConvEncoder(nn.Module):
    """TGC encoder.

    Attributes:
        embed_dim: Model dimension.
        n_layers: Attention layers.
        n_sublayers: Graph convolution layers (``None`` = 0).
        agg: Graph convolution aggregation.
        layers: Attention layers then convolution layers.
        dropout: Output dropout.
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
        agg: str = "mean",
    ) -> None:
        """Build the encoder.

        Args:
            n_heads: Attention heads.
            embed_dim: Model dimension.
            n_layers: Attention layers.
            n_sublayers: Graph convolution layers (None: no convolution layer).
            feed_forward_hidden: Feed-forward / convolution hidden width.
            normalization: Normalization name.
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
        """
        super().__init__()
        if uniform_range is None:
            uniform_range = [0.125, 1 / 3]
        self.embed_dim = embed_dim
        self.n_layers = n_layers
        self.n_sublayers = n_sublayers
        self.agg = agg
        norm_args = (normalization, epsilon_alpha, learn_affine, track_stats, momentum_beta, locresp_k, n_groups)
        act_args = (activation, af_param, threshold, replacement_value, n_params, uniform_range)
        layers: list[nn.Module] = [
            TGCMultiHeadAttentionLayer(n_heads, embed_dim, feed_forward_hidden, *norm_args, *act_args)
            for _ in range(n_layers)
        ]
        layers += [
            GraphConvolutionLayer(embed_dim, feed_forward_hidden, agg, *norm_args, *act_args)
            for _ in range(n_sublayers or 0)
        ]
        self.layers = nn.ModuleList(layers)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
        """Encode.

        Args:
            x: ``[B, N, E]``.
            edges: Adjacency ``[B, N, N]`` or ``[N, N]`` (True/1 = edge).

        Returns:
            ``[B, N, E]``.
        """
        adjacency = edges if edges.dim() == 3 else edges.unsqueeze(0)
        blocked = ~adjacency.bool()
        if blocked.size(0) != x.size(0):
            blocked = blocked.expand(x.size(0), -1, -1)
        conv_adjacency = shared_adjacency(adjacency, type(self).__name__) if self.agg == "max" else adjacency
        for layer in self.layers:
            if isinstance(layer, TGCMultiHeadAttentionLayer):
                x = layer(x, blocked)
            else:
                x = layer(x, conv_adjacency)
        return self.dropout(x)


__all__ = ["TransGraphConvEncoder"]
