"""DeepACO heatmap encoder: self-attention message passing over the nodes, then a pairwise edge MLP.

Adapted from WSmart-Route ``logic/src/models/subnets/encoders/deepaco/encoder.py`` (unchanged logic: linear
embedding of the coordinates, ``nn.TransformerEncoderLayer`` stack, ``MLP([h_i, h_j])`` edge logits, row-wise
``log_softmax``).

Attributes:
    DeepACOEncoder: ``td -> heatmap [B, N, N]`` (row-normalised edge log-probabilities).

Example:
    >>> enc = DeepACOEncoder(embed_dim=16, num_layers=1, num_heads=2, feedforward_dim=32)
    >>> heatmap = enc(env.reset(instances))  # [B, N+1, N+1]
"""

from __future__ import annotations

from typing import Any, cast

import torch
import torch.nn.functional as F
from tensordict import TensorDictBase
from torch import nn

from ..common.non_autoregressive import NonAutoregressiveEncoder


class DeepACOEncoder(NonAutoregressiveEncoder):
    """Attention encoder with an edge predictor.

    Attributes:
        num_layers: Encoder layers.
        num_heads: Attention heads.
        input_dim: Coordinate size.
        init_embed: Coordinate projection.
        layers: ``nn.TransformerEncoderLayer`` stack.
        edge_predictor: ``Linear(2E, E) -> ReLU -> Linear(E, 1)``.
    """

    def __init__(
        self,
        embed_dim: int = 128,
        num_layers: int = 3,
        num_heads: int = 8,
        feedforward_dim: int = 512,
        dropout: float = 0.0,
        input_dim: int = 2,
        **kwargs: Any,
    ) -> None:
        """Initialise the encoder (upstream defaults).

        Args:
            embed_dim: Embedding size.
            num_layers: Encoder layers.
            num_heads: Attention heads.
            feedforward_dim: Feed-forward hidden size.
            dropout: Dropout rate.
            input_dim: Coordinate size.
            kwargs: Ignored.
        """
        super().__init__(embed_dim=embed_dim)
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.input_dim = input_dim
        self.init_embed = nn.Linear(input_dim, embed_dim)
        self.layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=embed_dim,
                    nhead=num_heads,
                    dim_feedforward=feedforward_dim,
                    dropout=dropout,
                    batch_first=True,
                )
                for _ in range(num_layers)
            ]
        )
        self.edge_predictor = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, 1),
        )

    def forward(
        self, td: TensorDictBase, return_embeddings: bool = False, **kwargs: Any
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Edge log-probabilities.

        Args:
            td: State with ``locs`` ``[B, N, input_dim]``.
            return_embeddings: Also return the node embeddings.
            kwargs: Ignored.

        Returns:
            ``heatmap [B, N, N]`` (``log_softmax`` over each row), or ``(heatmap, node_embed [B, N, E])``.
        """
        locs = cast(torch.Tensor, td["locs"])
        num_nodes = locs.shape[1]
        x = self.init_embed(locs)
        for layer in self.layers:
            x = layer(x)
        x_i = x.unsqueeze(2).expand(-1, -1, num_nodes, -1)
        x_j = x.unsqueeze(1).expand(-1, num_nodes, -1, -1)
        heatmap = self.edge_predictor(torch.cat([x_i, x_j], dim=-1)).squeeze(-1)
        heatmap = F.log_softmax(heatmap, dim=-1)
        if return_embeddings:
            return heatmap, x
        return heatmap


__all__ = ["DeepACOEncoder"]
