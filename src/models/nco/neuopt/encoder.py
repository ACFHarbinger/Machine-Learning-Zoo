"""NeuOpt encoder: a stack of self-attention + feed-forward layers over the node coordinates.

Adapted from WSmart-Route ``logic/src/models/core/neuopt/encoder.py``. Paper: "Learning to Search Feasible and
Infeasible Regions of Routing Problems with Flexible Neural k-Opt" (2023, arXiv:2310.18264).

Attributes:
    NeuOptEncoder: Transformer encoder (post-norm, layer normalisation).

Example:
    >>> h = NeuOptEncoder(embed_dim=64, num_heads=4, num_layers=2)(state)   # [B, N+1, 64]
"""

from __future__ import annotations

from typing import Any, cast

import torch
from tensordict import TensorDictBase
from torch import nn

from ..common.improvement import ImprovementEncoder
from ..dact.encoder import node_coordinates
from ..subnets.modules import MultiHeadAttention, Normalization


class NeuOptEncoder(ImprovementEncoder):
    """Transformer encoder of NeuOpt.

    Attributes:
        num_layers: Layers.
        init_proj: Coordinate projection.
        layers: ``ModuleDict(mha, norm1, ff, norm2)`` per layer.
    """

    def __init__(self, embed_dim: int = 128, num_heads: int = 8, num_layers: int = 3, **kwargs: Any) -> None:
        """Build the encoder.

        Args:
            embed_dim: Embedding dimension.
            num_heads: Attention heads.
            num_layers: Layers.
            kwargs: Ignored.
        """
        super().__init__(embed_dim=embed_dim)
        self.num_layers = num_layers
        self.init_proj = nn.Linear(2, embed_dim)
        self.layers = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "mha": MultiHeadAttention(num_heads, embed_dim, embed_dim),
                        "norm1": Normalization(embed_dim, "layer"),
                        "ff": nn.Sequential(
                            nn.Linear(embed_dim, embed_dim * 4), nn.ReLU(), nn.Linear(embed_dim * 4, embed_dim)
                        ),
                        "norm2": Normalization(embed_dim, "layer"),
                    }
                )
                for _ in range(num_layers)
            ]
        )

    def forward(self, td: TensorDictBase, **kwargs: Any) -> torch.Tensor:
        """Encode the node coordinates.

        Args:
            td: State with ``depot`` and customer-only ``locs``.
            kwargs: Ignored.

        Returns:
            Node embeddings ``[B, N+1, embed_dim]``.
        """
        h = self.init_proj(node_coordinates(td))
        for layer_module in self.layers:
            layer = cast(nn.ModuleDict, layer_module)
            h = layer["norm1"](h + layer["mha"](h))
            h = layer["norm2"](h + layer["ff"](h))
        return h


__all__ = ["NeuOptEncoder"]
