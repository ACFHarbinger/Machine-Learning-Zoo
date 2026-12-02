"""N2S encoder: one transformer layer whose attention is restricted to each node's spatial neighbours.

Adapted from WSmart-Route ``logic/src/models/core/n2s/encoder.py``. Paper: "Efficient Neural Neighborhood Search
for Pickup and Delivery Problems" (2022, arXiv:2204.11399).

Change from upstream: the neighbour count is clamped to the node count. Upstream called
``topk(k_neighbors + 1)`` directly, which fails whenever ``k_neighbors + 1`` exceeds the number of nodes (the
default 20 fails on instances with fewer than 21 nodes); with the clamp, such instances use full attention.

Attributes:
    N2SEncoder: Neighbourhood-masked attention encoder.

Example:
    >>> h = N2SEncoder(embed_dim=64, num_heads=4, k_neighbors=5)(state)   # [B, N+1, 64]
"""

from __future__ import annotations

from typing import Any

import torch
from tensordict import TensorDictBase
from torch import nn

from ..common.improvement import ImprovementEncoder
from ..dact.encoder import node_coordinates
from ..subnets.modules import MultiHeadAttention, Normalization


class N2SEncoder(ImprovementEncoder):
    """Encoder with attention restricted to the ``k`` nearest neighbours.

    Attributes:
        k_neighbors: Neighbours attended to (besides the node itself).
        num_heads: Attention heads.
        mha: Zoo multi-head attention (mask True = blocked).
        norm: Layer normalisation.
        ff: Feed-forward block.
        init_proj: Coordinate projection.
    """

    def __init__(self, embed_dim: int = 128, num_heads: int = 8, k_neighbors: int = 20, **kwargs: Any) -> None:
        """Build the encoder.

        Args:
            embed_dim: Embedding dimension.
            num_heads: Attention heads.
            k_neighbors: Nearest neighbours to attend to.
            kwargs: Ignored.
        """
        super().__init__(embed_dim=embed_dim)
        self.k_neighbors = k_neighbors
        self.num_heads = num_heads
        self.mha = MultiHeadAttention(num_heads, embed_dim, embed_dim)
        self.norm = Normalization(embed_dim, "layer")
        self.ff = nn.Sequential(nn.Linear(embed_dim, embed_dim * 2), nn.ReLU(), nn.Linear(embed_dim * 2, embed_dim))
        self.init_proj = nn.Linear(2, embed_dim)

    def neighborhood_mask(self, locs: torch.Tensor) -> torch.Tensor:
        """Mask of the excluded (non-neighbour) nodes.

        Args:
            locs: Coordinates ``[B, N, 2]``.

        Returns:
            Bool ``[B, N, N]``, True = excluded.
        """
        dist = torch.cdist(locs, locs)
        bs, n, _ = dist.shape
        _, topk_indices = dist.topk(min(self.k_neighbors + 1, n), largest=False, sorted=False)
        mask = torch.ones(bs, n, n, device=dist.device, dtype=torch.bool)
        mask.scatter_(2, topk_indices, False)
        return mask

    def forward(self, td: TensorDictBase, **kwargs: Any) -> torch.Tensor:
        """Encode the node coordinates.

        Args:
            td: State with ``depot`` and customer-only ``locs``.
            kwargs: Ignored.

        Returns:
            Node embeddings ``[B, N+1, embed_dim]``.
        """
        locs = node_coordinates(td)
        h = self.init_proj(locs)
        h = self.norm(h + self.mha(h, mask=self.neighborhood_mask(locs)))
        return h + self.ff(h)


__all__ = ["N2SEncoder"]
