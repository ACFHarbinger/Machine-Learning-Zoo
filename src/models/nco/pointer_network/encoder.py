"""Pointer Network encoder: a learned linear embedding of the coordinates and an LSTM over the node sequence.

Adapted from WSmart-Route ``logic/src/models/subnets/encoders/ptr/encoder.py`` (``PointerEncoder``) and the
embedding / encoder part of ``logic/src/models/core/pointer_network/model.py``. Model from "Pointer Networks"
(2015, arXiv:1506.03134) as used for routing in "Neural Combinatorial Optimization with Reinforcement Learning"
(2016, arXiv:1611.09940).

Differences from upstream (interface level): tensors are batch-first (upstream ran the LSTM sequence-first), and
the trainable ``init_hx`` / ``init_cx`` parameters of upstream's encoder are not created because upstream never used
them (its model started the LSTM from zeros, as here).

Attributes:
    PointerNetworkEncoder: Coordinates ``[B, N, 2]`` -> ``(embedded, enc_h, h_T, c_T)``.

Example:
    >>> enc = PointerNetworkEncoder(embed_dim=128, hidden_dim=512)
    >>> embedded, enc_h, h_t, c_t = enc(env.reset(instances))
"""

from __future__ import annotations

import math
from typing import Any, cast

import torch
from tensordict import TensorDictBase
from torch import nn

from ..common.autoregressive import AutoregressiveEncoder


class PointerNetworkEncoder(AutoregressiveEncoder):
    """Linear coordinate embedding plus an LSTM over the nodes (depot first).

    Attributes:
        input_dim: Raw feature dimension (2: coordinates).
        hidden_dim: LSTM hidden dimension.
        embedding: Embedding matrix ``[input_dim, embed_dim]``.
        lstm: Batch-first LSTM ``embed_dim -> hidden_dim``.
    """

    def __init__(self, embed_dim: int = 128, hidden_dim: int = 512, input_dim: int = 2, **kwargs: Any) -> None:
        """Build the encoder.

        Args:
            embed_dim: Node embedding dimension.
            hidden_dim: LSTM hidden dimension.
            input_dim: Raw feature dimension (coordinates).
            kwargs: Ignored.
        """
        super().__init__(embed_dim=embed_dim)
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        std = 1.0 / math.sqrt(embed_dim)
        self.embedding = nn.Parameter(torch.empty(input_dim, embed_dim).uniform_(-std, std))
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)

    def forward(
        self, td: TensorDictBase, **kwargs: Any
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Embed and encode the nodes.

        Args:
            td: Reset state ``[B]`` with ``locs`` ``[B, N, 2]``.
            kwargs: Ignored.

        Returns:
            ``embedded`` ``[B, N, embed_dim]`` (decoder inputs), ``enc_h`` ``[B, N, hidden_dim]`` (attention
            references), and the final LSTM state ``h_T``, ``c_T`` ``[B, hidden_dim]``.
        """
        locs = cast(torch.Tensor, td["locs"])
        embedded = torch.matmul(locs, self.embedding)
        zeros = torch.zeros(1, locs.size(0), self.hidden_dim, device=locs.device, dtype=embedded.dtype)
        enc_h, (h_t, c_t) = self.lstm(embedded, (zeros, zeros))
        return embedded, enc_h, h_t[-1], c_t[-1]


__all__ = ["PointerNetworkEncoder"]
