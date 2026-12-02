"""Operator-selection decoder of the hybrid two-stage policy.

Adapted from WSmart-Route ``logic/src/models/core/hybrid_attention_model/improvement_step_decoder.py``: the mean of
the node embeddings is projected and mapped by an MLP to one score per local-search operator.

Interface note: upstream returned an all-False mask documented as "all operators available"; the port returns an
all-True mask, matching the port-wide convention True = feasible. Unlike the base
:class:`~src.models.nco.common.improvement.decoder.ImprovementDecoder` it returns ``(logits, mask)`` (as upstream).

Attributes:
    ImprovementStepDecoder: ``node embeddings -> operator logits``.

Example:
    >>> dec = ImprovementStepDecoder(embed_dim=16, n_operators=3, hidden_dim=32)
    >>> logits, mask = dec(td, torch.randn(4, 11, 16))
    >>> logits.shape
    torch.Size([4, 3])
"""

from __future__ import annotations

from typing import Any

import torch
from tensordict import TensorDictBase
from torch import nn

from ..common.improvement.decoder import ImprovementDecoder


class ImprovementStepDecoder(ImprovementDecoder):
    """Scores the local-search operators from the pooled graph embedding.

    Attributes:
        output_head: ``Linear -> ReLU -> Linear(n_operators)``.
        context_projection: Projection of the pooled embedding.
    """

    def __init__(self, embed_dim: int = 128, n_operators: int = 6, hidden_dim: int = 128) -> None:
        """Build the decoder.

        Args:
            embed_dim: Node embedding dimension.
            n_operators: Number of operators.
            hidden_dim: MLP hidden dimension.
        """
        super().__init__(embed_dim=embed_dim)
        self.output_head = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, n_operators)
        )
        self.context_projection = nn.Linear(embed_dim, embed_dim)

    def forward(
        self,
        td: TensorDictBase,
        embeddings: torch.Tensor | tuple[torch.Tensor, ...],
        env: Any = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Operator logits.

        Args:
            td: State (unused).
            embeddings: Node embeddings ``[B, N, E]`` (or a tuple whose first item they are).
            env: Unused.
            kwargs: Unused.

        Returns:
            ``(logits [B, n_operators], mask [B, n_operators])`` with an all-True mask.
        """
        if isinstance(embeddings, tuple):
            embeddings = embeddings[0]
        logits = self.output_head(self.context_projection(embeddings.mean(dim=1)))
        return logits, torch.ones_like(logits, dtype=torch.bool)


__all__ = ["ImprovementStepDecoder"]
