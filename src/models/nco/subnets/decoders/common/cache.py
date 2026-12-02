"""Precomputed attention-decoder cache.

Adapted from WSmart-Route ``logic/src/models/subnets/decoders/common/cache.py``.

Attributes:
    AttentionDecoderCache: Node embeddings, graph context and projected keys/values.

Example:
    >>> cache = AttentionDecoderCache(node_embeddings=torch.randn(4, 10, 128))
    >>> cache[torch.tensor([0, 2])].node_embeddings.shape
    torch.Size([2, 10, 128])
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


def _index(value: torch.Tensor | None, key: int | slice | torch.Tensor) -> torch.Tensor | None:
    """Index a tensor (an int keeps the batch dimension).

    Args:
        value: Tensor or None.
        key: Index.

    Returns:
        The indexed tensor.
    """
    if value is None:
        return None
    return value[key].unsqueeze(0) if isinstance(key, int) else value[key]


@dataclass
class AttentionDecoderCache:
    """Values that stay fixed during decoding.

    Attributes:
        node_embeddings: ``[B, N, E]``.
        graph_context: ``[B, 1, E]`` (or ``[B, E]``).
        glimpse_key: Projected glimpse keys.
        glimpse_val: Projected glimpse values.
        logit_key: Projected logit keys.
    """

    node_embeddings: torch.Tensor
    graph_context: torch.Tensor | None = None
    glimpse_key: torch.Tensor | None = None
    glimpse_val: torch.Tensor | None = None
    logit_key: torch.Tensor | None = None

    def __getitem__(self, key: int | slice | torch.Tensor) -> AttentionDecoderCache:
        """Select batch rows.

        Args:
            key: Row index, slice or index tensor.

        Returns:
            The selected cache.
        """
        node_embeddings = _index(self.node_embeddings, key)
        assert node_embeddings is not None
        return AttentionDecoderCache(
            node_embeddings=node_embeddings,
            graph_context=_index(self.graph_context, key),
            glimpse_key=_index(self.glimpse_key, key),
            glimpse_val=_index(self.glimpse_val, key),
            logit_key=_index(self.logit_key, key),
        )


__all__ = ["AttentionDecoderCache"]
