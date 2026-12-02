"""Static and dynamic (state-dependent) key/value updates for attention decoders.

Adapted from WSmart-Route ``logic/src/models/subnets/embeddings/static.py`` and ``dynamic.py``.

Attributes:
    StaticEmbedding: No update (three scalar zeros).
    DynamicEmbedding: Projects ``td["dynamic_context"]`` (or the visited flags) to glimpse key, glimpse value
        and logit key updates ``[B, N, E]`` each.

Example:
    >>> gk, gv, lk = DynamicEmbedding(128)(td)
"""

from __future__ import annotations

from typing import Any, cast

import torch
from tensordict import TensorDictBase
from torch import nn

from .registry import DYNAMIC_EMBEDDING_REGISTRY, register_embedding


@register_embedding(DYNAMIC_EMBEDDING_REGISTRY, "static")
class StaticEmbedding(nn.Module):
    """No dynamic update."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Initialise (arguments ignored).

        Args:
            args: Ignored.
            kwargs: Ignored.
        """
        super().__init__()

    def forward(self, td: TensorDictBase) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Zero updates.

        Args:
            td: State.

        Returns:
            Three scalar zeros.
        """
        zero = torch.tensor(0.0, device=td.device)
        return zero, zero.clone(), zero.clone()


@register_embedding(DYNAMIC_EMBEDDING_REGISTRY, "dynamic")
class DynamicEmbedding(nn.Module):
    """State-dependent key/value updates.

    Attributes:
        embed_dim: Embedding dimension.
        project_dynamic: ``Linear(dynamic_node_dim -> 3 * embed_dim, bias=False)``.
    """

    def __init__(self, embed_dim: int, dynamic_node_dim: int = 1) -> None:
        """Build the projection.

        Args:
            embed_dim: Embedding dimension.
            dynamic_node_dim: Dynamic features per node.
        """
        super().__init__()
        self.embed_dim = embed_dim
        self.project_dynamic = nn.Linear(dynamic_node_dim, 3 * embed_dim, bias=False)

    def forward(self, td: TensorDictBase) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Updates from ``dynamic_context`` ``[B, N, d]`` or ``visited`` ``[B, N]``.

        Args:
            td: State.

        Returns:
            ``(glimpse_key, glimpse_val, logit_key)`` updates ``[B, N, E]`` (scalar zeros without features).
        """
        if "dynamic_context" in td:
            feat = cast(torch.Tensor, td["dynamic_context"])
        elif "visited" in td:
            feat = cast(torch.Tensor, td["visited"]).float().unsqueeze(-1)
        else:
            zero = torch.tensor(0.0, device=td.device)
            return zero, zero.clone(), zero.clone()
        glimpse_key, glimpse_val, logit_key = self.project_dynamic(feat).chunk(3, dim=-1)
        return glimpse_key, glimpse_val, logit_key


__all__ = ["DynamicEmbedding", "StaticEmbedding"]
