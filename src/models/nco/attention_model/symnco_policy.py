"""Sym-NCO policy: the Attention Model plus a projection head for the invariance loss.

Adapted from WSmart-Route ``logic/src/models/core/attention_model/symnco_policy.py``. Model from "Sym-NCO:
Leveraging Symmetricity for Neural Combinatorial Optimization" (2022, arXiv:2205.13209): a 3-layer MLP maps the
initial node embeddings of each (augmented) instance into the space where
:func:`~src.pipeline.nco.symnco.invariance_loss` compares the augmentations of one instance. The projection is
applied to the init (pre-encoder) embeddings, as upstream does.

Difference from upstream (interface level): instead of asking the parent for ``init_embeds`` through a
``return_init_embeds`` flag, the policy recomputes them with
:meth:`~src.models.nco.attention_model.policy.AttentionModelPolicy.init_embeddings` (a deterministic
linear map of the same state, so the values and gradients are the same).

Attributes:
    SymNCOPolicy: The policy (registered as ``"nco_symnco"``).

Example:
    >>> policy = SymNCOPolicy("tsp", embed_dim=128)
    >>> out = policy(td, env, strategy="multistart_sampling")
    >>> out["proj_embeddings"].shape  # [B, N + 1, E] (rows of td, before multistart expansion)
"""

from __future__ import annotations

from typing import Any

import torch
from tensordict import TensorDictBase
from torch import nn

from ...registry import register_model
from .policy import AttentionModelPolicy


@register_model("nco_symnco")
class SymNCOPolicy(AttentionModelPolicy):
    """Attention Model with the Sym-NCO projection head.

    Attributes:
        use_projection_head: Whether :meth:`forward` returns ``proj_embeddings``.
        projection_head: ``Linear -> ReLU -> Linear -> ReLU -> Linear`` (``E -> E``).
    """

    def __init__(self, env_name: str, embed_dim: int = 128, use_projection_head: bool = True, **kwargs: Any) -> None:
        """Build the policy.

        Args:
            env_name: Problem name.
            embed_dim: Embedding dimension.
            use_projection_head: Build and apply the projection head.
            kwargs: :class:`AttentionModelPolicy` arguments.
        """
        super().__init__(env_name, embed_dim=embed_dim, **kwargs)
        self.use_projection_head = use_projection_head
        if use_projection_head:
            self.projection_head = nn.Sequential(
                nn.Linear(embed_dim, embed_dim),
                nn.ReLU(),
                nn.Linear(embed_dim, embed_dim),
                nn.ReLU(),
                nn.Linear(embed_dim, embed_dim),
            )

    def forward(self, td: TensorDictBase, env: Any = None, strategy: str = "sampling", **kwargs: Any) -> dict[str, Any]:
        """Decode as the Attention Model, then add the init and projected embeddings.

        Args:
            td: Reset state ``[B]``.
            env: Environment.
            strategy: Decoding strategy.
            kwargs: :meth:`AutoregressivePolicy.forward` options.

        Returns:
            The policy output plus ``init_embeds`` ``[B, N + 1, E]`` and, with the projection head,
            ``proj_embeddings`` ``[B, N + 1, E]`` (one row per row of ``td``, before any multistart expansion).
        """
        out = super().forward(td, env, strategy=strategy, **kwargs)
        init_embeds: torch.Tensor = self.init_embeddings(td)
        out["init_embeds"] = init_embeds
        if self.use_projection_head:
            out["proj_embeddings"] = self.projection_head(init_embeds)
        return out


__all__ = ["SymNCOPolicy"]
