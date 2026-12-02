"""Pointer attention whose glimpse projection is a mixture of experts.

Adapted from WSmart-Route ``logic/src/models/subnets/modules/pointer_attn_moe.py``. A multi-head attention glimpse
of the query over the node keys is passed through a :class:`~src.models.nco.subnets.modules.moe_layer.MoE`
(linear experts without bias) and compared with the logit keys by a scaled dot product. This is the decoder MoE of
"MVMoE: Multi-Task Vehicle Routing Solver with Mixture-of-Experts" (2024, arXiv:2405.01029).

Mask convention change: upstream passed its mask straight to its attention module (True = blocked there) while its
docstring said True = valid. Here ``attn_mask`` uses **True = feasible** (the env convention) and is inverted for
the zoo :class:`~src.models.attention.multi_head_attention.MultiHeadAttention` (True = blocked). The NaN check
raises :class:`~src.exceptions.EnvironmentError` instead of an ``assert``. With ``mask_inner=False`` no mask reaches
the glimpse attention at all (upstream still passed its unexpanded mask there, which made the flag only control the
expansion); the port reads the flag literally, as the glimpse decoder does.

Attributes:
    PointerAttnMoE: Glimpse attention + MoE projection + pointer logits.

Example:
    >>> ptr = PointerAttnMoE(embed_dim=16, num_heads=2)
    >>> q, k = torch.randn(3, 1, 16), torch.randn(3, 10, 16)
    >>> ptr(q, k, k, k).shape
    torch.Size([3, 1, 10])
"""

from __future__ import annotations

import math

import torch
from torch import nn

from .....exceptions import EnvironmentError as DecodeError
from ....attention.multi_head_attention import MultiHeadAttention
from .moe_layer import MoE


class PointerAttnMoE(nn.Module):
    """Pointer attention with an MoE glimpse projection.

    Attributes:
        embed_dim: Model dimension.
        check_nan: Raise when the logits contain NaN.
        mask_inner: Mask infeasible nodes inside the glimpse attention.
        mha: Glimpse attention.
        moe_out: MoE projection of the glimpse.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        num_experts: int = 4,
        k: int = 2,
        noisy_gating: bool = True,
        mask_inner: bool = True,
        check_nan: bool = True,
    ) -> None:
        """Build the module.

        Args:
            embed_dim: Model dimension.
            num_heads: Glimpse attention heads.
            num_experts: Number of experts.
            k: Experts per query.
            noisy_gating: Noisy gating in training.
            mask_inner: Mask infeasible nodes in the glimpse attention.
            check_nan: Check the logits for NaN.
        """
        super().__init__()
        self.embed_dim = embed_dim
        self.check_nan = check_nan
        self.mask_inner = mask_inner
        self.mha = MultiHeadAttention(n_heads=num_heads, input_dim=embed_dim, embed_dim=embed_dim)
        self.moe_out = MoE(
            input_size=embed_dim,
            output_size=embed_dim,
            num_experts=num_experts,
            k=k,
            noisy_gating=noisy_gating,
            out_bias=False,
        )

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        logit_key: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Pointer logits.

        Args:
            query: ``[B, S, E]``.
            key: Glimpse keys ``[B, N, E]`` (the attention module projects them itself).
            value: Unused: the glimpse attention takes its values from ``key`` (as upstream).
            logit_key: Pointer keys ``[B, N, E]``.
            attn_mask: Feasible nodes ``[B, N]`` or ``[B, S, N]`` (True = feasible).

        Returns:
            Unclipped logits ``[B, S, N]`` (scaled by ``1/sqrt(E)``).

        Raises:
            DecodeError: If ``check_nan`` and the logits contain NaN.
        """
        num_steps = query.size(1)
        mha_mask = None
        if self.mask_inner and attn_mask is not None:
            blocked = ~attn_mask.bool()
            mha_mask = blocked.unsqueeze(1).expand(-1, num_steps, -1) if blocked.dim() == 2 else blocked
        glimpse = self.mha(query, key, mask=mha_mask)
        glimpse_moe = self.moe_out(glimpse)
        logits = torch.matmul(glimpse_moe, logit_key.transpose(-2, -1)) / math.sqrt(self.embed_dim)
        if self.check_nan and bool(torch.isnan(logits).any()):
            raise DecodeError("PointerAttnMoE logits contain NaN")
        return logits


__all__ = ["PointerAttnMoE"]
