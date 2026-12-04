"""
Set Transformer: attention-based set encoder and pooling decoder.

Building blocks (all permutation-equivariant except the pooling ``PMA``, which is invariant):

* ``MAB(X, Y) = LN(H + rFF(H))`` with ``H = LN(X + Multihead(X, Y, Y))`` (multihead attention block).
* ``SAB(X) = MAB(X, X)`` (set attention block, ``O(N^2)``).
* ``ISAB_m(X) = MAB(X, MAB(I, X))`` with ``m`` learned inducing points ``I`` (``O(N m)``).
* ``PMA_k(Z) = MAB(S, rFF(Z))`` with ``k`` learned seed vectors ``S`` (pooling by multihead attention).

``SetTransformer`` stacks an encoder of ISABs (or SABs), a ``PMA`` decoder, optional SABs on the
``k`` pooled vectors and a final linear layer. Attention reuses ``nn.MultiheadAttention``; padded
elements are excluded through its ``key_padding_mask``. As in the reference code, the queries are
always projected (``H = LN(fc_q(X) + Multihead(...))``). Differences from the reference code, all from
reusing ``nn.MultiheadAttention``: it applies its own query in-projection on top of ``fc_q(X)`` (the
residual still uses ``fc_q(X)``), it adds an output projection on the attention result before ``ln0``
that the reference does not have, and it scales logits by ``sqrt(dim / num_heads)`` (per head) where
the reference divides by ``sqrt(dim)``. ``PMA`` applies ``rFF(Z)`` as in the paper (the reference code
omits it).

Reference:
    Set Transformer: A Framework for Attention-based Permutation-Invariant Neural Networks, 2019,
    arXiv:1810.00825 (ICML 2019).
"""

from __future__ import annotations

from typing import cast

import torch
import torch.nn.functional as F
from torch import nn

from ...exceptions import ConfigurationError
from ...utils.registry import register_model
from ..base import BaseModel

__all__ = ["ISAB", "MAB", "PMA", "SAB", "SetTransformer"]


def _key_padding(mask: torch.Tensor | None) -> torch.Tensor | None:
    """Convert a ``True``-is-valid mask into ``nn.MultiheadAttention``'s ``True``-is-ignored mask."""
    return None if mask is None else ~mask.to(dtype=torch.bool)


class MAB(nn.Module):
    """Multihead attention block ``LN(H + relu(W H))`` with ``H = LN(X + Multihead(X, Y, Y))``.

    Attributes:
        dim: Output feature size.
    """

    def __init__(self, dim_q: int, dim_kv: int, dim: int, num_heads: int, layer_norm: bool = True) -> None:
        """Initialise the block.

        Args:
            dim_q: Feature size of the queries ``X``.
            dim_kv: Feature size of the keys/values ``Y``.
            dim: Model width (must be divisible by ``num_heads``).
            num_heads: Number of attention heads.
            layer_norm: Apply the two layer norms (the reference code makes them optional).

        Raises:
            ConfigurationError: If ``dim`` is not divisible by ``num_heads``.
        """
        super().__init__()
        if dim % num_heads != 0:
            raise ConfigurationError(f"MAB width {dim} must be divisible by num_heads={num_heads}.")
        self.dim = dim
        self.q_in = nn.Linear(dim_q, dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, kdim=dim_kv, vdim=dim_kv, batch_first=True)
        self.ln0: nn.Module = nn.LayerNorm(dim) if layer_norm else nn.Identity()
        self.ln1: nn.Module = nn.LayerNorm(dim) if layer_norm else nn.Identity()
        self.ff = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, y: torch.Tensor, y_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Attend from ``x`` to ``y``.

        Args:
            x: Queries ``(B, Nq, dim_q)``.
            y: Keys/values ``(B, Nk, dim_kv)``.
            y_mask: Optional boolean mask ``(B, Nk)``; ``True`` marks real elements of ``y``.

        Returns:
            Tensor of shape ``(B, Nq, dim)``.
        """
        q = self.q_in(x)
        a, _ = self.attn(q, y, y, key_padding_mask=_key_padding(y_mask), need_weights=False)
        h = self.ln0(q + a)
        return cast(torch.Tensor, self.ln1(h + F.relu(self.ff(h))))


class SAB(nn.Module):
    """Set attention block ``MAB(X, X)``."""

    def __init__(self, dim_in: int, dim: int, num_heads: int, layer_norm: bool = True) -> None:
        """Initialise the block.

        Args:
            dim_in: Input feature size.
            dim: Model width.
            num_heads: Number of attention heads.
            layer_norm: Use layer norms inside the MAB.
        """
        super().__init__()
        self.mab = MAB(dim_in, dim_in, dim, num_heads, layer_norm)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Self-attention over the set.

        Args:
            x: Sets ``(B, N, dim_in)``.
            mask: Optional boolean mask ``(B, N)``; ``True`` marks real elements.

        Returns:
            Tensor of shape ``(B, N, dim)``.
        """
        return cast(torch.Tensor, self.mab(x, x, mask))


class ISAB(nn.Module):
    """Induced set attention block ``MAB(X, MAB(I, X))`` with ``m`` learned inducing points."""

    def __init__(self, dim_in: int, dim: int, num_heads: int, num_inds: int, layer_norm: bool = True) -> None:
        """Initialise the block.

        Args:
            dim_in: Input feature size.
            dim: Model width.
            num_heads: Number of attention heads.
            num_inds: Number of inducing points ``m``.
            layer_norm: Use layer norms inside the MABs.
        """
        super().__init__()
        self.inducing = nn.Parameter(torch.empty(1, num_inds, dim))
        nn.init.xavier_uniform_(self.inducing)
        self.mab0 = MAB(dim, dim_in, dim, num_heads, layer_norm)
        self.mab1 = MAB(dim_in, dim, dim, num_heads, layer_norm)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Attend through the inducing points.

        Args:
            x: Sets ``(B, N, dim_in)``.
            mask: Optional boolean mask ``(B, N)``; ``True`` marks real elements.

        Returns:
            Tensor of shape ``(B, N, dim)``.
        """
        h = self.mab0(self.inducing.expand(x.size(0), -1, -1), x, mask)
        return cast(torch.Tensor, self.mab1(x, h))


class PMA(nn.Module):
    """Pooling by multihead attention ``MAB(S, rFF(Z))`` with ``k`` learned seed vectors."""

    def __init__(self, dim: int, num_heads: int, num_seeds: int, layer_norm: bool = True) -> None:
        """Initialise the block.

        Args:
            dim: Model width.
            num_heads: Number of attention heads.
            num_seeds: Number of seed vectors ``k`` (output set size).
            layer_norm: Use layer norms inside the MAB.
        """
        super().__init__()
        self.seeds = nn.Parameter(torch.empty(1, num_seeds, dim))
        nn.init.xavier_uniform_(self.seeds)
        self.rff = nn.Sequential(nn.Linear(dim, dim), nn.ReLU())
        self.mab = MAB(dim, dim, dim, num_heads, layer_norm)

    def forward(self, z: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Pool the set into ``k`` vectors.

        Args:
            z: Encoded sets ``(B, N, dim)``.
            mask: Optional boolean mask ``(B, N)``; ``True`` marks real elements.

        Returns:
            Tensor of shape ``(B, k, dim)``.
        """
        return cast(torch.Tensor, self.mab(self.seeds.expand(z.size(0), -1, -1), self.rff(z), mask))


@register_model("set_transformer")
class SetTransformer(BaseModel):
    """Set Transformer: ISAB/SAB encoder, PMA pooling, SAB decoder and a linear output.

    Attributes:
        output_type: ``"prediction"`` returns the linear outputs, ``"embedding"`` the pooled features.
        num_outputs: Number of PMA seeds ``k``; with ``k == 1`` the seed axis is squeezed.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        dim_hidden: int = 64,
        num_heads: int = 4,
        num_inds: int = 16,
        num_encoder_layers: int = 2,
        num_decoder_layers: int = 2,
        num_outputs: int = 1,
        layer_norm: bool = True,
        output_type: str = "prediction",
    ) -> None:
        """Initialise the model.

        Args:
            input_dim: Feature size of each set element.
            output_dim: Output size per pooled vector.
            dim_hidden: Model width.
            num_heads: Number of attention heads.
            num_inds: Inducing points per ISAB; ``0`` uses plain SABs in the encoder.
            num_encoder_layers: Number of encoder blocks.
            num_decoder_layers: Number of SABs applied to the pooled vectors.
            num_outputs: Number of PMA seeds ``k``.
            layer_norm: Use layer norms inside the MABs.
            output_type: ``"prediction"`` or ``"embedding"``.
        """
        super().__init__()
        self.output_type = output_type
        self.num_outputs = num_outputs
        self.encoder = nn.ModuleList()
        dim = input_dim
        for _ in range(num_encoder_layers):
            block: nn.Module = (
                ISAB(dim, dim_hidden, num_heads, num_inds, layer_norm)
                if num_inds > 0
                else SAB(dim, dim_hidden, num_heads, layer_norm)
            )
            self.encoder.append(block)
            dim = dim_hidden
        if dim != dim_hidden:
            self.encoder.append(_Project(dim, dim_hidden))
        self.pma = PMA(dim_hidden, num_heads, num_outputs, layer_norm)
        self.decoder = nn.ModuleList(
            SAB(dim_hidden, dim_hidden, num_heads, layer_norm) for _ in range(num_decoder_layers)
        )
        self.out = nn.Linear(dim_hidden, output_dim)

    def encode(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Permutation-equivariant encoding of every element.

        Args:
            x: Sets ``(B, N, input_dim)``.
            mask: Optional boolean mask ``(B, N)``; ``True`` marks real elements.

        Returns:
            Tensor of shape ``(B, N, dim_hidden)``.
        """
        h = x
        for block in self.encoder:
            h = block(h, mask)
        return h

    def forward(  # type: ignore[override]
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        return_embedding: bool | None = None,
        return_sequence: bool = False,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Sets ``(B, N, input_dim)``.
            mask: Optional boolean mask ``(B, N)``; ``True`` marks real elements.
            return_embedding: Return the decoded pooled features instead of linear outputs. Defaults to
                ``output_type == "embedding"``.
            return_sequence: Return the per-element encoder features ``(B, N, dim_hidden)``.

        Returns:
            ``(B, output_dim)`` (or ``(B, k, output_dim)`` when ``k > 1``), embeddings of width
            ``dim_hidden``, or per-element features.
        """
        h = self.encode(x, mask)
        if return_sequence:
            return h
        z = self.pma(h, mask)
        for block in self.decoder:
            z = block(z)
        should_embed = return_embedding if return_embedding is not None else self.output_type == "embedding"
        out = z if should_embed else self.out(z)
        return out.squeeze(1) if self.num_outputs == 1 else out


class _Project(nn.Module):
    """Mask-aware per-element linear projection (used when the encoder has no blocks)."""

    def __init__(self, dim_in: int, dim_out: int) -> None:
        super().__init__()
        self.linear = nn.Linear(dim_in, dim_out)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        del mask
        return cast(torch.Tensor, self.linear(x))
