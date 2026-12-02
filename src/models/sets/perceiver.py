"""
Perceiver: iterative cross-attention from a small latent array to a large input array.

A learned latent array of ``num_latents x latent_dim`` cross-attends to the ``M`` input elements
(cost ``O(M N)`` rather than ``O(M^2)``), then a latent Transformer self-attends within the latents
(cost independent of ``M``). The cross-attend + latent-Transformer pair is repeated ``depth`` times;
as in the paper, the latent Transformer is shared across all repeats and every cross-attend after
the first shares weights. Inputs are tagged with Fourier position features
``[x, sin(pi f_k x), cos(pi f_k x)]`` with ``f_k`` spaced linearly from 1 to ``max_freq / 2``.

Without position features the model is permutation-invariant over the input elements; with them,
permuting ``(x, pos)`` pairs together leaves the output unchanged.

Reference:
    Perceiver: General Perception with Iterative Attention, 2021, arXiv:2103.03206 (ICML 2021).
"""

from __future__ import annotations

import math
from typing import cast

import torch
from torch import nn

from ...exceptions import ConfigurationError
from ...utils.registry import register_model
from ..base import BaseModel

__all__ = ["CrossAttentionBlock", "LatentSelfAttentionBlock", "Perceiver", "fourier_encode"]


def fourier_encode(pos: torch.Tensor, max_freq: float, num_bands: int) -> torch.Tensor:
    """Fourier position features.

    Args:
        pos: Positions in ``[-1, 1]`` of shape ``(..., d)``.
        max_freq: Maximum (Nyquist) frequency ``mu``; bands span ``1 .. mu / 2``.
        num_bands: Number of frequency bands ``K`` per axis.

    Returns:
        Tensor ``(..., d * (2 K + 1))`` holding ``[pos, sin(pi f pos), cos(pi f pos)]`` per axis.
    """
    freqs = torch.linspace(1.0, max_freq / 2.0, num_bands, device=pos.device, dtype=pos.dtype)
    scaled = pos.unsqueeze(-1) * freqs * math.pi  # (..., d, K)
    feats = torch.cat([pos.unsqueeze(-1), scaled.sin(), scaled.cos()], dim=-1)
    return feats.flatten(-2)


class _FeedForward(nn.Module):
    def __init__(self, dim: int, mult: int) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim * mult), nn.GELU(), nn.Linear(dim * mult, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, self.net(x))


class CrossAttentionBlock(nn.Module):
    """Pre-norm cross-attention from latents to inputs, followed by a residual MLP."""

    def __init__(self, latent_dim: int, input_dim: int, num_heads: int = 1, ff_mult: int = 4) -> None:
        """Initialise the block.

        Args:
            latent_dim: Latent feature size.
            input_dim: Input feature size (after position features).
            num_heads: Attention heads (the paper uses a single cross-attention head).
            ff_mult: MLP widening factor.
        """
        super().__init__()
        self.norm_latents = nn.LayerNorm(latent_dim)
        self.norm_inputs = nn.LayerNorm(input_dim)
        self.attn = nn.MultiheadAttention(latent_dim, num_heads, kdim=input_dim, vdim=input_dim, batch_first=True)
        self.ff = _FeedForward(latent_dim, ff_mult)

    def forward(self, latents: torch.Tensor, inputs: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Update the latents from the inputs.

        Args:
            latents: ``(B, N, latent_dim)``.
            inputs: ``(B, M, input_dim)``.
            mask: Optional boolean mask ``(B, M)``; ``True`` marks real inputs.

        Returns:
            Updated latents ``(B, N, latent_dim)``.
        """
        kv = self.norm_inputs(inputs)
        a, _ = self.attn(
            self.norm_latents(latents),
            kv,
            kv,
            key_padding_mask=None if mask is None else ~mask.to(dtype=torch.bool),
            need_weights=False,
        )
        latents = latents + a
        return latents + self.ff(latents)


class LatentSelfAttentionBlock(nn.Module):
    """Pre-norm Transformer block over the latent array."""

    def __init__(self, latent_dim: int, num_heads: int, ff_mult: int = 4) -> None:
        """Initialise the block.

        Args:
            latent_dim: Latent feature size.
            num_heads: Attention heads.
            ff_mult: MLP widening factor.
        """
        super().__init__()
        self.norm = nn.LayerNorm(latent_dim)
        self.attn = nn.MultiheadAttention(latent_dim, num_heads, batch_first=True)
        self.ff = _FeedForward(latent_dim, ff_mult)

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        """Self-attend within the latents.

        Args:
            latents: ``(B, N, latent_dim)``.

        Returns:
            Updated latents of the same shape.
        """
        h = self.norm(latents)
        a, _ = self.attn(h, h, h, need_weights=False)
        latents = latents + a
        return latents + self.ff(latents)


@register_model("perceiver")
class Perceiver(BaseModel):
    """Perceiver classifier/regressor with a latent bottleneck.

    Attributes:
        output_type: ``"prediction"`` returns logits, ``"embedding"`` the averaged latents.
        num_latents: Size ``N`` of the latent array (independent of the input length).
        latent_dim: Latent feature size.
        input_axis: Number of position axes for the Fourier features (0 disables them).
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        num_latents: int = 32,
        latent_dim: int = 64,
        depth: int = 2,
        self_per_cross: int = 2,
        cross_heads: int = 1,
        latent_heads: int = 4,
        ff_mult: int = 4,
        input_axis: int = 1,
        num_freq_bands: int = 8,
        max_freq: float = 32.0,
        weight_sharing: bool = True,
        output_type: str = "prediction",
    ) -> None:
        """Initialise the model.

        Args:
            input_dim: Feature size of each input element (before position features).
            output_dim: Output size of the classifier head.
            num_latents: Latent array size ``N``.
            latent_dim: Latent feature size ``D``.
            depth: Number of cross-attend + latent-Transformer repeats.
            self_per_cross: Latent self-attention blocks per repeat.
            cross_heads: Cross-attention heads.
            latent_heads: Latent self-attention heads.
            ff_mult: MLP widening factor.
            input_axis: Position axes for Fourier features; ``0`` disables position features.
            num_freq_bands: Fourier bands ``K`` per axis.
            max_freq: Maximum frequency ``mu`` (bands span ``1 .. mu / 2``).
            weight_sharing: Share the latent Transformer across repeats and the cross-attends after
                the first, as in the paper.
            output_type: ``"prediction"`` or ``"embedding"``.

        Raises:
            ConfigurationError: If ``depth`` is smaller than 1.
        """
        super().__init__()
        if depth < 1:
            raise ConfigurationError("Perceiver depth must be >= 1.")
        self.output_type = output_type
        self.num_latents = num_latents
        self.latent_dim = latent_dim
        self.input_axis = input_axis
        self.num_freq_bands = num_freq_bands
        self.max_freq = max_freq
        self.depth = depth
        full_dim = input_dim + input_axis * (2 * num_freq_bands + 1)

        self.latents = nn.Parameter(torch.empty(num_latents, latent_dim))
        nn.init.trunc_normal_(self.latents, std=0.02, a=-2.0, b=2.0)

        def make_cross() -> CrossAttentionBlock:
            return CrossAttentionBlock(latent_dim, full_dim, cross_heads, ff_mult)

        def make_latent() -> nn.ModuleList:
            return nn.ModuleList(
                LatentSelfAttentionBlock(latent_dim, latent_heads, ff_mult) for _ in range(self_per_cross)
            )

        n_cross = min(depth, 2) if weight_sharing else depth
        n_latent = 1 if weight_sharing else depth
        self.cross_blocks = nn.ModuleList(make_cross() for _ in range(n_cross))
        self.latent_blocks = nn.ModuleList(make_latent() for _ in range(n_latent))
        self.weight_sharing = weight_sharing
        self.head = nn.Sequential(nn.LayerNorm(latent_dim), nn.Linear(latent_dim, output_dim))

    def _with_positions(
        self, x: torch.Tensor, pos: torch.Tensor | None, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Append Fourier position features to ``x``.

        Without ``pos`` and with ``input_axis == 1``, the grid spans ``[-1, 1]`` over the *valid*
        elements of each sample: element ``r`` of ``L`` valid ones (in order) gets ``-1 + 2 r / (L - 1)``.
        Without a mask this is ``linspace(-1, 1, M)``; with a mask, padding does not shift the
        positions of the real elements. Padded slots get position 0 (they are masked out anyway).
        """
        if self.input_axis == 0:
            return x
        if pos is None:
            if self.input_axis != 1:
                raise ConfigurationError("Pass `pos` explicitly when input_axis > 1.")
            if mask is None:
                grid = torch.linspace(-1.0, 1.0, x.size(1), device=x.device, dtype=x.dtype)
                pos = grid.view(1, -1, 1).expand(x.size(0), -1, -1)
            else:
                valid = mask.to(dtype=torch.bool)
                rank = valid.long().cumsum(dim=1) - 1
                length = valid.sum(dim=1, keepdim=True)
                grid = -1.0 + 2.0 * rank.to(x.dtype) / (length - 1).clamp_min(1).to(x.dtype)
                pos = torch.where(valid, grid, torch.zeros_like(grid)).unsqueeze(-1)
        return torch.cat([x, fourier_encode(pos, self.max_freq, self.num_freq_bands)], dim=-1)

    def forward(  # type: ignore[override]
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        pos: torch.Tensor | None = None,
        return_embedding: bool | None = None,
        return_sequence: bool = False,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Inputs ``(B, M, input_dim)``.
            mask: Optional boolean mask ``(B, M)``; ``True`` marks real inputs.
            pos: Optional positions ``(B, M, input_axis)`` in ``[-1, 1]``; for ``input_axis == 1`` a
                uniform grid over the input index is used when omitted (over the valid elements only
                when ``mask`` is given, so trailing or interleaved padding does not shift positions).
            return_embedding: Return the averaged latents instead of logits. Defaults to
                ``output_type == "embedding"``.
            return_sequence: Return the final latent array ``(B, num_latents, latent_dim)``.

        Returns:
            Logits ``(B, output_dim)``, an embedding ``(B, latent_dim)`` or the latent array.
        """
        inputs = self._with_positions(x, pos, mask)
        z = self.latents.unsqueeze(0).expand(x.size(0), -1, -1)
        for i in range(self.depth):
            cross = self.cross_blocks[min(i, len(self.cross_blocks) - 1)]
            latent_stack = self.latent_blocks[0 if self.weight_sharing else i]
            z = cross(z, inputs, mask)
            for block in latent_stack:  # type: ignore[union-attr]
                z = block(z)
        if return_sequence:
            return z
        pooled = z.mean(dim=1)
        should_embed = return_embedding if return_embedding is not None else self.output_type == "embedding"
        if should_embed:
            return pooled
        return cast(torch.Tensor, self.head(pooled))
