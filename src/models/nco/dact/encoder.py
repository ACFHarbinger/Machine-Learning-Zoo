"""DACT encoder: dual-aspect collaborative transformer over node and cyclic-position embeddings.

Adapted from WSmart-Route ``logic/src/models/core/dact/encoder.py``. Paper: "Learning to Iteratively Solve Routing
Problems with Dual-Aspect Collaborative Transformer" (2021, arXiv:2110.02544), sections 4.1-4.2.

Two streams are kept through every layer: node feature embeddings ``h`` (coordinates) and positional feature
embeddings ``g`` (cyclic positional encoding of each node's rank in the current tour). Each layer computes
self-attention correlations per aspect, shares them across aspects as referential attention, then applies
aspect-specific feed-forward sub-layers with layer normalisation.

Change from upstream: the coordinates come from :meth:`TSPkoptEnv.full_locs` (depot first), which is the same
concatenation upstream wrote inline.

Attributes:
    DACAttLayer: One dual-aspect collaborative attention layer.
    DACTEncoder: Encoder returning ``(h, g)``.

Example:
    >>> h, g = DACTEncoder(embed_dim=64, num_layers=2, num_heads=4)(state)
"""

from __future__ import annotations

import math
from typing import Any, cast

import torch
import torch.nn.functional as F
from tensordict import TensorDictBase
from torch import nn

from ..common.improvement import ImprovementEncoder
from ..subnets.modules import Normalization


def _fit_heads(embed_dim: int, num_heads: int) -> int:
    """Largest head count ``<= num_heads`` dividing ``embed_dim`` (upstream fallback).

    Args:
        embed_dim: Embedding dimension.
        num_heads: Requested heads.

    Returns:
        Usable head count.
    """
    if embed_dim % num_heads == 0:
        return num_heads
    divisors = [d for d in range(1, num_heads + 1) if embed_dim % d == 0]
    return max(divisors) if divisors else 1


def node_coordinates(td: TensorDictBase) -> torch.Tensor:
    """Depot followed by the customers ``[B, N+1, 2]``.

    Args:
        td: State with ``depot`` ``[B, 2]`` and customer-only ``locs`` ``[B, N, 2]``.

    Returns:
        Coordinates.
    """
    depot = cast(torch.Tensor, td["depot"])
    depot = depot.unsqueeze(1) if depot.dim() == 2 else depot
    return torch.cat([depot, cast(torch.Tensor, td["locs"])], dim=1)


class DACAttLayer(nn.Module):
    """Dual-aspect collaborative attention layer (Eq. 5-10 of the paper).

    Attributes:
        num_heads: Attention heads.
        head_dim: Per-head dimension.
        scale: ``1 / sqrt(head_dim)``.
    """

    def __init__(self, embed_dim: int, num_heads: int = 4) -> None:
        """Build the layer.

        Args:
            embed_dim: Embedding dimension.
            num_heads: Attention heads (reduced to a divisor of ``embed_dim`` when needed).
        """
        super().__init__()
        num_heads = _fit_heads(embed_dim, num_heads)
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.W_h_q = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W_h_k = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W_h_v = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W_h_vref = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W_h_o = nn.Linear(embed_dim * 2, embed_dim, bias=False)

        self.W_g_q = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W_g_k = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W_g_v = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W_g_vref = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W_g_o = nn.Linear(embed_dim * 2, embed_dim, bias=False)

        self.norm_h1 = Normalization(embed_dim, "layer")
        self.norm_g1 = Normalization(embed_dim, "layer")
        self.ffn_h = nn.Sequential(nn.Linear(embed_dim, embed_dim * 4), nn.ReLU(), nn.Linear(embed_dim * 4, embed_dim))
        self.norm_h2 = Normalization(embed_dim, "layer")
        self.ffn_g = nn.Sequential(nn.Linear(embed_dim, embed_dim * 4), nn.ReLU(), nn.Linear(embed_dim * 4, embed_dim))
        self.norm_g2 = Normalization(embed_dim, "layer")

    def _heads(self, x: torch.Tensor, proj: nn.Linear) -> torch.Tensor:
        """Project and split into heads.

        Args:
            x: ``[B, N, d]``.
            proj: Projection.

        Returns:
            ``[B, m, N, dk]``.
        """
        bs, n, _ = x.shape
        return proj(x).view(bs, n, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

    def forward(self, h: torch.Tensor, g: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Refine both aspects.

        Args:
            h: Node embeddings ``[B, N, d]``.
            g: Positional embeddings ``[B, N, d]``.

        Returns:
            ``(h, g)``, each ``[B, N, d]``.
        """
        bs, n, d = h.shape
        alpha_h = F.softmax(
            torch.matmul(self._heads(h, self.W_h_q), self._heads(h, self.W_h_k).transpose(-2, -1)) * self.scale,
            dim=-1,
        )
        alpha_g = F.softmax(
            torch.matmul(self._heads(g, self.W_g_q), self._heads(g, self.W_g_k).transpose(-2, -1)) * self.scale,
            dim=-1,
        )

        val_h = torch.matmul(alpha_h, self._heads(h, self.W_h_v)).permute(0, 2, 1, 3).contiguous().view(bs, n, d)
        val_h_ref = torch.matmul(alpha_g, self._heads(h, self.W_h_vref)).permute(0, 2, 1, 3).contiguous().view(bs, n, d)
        h_attn = self.W_h_o(torch.cat([val_h, val_h_ref], dim=-1))

        val_g = torch.matmul(alpha_g, self._heads(g, self.W_g_v)).permute(0, 2, 1, 3).contiguous().view(bs, n, d)
        val_g_ref = torch.matmul(alpha_h, self._heads(g, self.W_g_vref)).permute(0, 2, 1, 3).contiguous().view(bs, n, d)
        g_attn = self.W_g_o(torch.cat([val_g, val_g_ref], dim=-1))

        h_mid = self.norm_h1(h + h_attn)
        g_mid = self.norm_g1(g + g_attn)
        return self.norm_h2(h_mid + self.ffn_h(h_mid)), self.norm_g2(g_mid + self.ffn_g(g_mid))


class DACTEncoder(ImprovementEncoder):
    """Dual-aspect collaborative encoder.

    Attributes:
        node_init: Coordinate projection.
        pos_init: Projection of the cyclic positional encoding.
        layers: DAC-Att layers.
        pos_type: Positional encoding type (only ``"CPE"``, as upstream).
    """

    def __init__(
        self,
        embed_dim: int = 128,
        num_layers: int = 3,
        num_heads: int = 4,
        pos_type: str = "CPE",
        **kwargs: Any,
    ) -> None:
        """Build the encoder.

        Args:
            embed_dim: Embedding dimension.
            num_layers: DAC-Att layers.
            num_heads: Attention heads.
            pos_type: Positional encoding type (kept for upstream compatibility).
            kwargs: Ignored.
        """
        super().__init__(embed_dim=embed_dim)
        self.pos_type = pos_type
        self.node_init = nn.Linear(2, embed_dim)
        self.pos_init = nn.Linear(embed_dim, embed_dim, bias=False)
        self.layers = nn.ModuleList([DACAttLayer(embed_dim=embed_dim, num_heads=num_heads) for _ in range(num_layers)])

    def cyclic_positions(self, solution: torch.Tensor, n_nodes: int) -> torch.Tensor:
        """Multi-dimensional cyclic positional encoding of each node's rank in the tour (Eq. 4 and 13).

        Args:
            solution: Tours ``[B, N]``.
            n_nodes: Node count.

        Returns:
            Encodings ``[B, N, embed_dim]`` in node order.
        """
        bs = solution.size(0)
        device = solution.device
        dim = self.embed_dim
        half_dim = dim // 2
        rank = torch.zeros(bs, n_nodes, dtype=torch.float32, device=device)
        positions = torch.arange(n_nodes, dtype=torch.float32, device=device).unsqueeze(0).expand(bs, -1)
        rank.scatter_(1, solution.long(), positions)

        d = torch.arange(dim, device=device, dtype=torch.float32)
        n_pow = max(float(n_nodes) ** (1.0 / max(half_dim, 1)), 1.0)
        term1 = (3.0 * torch.floor(d / 3.0) + 1.0) / dim
        lambda_d_low = term1 * (float(n_nodes) - n_pow) + n_pow
        lambda_d = torch.where(d < half_dim, lambda_d_low, torch.tensor(float(n_nodes), device=device))
        lambda_d = torch.clamp(lambda_d, min=1e-4)

        rank_exp = rank.unsqueeze(-1)
        lambda_exp = lambda_d.unsqueeze(0).unsqueeze(0)
        ceil_term = torch.ceil(float(n_nodes) / lambda_exp)
        z = (rank_exp / max(float(n_nodes), 1.0)) * lambda_exp * ceil_term
        pattern = torch.abs((z % (2.0 * lambda_exp)) - lambda_exp)
        phase = (2.0 * torch.pi / lambda_exp) * pattern
        is_even = (torch.arange(dim, device=device) % 2 == 0).unsqueeze(0).unsqueeze(0)
        return torch.where(is_even, torch.sin(phase), torch.cos(phase))

    def forward(self, td: TensorDictBase, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode the instance and its current tour.

        Args:
            td: State with ``depot``, ``locs`` and (optionally) ``solution``.
            kwargs: Ignored.

        Returns:
            ``(h, g)``, each ``[B, N+1, embed_dim]``.
        """
        nodes = node_coordinates(td)
        h = self.node_init(nodes)
        bs, n, _ = nodes.shape
        if "solution" in td:
            solution = cast(torch.Tensor, td["solution"])
        else:
            solution = torch.arange(n, device=h.device).unsqueeze(0).expand(bs, -1)
        g = self.pos_init(self.cyclic_positions(solution, n))
        for layer in self.layers:
            h, g = layer(h, g)
        return h, g


__all__ = ["DACAttLayer", "DACTEncoder", "node_coordinates"]
