"""DACT decoder: node-pair (2-opt) move selection from the two aspects.

Adapted from WSmart-Route ``logic/src/models/core/dact/decoder.py``. Paper: "Learning to Iteratively Solve Routing
Problems with Dual-Aspect Collaborative Transformer" (2021, arXiv:2110.02544), section 4.3.

* Max-pooling context augmentation of each aspect: ``h_hat = W_local h + W_global max(h)``.
* Multi-head compatibility per aspect gives ``2m`` proposal matrices ``[B, N, N]``.
* A feed-forward aggregation MLP (``2m -> 32 -> 32 -> 1``) merges them; ``C * tanh`` clipping (``C = 6``) and a
  masked diagonal give the logits of the pair ``(i, j)`` over ``N * N`` entries.

Changes from upstream: a ``move`` ``[B, 2]`` is scored instead of chosen (replay), and the selection code is the
shared :func:`~src.models.nco.improvement_moves.select_index`. The upstream check against legacy checkpoint keys
(``project_q`` / ``project_k``) of an older WSmart-Route decoder is not ported: no such checkpoints exist here.

Attributes:
    DACTDecoder: Pairwise move decoder.

Example:
    >>> log_p, move = DACTDecoder(embed_dim=64, num_heads=4)(state, (h, g), env, strategy="sampling")
"""

from __future__ import annotations

import math
from typing import Any

import torch
from tensordict import TensorDictBase
from torch import nn

from ..common.improvement import ImprovementDecoder
from ..improvement_moves import SeededSamplerMixin, select_index
from .encoder import _fit_heads


class DACTDecoder(SeededSamplerMixin, ImprovementDecoder):
    """DACT pairwise move decoder.

    Attributes:
        num_heads: Compatibility heads ``m``.
        head_dim: Per-head dimension.
        scale: ``1 / sqrt(head_dim)``.
        tanh_clipping: Clipping constant ``C``.
        seed: Seed of the sampling generator.
        generator: Sampling generator.
    """

    def __init__(
        self,
        embed_dim: int = 128,
        num_heads: int = 4,
        tanh_clipping: float = 6.0,
        seed: int = 42,
        **kwargs: Any,
    ) -> None:
        """Build the decoder.

        Args:
            embed_dim: Embedding dimension.
            num_heads: Compatibility heads (reduced to a divisor of ``embed_dim`` when needed).
            tanh_clipping: Clipping constant ``C``.
            seed: Seed of the sampling generator.
            kwargs: ``device`` of the generator; others ignored.
        """
        super().__init__(embed_dim=embed_dim)
        self.tanh_clipping = tanh_clipping
        self.seed = seed
        self.generator = torch.Generator(device=kwargs.get("device", "cpu")).manual_seed(seed)
        num_heads = _fit_heads(embed_dim, num_heads)
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.W_h_local = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W_h_global = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W_g_local = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W_g_global = nn.Linear(embed_dim, embed_dim, bias=False)
        self.project_qh = nn.Linear(embed_dim, embed_dim, bias=False)
        self.project_kh = nn.Linear(embed_dim, embed_dim, bias=False)
        self.project_qg = nn.Linear(embed_dim, embed_dim, bias=False)
        self.project_kg = nn.Linear(embed_dim, embed_dim, bias=False)
        # Position aspect adapter, used only when the encoder returns a single tensor.
        self.pos_adapter = nn.Linear(embed_dim, embed_dim)
        self.ffa = nn.Sequential(
            nn.Linear(2 * num_heads, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 1)
        )

    def _compat(self, x: torch.Tensor, q: nn.Linear, k: nn.Linear) -> torch.Tensor:
        """Multi-head compatibility matrices.

        Args:
            x: ``[B, N, d]``.
            q: Query projection.
            k: Key projection.

        Returns:
            ``[B, m, N, N]``.
        """
        bs, n, _ = x.shape
        qh = q(x).view(bs, n, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        kh = k(x).view(bs, n, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        return torch.matmul(qh, kh.transpose(-2, -1)) * self.scale

    def pair_logits(self, embeddings: torch.Tensor | tuple[torch.Tensor, ...]) -> torch.Tensor:
        """Logits of every node pair, flattened ``[B, N * N]`` (diagonal = ``-inf``).

        Args:
            embeddings: ``(h, g)`` or a single tensor ``h``.

        Returns:
            Logits.
        """
        if isinstance(embeddings, (tuple, list)) and len(embeddings) >= 2:
            h, g = embeddings[0], embeddings[1]
        else:
            h = embeddings[0] if isinstance(embeddings, (tuple, list)) else embeddings
            g = self.pos_adapter(h)
        bs, n, _ = h.shape
        h_hat = self.W_h_local(h) + self.W_h_global(h.max(dim=1, keepdim=True).values)
        g_hat = self.W_g_local(g) + self.W_g_global(g.max(dim=1, keepdim=True).values)
        y_h = self._compat(h_hat, self.project_qh, self.project_kh)
        y_g = self._compat(g_hat, self.project_qg, self.project_kg)
        proposals = torch.cat([y_h, y_g], dim=1).permute(0, 2, 3, 1)
        scores = self.tanh_clipping * torch.tanh(self.ffa(proposals).squeeze(-1))
        diag = torch.eye(n, device=h.device, dtype=torch.bool).unsqueeze(0).expand(bs, -1, -1)
        return scores.masked_fill(diag, float("-inf")).view(bs, -1)

    def forward(
        self,
        td: TensorDictBase,
        embeddings: torch.Tensor | tuple[torch.Tensor, ...],
        env: Any,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Choose (or score) the node pair of the next 2-opt move.

        Args:
            td: State.
            embeddings: Encoder output.
            env: Environment (unused).
            kwargs: ``strategy`` and ``move`` (a given pair ``[B, 2]`` to score).

        Returns:
            ``(log_p [B], move [B, 2])`` with node ids ``(i, j)``.
        """
        logits = self.pair_logits(embeddings)
        n = math.isqrt(logits.size(-1))
        move = kwargs.get("move")
        given = move[:, 0].long() * n + move[:, 1].long() if move is not None else None
        index, log_p = select_index(logits, kwargs.get("strategy", "greedy"), self.generator, given)
        actions = torch.stack([torch.div(index, n, rounding_mode="floor"), index % n], dim=-1)
        return log_p, actions


__all__ = ["DACTDecoder"]
