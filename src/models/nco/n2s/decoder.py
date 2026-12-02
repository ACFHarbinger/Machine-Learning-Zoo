"""N2S decoder: request removal followed by conditional reinsertion.

Adapted from WSmart-Route ``logic/src/models/core/n2s/decoder.py`` and ``decoder_forward.py``. Paper: "Efficient
Neural Neighborhood Search for Pickup and Delivery Problems" (2022, arXiv:2204.11399), section 4.2.

1. Removal (Eq. 12-13): max-pooling context ``h_hat`` (Eq. 11); per-head tour-closeness scores ``lambda_i`` from
   the node's predecessor and successor; an MLP (``2m + 4 -> 32 -> 32 -> 1``) over the node's and its partner's
   scores plus four history features (removal count in a sliding window and the last three removal indicators);
   ``C * tanh`` clipping. The depot and delivery nodes are masked, so the removal picks a request by its pickup.
2. Reinsertion (Eq. 14-15): predecessor/successor preference matrices ``mu_p``, ``mu_s`` conditioned on the removed
   pickup and delivery, an MLP (``4m -> 32 -> 32 -> 1``) over every anchor pair ``(j, k)`` of the residual tour,
   with the removed nodes and pairs where ``k`` precedes ``j`` masked.

The move is ``[i+, i-, j, k]`` and its log-probability is ``log P(remove) + log P(reinsert | remove)``.

Changes from upstream: a given ``move`` ``[B, 4]`` is scored instead of chosen (replay); the shared
:func:`~src.models.nco.improvement_moves.select_index` does the selection; the legacy-checkpoint key check is not
ported (no such checkpoints exist here).

Attributes:
    N2SDecoder: Removal and reinsertion decoder.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from tensordict import TensorDictBase
from torch import nn

from ..common.improvement import ImprovementDecoder
from ..dact.encoder import _fit_heads
from ..improvement_moves import SeededSamplerMixin, select_index
from .partners import get_tour_neighbors, identify_delivery_nodes, resolve_partner_ids


class N2SDecoder(SeededSamplerMixin, ImprovementDecoder):
    """N2S removal + reinsertion decoder.

    Attributes:
        num_heads: Heads ``m``.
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
            num_heads: Heads (paper default 4; reduced to a divisor of ``embed_dim`` when needed).
            tanh_clipping: Clipping constant ``C``.
            seed: Seed of the sampling generator.
            kwargs: ``device`` of the generator; others ignored.
        """
        super().__init__(embed_dim=embed_dim)
        num_heads = _fit_heads(embed_dim, num_heads)
        self.num_heads = num_heads
        self.tanh_clipping = tanh_clipping
        self.seed = seed
        self.generator = torch.Generator(device=kwargs.get("device", "cpu")).manual_seed(seed)
        self.head_dim = embed_dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.W_h_local = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W_h_global = nn.Linear(embed_dim, embed_dim, bias=False)
        self.project_q_lambda = nn.Linear(embed_dim, embed_dim, bias=False)
        self.project_k_lambda = nn.Linear(embed_dim, embed_dim, bias=False)
        self.mlp_lambda = nn.Sequential(
            nn.Linear(2 * num_heads + 4, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 1)
        )
        self.project_qp = nn.Linear(embed_dim, embed_dim, bias=False)
        self.project_kp = nn.Linear(embed_dim, embed_dim, bias=False)
        self.project_qs = nn.Linear(embed_dim, embed_dim, bias=False)
        self.project_ks = nn.Linear(embed_dim, embed_dim, bias=False)
        self.mlp_mu = nn.Sequential(
            nn.Linear(4 * num_heads, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 1)
        )

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        """``[B, N, d] -> [B, N, m, dk]``.

        Args:
            x: Projected embeddings.

        Returns:
            Per-head view.
        """
        bs, n, _ = x.shape
        return x.view(bs, n, self.num_heads, self.head_dim)

    def forward(
        self,
        td: TensorDictBase,
        embeddings: torch.Tensor | tuple[torch.Tensor, ...],
        env: Any,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Choose (or score) a request move ``[i+, i-, j, k]``.

        Args:
            td: State with ``solution`` (and optionally a request map).
            embeddings: Node embeddings ``[B, N, d]``.
            env: Environment (unused).
            kwargs: ``strategy``, ``history`` ``[B, N, 4]``, ``move`` (given ``[B, 4]``), ``partner_ids``,
                ``validate_solution``.

        Returns:
            ``(log_p [B], move [B, 4])``.
        """
        h = embeddings[0] if isinstance(embeddings, (tuple, list)) else embeddings
        bs, n, d = h.shape
        m = self.num_heads
        device = h.device
        strategy = kwargs.get("strategy", "greedy")
        given = kwargs.get("move")

        h_hat = self.W_h_local(h) + self.W_h_global(h.max(dim=1, keepdim=True).values)
        pred_idx, succ_idx = get_tour_neighbors(td, bs, n, device)
        h_pred = h_hat.gather(1, pred_idx.unsqueeze(-1).expand(-1, -1, d))
        h_succ = h_hat.gather(1, succ_idx.unsqueeze(-1).expand(-1, -1, d))

        # Removal: tour-closeness scores (Eq. 12) and MLP_lambda (Eq. 13).
        q_pred = self._split(self.project_q_lambda(h_pred))
        k_curr = self._split(self.project_k_lambda(h_hat))
        q_curr = self._split(self.project_q_lambda(h_hat))
        k_succ = self._split(self.project_k_lambda(h_succ))
        lambda_scores = (
            (q_pred * k_curr).sum(-1) * self.scale
            + (q_curr * k_succ).sum(-1) * self.scale
            - (q_pred * k_succ).sum(-1) * self.scale
        )
        partner_ids = resolve_partner_ids(td, bs, n, device, kwargs)
        lambda_pair = lambda_scores.gather(1, partner_ids.unsqueeze(-1).expand(-1, -1, m))
        history = kwargs.get("history")
        if isinstance(history, torch.Tensor) and history.shape == (bs, n, 4):
            hist_feat = history.to(device)
        else:
            hist_feat = torch.zeros(bs, n, 4, device=device)
        lambda_tilde = self.mlp_lambda(torch.cat([lambda_scores, lambda_pair, hist_feat], dim=-1)).squeeze(-1)
        logits_remove = self.tanh_clipping * torch.tanh(lambda_tilde)

        sol_tensor = td.get("solution", None)
        is_delivery, _ = identify_delivery_nodes(
            sol_tensor, partner_ids, bs, n, device, td=td, validate_solution=kwargs.get("validate_solution", False)
        )
        nodes = torch.arange(n, device=device).unsqueeze(0).expand(bs, -1)
        is_depot = (partner_ids == nodes) | (nodes == 0)
        is_pickup = ~is_delivery & ~is_depot
        if n > 2:
            logits_remove = logits_remove.masked_fill(is_delivery | (nodes == 0), float("-inf"))
            all_masked = torch.isneginf(logits_remove).all(dim=-1)
            if bool(all_masked.any()):
                fallback = torch.zeros_like(logits_remove)
                fallback[:, 0] = float("-inf")
                logits_remove = torch.where(all_masked.unsqueeze(-1), fallback, logits_remove)

        x_rem, log_p_rem = select_index(
            logits_remove, strategy, self.generator, given[:, 0] if given is not None else None
        )
        x_pair = partner_ids.gather(1, x_rem.unsqueeze(-1)).squeeze(-1)
        rem_is_pickup = is_pickup.gather(1, x_rem.unsqueeze(-1)).squeeze(-1)
        i_plus = torch.where(rem_is_pickup, x_rem, x_pair)
        i_minus = torch.where(rem_is_pickup, x_pair, x_rem)

        # Reinsertion (Eq. 14-15) over anchors of the residual tour (the request removed).
        if sol_tensor is None or sol_tensor.size(1) != n:
            sol_tensor = torch.arange(n, device=device).unsqueeze(0).expand(bs, -1)
        succ_res = torch.zeros(bs, n, dtype=torch.long, device=device)
        pos_res = torch.zeros(bs, n, dtype=torch.long, device=device)
        sol_list = sol_tensor.tolist()
        i_plus_list, i_minus_list = i_plus.tolist(), i_minus.tolist()
        for b in range(bs):
            removed = {i_plus_list[b], i_minus_list[b]}
            res_b = [x for x in sol_list[b] if x not in removed]
            for p, node in enumerate(res_b):
                succ_res[b, node] = res_b[(p + 1) % len(res_b)]
                pos_res[b, node] = p

        def heads(x: torch.Tensor) -> torch.Tensor:
            return self._split(x).permute(0, 2, 1, 3)

        mu_p = torch.matmul(heads(self.project_qp(h_hat)), heads(self.project_kp(h_hat)).transpose(-2, -1)) * self.scale
        mu_s = torch.matmul(heads(self.project_qs(h_hat)), heads(self.project_ks(h_hat)).transpose(-2, -1)) * self.scale
        i_plus_exp = i_plus.view(bs, 1, 1, 1).expand(-1, m, 1, n)
        i_minus_exp = i_minus.view(bs, 1, 1, 1).expand(-1, m, 1, n)
        succ_gather = succ_res.unsqueeze(-1).expand(-1, -1, m)
        mu_p_plus = mu_p.gather(2, i_plus_exp).squeeze(2).permute(0, 2, 1).gather(1, succ_gather)
        mu_s_plus = mu_s.gather(2, i_plus_exp).squeeze(2).permute(0, 2, 1)
        mu_p_minus = mu_p.gather(2, i_minus_exp).squeeze(2).permute(0, 2, 1).gather(1, succ_gather)
        mu_s_minus = mu_s.gather(2, i_minus_exp).squeeze(2).permute(0, 2, 1)
        f_j = torch.cat([mu_p_plus, mu_s_plus], dim=-1)
        f_k = torch.cat([mu_p_minus, mu_s_minus], dim=-1)

        # MLP_mu over every (j, k) pair, with the first layer factored as upstream.
        first = self.mlp_mu[0]
        h1 = F.relu(
            F.linear(f_j, first.weight[:, : 2 * m]).unsqueeze(2)
            + F.linear(f_k, first.weight[:, 2 * m :]).unsqueeze(1)
            + first.bias
        )
        mu_tilde = self.mlp_mu[4](F.relu(self.mlp_mu[2](h1))).squeeze(-1)
        logits_reinsert = self.tanh_clipping * torch.tanh(mu_tilde)

        removed_mask = torch.zeros(bs, n, device=device, dtype=torch.bool)
        removed_mask.scatter_(1, x_rem.unsqueeze(-1), True)
        removed_mask.scatter_(1, x_pair.unsqueeze(-1), True)
        invalid = removed_mask.unsqueeze(2) | removed_mask.unsqueeze(1)
        invalid = invalid | (pos_res.unsqueeze(2) > pos_res.unsqueeze(1))
        logits_flat = logits_reinsert.masked_fill(invalid, float("-inf")).view(bs, n * n)
        all_reinsert_masked = torch.isneginf(logits_flat).all(dim=-1)
        if bool(all_reinsert_masked.any()):
            fallback = torch.full_like(logits_flat, float("-inf"))
            fallback[:, 0] = 0.0
            logits_flat = torch.where(all_reinsert_masked.unsqueeze(-1), fallback, logits_flat)

        given_pair = given[:, 2].long() * n + given[:, 3].long() if given is not None else None
        pair_idx, log_p_reinsert = select_index(logits_flat, strategy, self.generator, given_pair)
        actions = torch.stack([i_plus, i_minus, pair_idx // n, pair_idx % n], dim=-1)
        return log_p_rem + log_p_reinsert, actions


__all__ = ["N2SDecoder"]
