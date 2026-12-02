"""NeuOpt decoder: recurrent dual-stream (RDS) decoding of a k-opt move as a sequence of basis moves.

Adapted from WSmart-Route ``logic/src/models/core/neuopt/decoder.py``. Paper: "Learning to Search Feasible and
Infeasible Regions of Routing Problems with Flexible Neural k-Opt" (2023, arXiv:2310.18264), sections 4.1-4.2.

* Two GRU streams (move stream ``mu`` and edge stream ``lambda``) start from the mean node embedding.
* Step 1 (S-move) feeds learnable inputs ``o_hat`` / ``o_tilde`` and picks the anchor ``x_a`` (the edge
  ``x_a -> succ(x_a)`` is removed, leaving an open path with endpoints ``x_i = x_a``, ``x_j = succ(x_a)``).
* Steps ``2..K`` feed ``h[previous choice]`` (move stream) and ``h[x_i]`` (edge stream) and pick ``x_k`` among the
  nodes whose cyclic rank from ``x_a`` is at least that of ``x_j``. Choosing ``x_j`` (or having no choice) is the
  closing E-move; later steps are padded with ``x_a`` and log-probability 0.
* Scores (Eq. 3): ``tanh((q W_q + h W_k) + (q W'_q) * (h W'_k)) W_o`` per stream; logits are
  ``C * tanh(score_mu + score_lambda)``.

Changes from upstream: a given ``move`` ``[B, K]`` is scored instead of chosen (replay; the open-path state is
advanced with the given nodes); the shared :func:`~src.models.nco.improvement_moves.select_index` does the
selection; the legacy-checkpoint key check is not ported.

Attributes:
    NeuOptDecoder: RDS basis-move decoder.
"""

from __future__ import annotations

from typing import Any, cast

import torch
from tensordict import TensorDictBase
from torch import nn

from ..common.improvement import ImprovementDecoder
from ..improvement_moves import SeededSamplerMixin, select_index


class NeuOptDecoder(SeededSamplerMixin, ImprovementDecoder):
    """NeuOpt recurrent dual-stream decoder.

    Attributes:
        tanh_clipping: Clipping constant ``C``.
        seed: Seed of the sampling generator.
        k_basis: Default number of basis moves ``K`` per k-opt move.
        generator: Sampling generator.
    """

    def __init__(self, embed_dim: int = 128, tanh_clipping: float = 6.0, seed: int = 42, **kwargs: Any) -> None:
        """Build the decoder.

        Args:
            embed_dim: Embedding dimension.
            tanh_clipping: Clipping constant ``C``.
            seed: Seed of the sampling generator.
            kwargs: ``k_basis`` (default 2), ``device`` of the generator; others ignored.
        """
        super().__init__(embed_dim=embed_dim)
        self.tanh_clipping = tanh_clipping
        self.seed = kwargs.get("seed", seed)
        self.k_basis = int(kwargs.get("k_basis", 2))
        self.generator = torch.Generator(device=kwargs.get("device", "cpu")).manual_seed(self.seed)

        self.gru_mu = nn.GRUCell(embed_dim, embed_dim)
        self.gru_lambda = nn.GRUCell(embed_dim, embed_dim)
        self.init_o_mu = nn.Parameter(torch.empty(embed_dim))
        self.init_o_lambda = nn.Parameter(torch.empty(embed_dim))
        nn.init.uniform_(self.init_o_mu, -0.1, 0.1)
        nn.init.uniform_(self.init_o_lambda, -0.1, 0.1)

        self.W_mu_q = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W_mu_k = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W_mu_q_prime = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W_mu_k_prime = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W_mu_o = nn.Linear(embed_dim, 1, bias=False)
        self.W_lambda_q = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W_lambda_k = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W_lambda_q_prime = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W_lambda_k_prime = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W_lambda_o = nn.Linear(embed_dim, 1, bias=False)

    def stream_scores(
        self, q_mu: torch.Tensor, q_lambda: torch.Tensor, h: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Additive + Hadamard attention scores of both streams (Eq. 3).

        Args:
            q_mu: Move-stream state ``[B, d]``.
            q_lambda: Edge-stream state ``[B, d]``.
            h: Node embeddings ``[B, N, d]``.

        Returns:
            ``(score_mu [B, N], score_lambda [B, N])``.
        """
        mu = torch.tanh(
            (self.W_mu_q(q_mu).unsqueeze(1) + self.W_mu_k(h))
            + self.W_mu_q_prime(q_mu).unsqueeze(1) * self.W_mu_k_prime(h)
        )
        lam = torch.tanh(
            (self.W_lambda_q(q_lambda).unsqueeze(1) + self.W_lambda_k(h))
            + self.W_lambda_q_prime(q_lambda).unsqueeze(1) * self.W_lambda_k_prime(h)
        )
        return self.W_mu_o(mu).squeeze(-1), self.W_lambda_o(lam).squeeze(-1)

    @staticmethod
    def _positions(sol: torch.Tensor) -> torch.Tensor:
        """Position of every node in the tour.

        Args:
            sol: Tours ``[B, N]``.

        Returns:
            ``[B, N]`` indexed by node id.
        """
        bs, n = sol.shape
        pos = torch.zeros(bs, n, dtype=torch.long, device=sol.device)
        pos.scatter_(1, sol.long(), torch.arange(n, device=sol.device).unsqueeze(0).expand(bs, -1).clone())
        return pos

    def tour_successor(self, td: TensorDictBase, x1: torch.Tensor, bs: int, n: int) -> torch.Tensor:
        """Successor of ``x1`` in the current tour (``(x1 + 1) mod n`` without a tour).

        Args:
            td: State.
            x1: Nodes ``[B]``.
            bs: Batch size.
            n: Node count.

        Returns:
            Successors ``[B]``.
        """
        if "solution" in td:
            sol = cast(torch.Tensor, td["solution"]).long()
            if sol.size(1) == n:
                pos_x1 = self._positions(sol).gather(1, x1.unsqueeze(-1)).squeeze(-1)
                return sol.gather(1, ((pos_x1 + 1) % n).unsqueeze(-1)).squeeze(-1)
        return (x1 + 1) % n

    def cyclic_rank_mask(
        self, td: TensorDictBase, x1: torch.Tensor, bs: int, n: int, xj: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Infeasible choices: nodes whose cyclic rank from ``x1`` is below that of ``xj``.

        Args:
            td: State.
            x1: Anchors ``[B]``.
            bs: Batch size.
            n: Node count.
            xj: Upper path endpoint ``[B]`` (default ``succ(x1)``).

        Returns:
            Bool ``[B, N]``, True = infeasible.
        """
        if xj is None:
            xj = self.tour_successor(td, x1, bs, n)
        if "solution" in td:
            sol = cast(torch.Tensor, td["solution"]).long()
            if sol.size(1) == n:
                sol_pos = self._positions(sol)
                pos_a = sol_pos.gather(1, x1.unsqueeze(-1)).squeeze(-1)
                pos_j = sol_pos.gather(1, xj.unsqueeze(-1)).squeeze(-1)
                ranks = (sol_pos - pos_a.unsqueeze(-1)) % n
                return ranks < ((pos_j - pos_a) % n).unsqueeze(-1)
        mask = torch.zeros(bs, n, device=x1.device, dtype=torch.bool)
        mask.scatter_(1, x1.unsqueeze(-1), True)
        return mask

    def forward(
        self,
        td: TensorDictBase,
        embeddings: torch.Tensor | tuple[torch.Tensor, ...],
        env: Any,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Choose (or score) a k-opt move as ``K`` basis-move nodes.

        Args:
            td: State with ``solution``.
            embeddings: Node embeddings ``[B, N, d]``.
            env: Environment (unused).
            kwargs: ``strategy``, ``k_basis`` (default :attr:`k_basis`), ``move`` (given ``[B, K]``).

        Returns:
            ``(log_p [B], move [B, K])``.
        """
        h = embeddings[0] if isinstance(embeddings, (tuple, list)) else embeddings
        bs, n, d = h.shape
        strategy = kwargs.get("strategy", "greedy")
        given = kwargs.get("move")
        k_basis = int(given.size(1)) if given is not None else int(kwargs.get("k_basis", self.k_basis))

        q0 = h.mean(dim=1)
        q_mu = self.gru_mu(self.init_o_mu.unsqueeze(0).expand(bs, -1), q0)
        q_lambda = self.gru_lambda(self.init_o_lambda.unsqueeze(0).expand(bs, -1), q0)
        score_mu, score_lambda = self.stream_scores(q_mu, q_lambda, h)
        logits_1 = self.tanh_clipping * torch.tanh(score_mu + score_lambda)
        x1, log_p1 = select_index(logits_1, strategy, self.generator, given[:, 0] if given is not None else None)

        actions_list = [x1]
        log_p_list = [log_p1]
        xi = x1
        xj = self.tour_successor(td, x1, bs, n)
        prev_x = x1

        # The evolving open path of each instance, as the basis-sequence executor keeps it.
        open_paths: list[list[int]] = []
        node_ranks: list[dict[int, int]] = []
        solution = td.get("solution", None)
        if solution is not None and cast(torch.Tensor, solution).size(1) == n:
            x1_list = x1.tolist()
            for row_idx, row in enumerate(cast(torch.Tensor, solution).tolist()):
                anchor_pos = row.index(int(x1_list[row_idx]))
                ordered = row[anchor_pos:] + row[:anchor_pos]
                node_ranks.append({node: rank for rank, node in enumerate(ordered)})
                open_paths.append(ordered[1:] + ordered[:1])

        terminated = torch.zeros(bs, dtype=torch.bool, device=h.device)
        for kappa in range(2, k_basis + 1):
            h_prev = h.gather(1, prev_x.view(bs, 1, 1).expand(-1, 1, d)).squeeze(1)
            h_xi = h.gather(1, xi.view(bs, 1, 1).expand(-1, 1, d)).squeeze(1)
            q_mu = self.gru_mu(h_prev, q_mu)
            q_lambda = self.gru_lambda(h_xi, q_lambda)
            score_mu, score_lambda = self.stream_scores(q_mu, q_lambda, h)
            logits = self.tanh_clipping * torch.tanh(score_mu + score_lambda)
            logits = logits.masked_fill(self.cyclic_rank_mask(td, x1, bs, n, xj=xj), float("-inf"))
            all_masked = torch.isneginf(logits).all(dim=-1)
            if bool(all_masked.any()):
                close = torch.full_like(logits, float("-inf")).scatter(1, xj.unsqueeze(-1), 0.0)
                logits = torch.where(all_masked.unsqueeze(-1), close, logits)

            x_k, step_log_p = select_index(
                logits, strategy, self.generator, given[:, kappa - 1] if given is not None else None
            )
            x_k = torch.where(terminated, x1, x_k)
            step_log_p = torch.where(terminated, torch.zeros_like(step_log_p), step_log_p)
            terminated = terminated | (x_k == xj) | all_masked

            if open_paths:
                next_xi, next_xj = xi.clone(), xj.clone()
                x_k_list = x_k.tolist()
                for row_idx, path in enumerate(open_paths):
                    if bool(terminated[row_idx]):
                        continue
                    selected_pos = path.index(int(x_k_list[row_idx]))
                    updated = path[selected_pos + 1 :] + list(reversed(path[: selected_pos + 1]))
                    if node_ranks[row_idx][updated[0]] < node_ranks[row_idx][updated[-1]]:
                        updated.reverse()
                    open_paths[row_idx] = updated
                    next_xi[row_idx] = updated[-1]
                    next_xj[row_idx] = updated[0]
                xi, xj = next_xi, next_xj

            prev_x = x_k
            actions_list.append(x_k)
            log_p_list.append(step_log_p)

        return torch.stack(log_p_list, dim=-1).sum(dim=-1), torch.stack(actions_list, dim=-1)


__all__ = ["NeuOptDecoder"]
