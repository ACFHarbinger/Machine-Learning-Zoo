"""NeuOpt policy: flexible neural k-opt improvement of TSP tours via basis-move sequences.

Adapted from WSmart-Route ``logic/src/models/core/neuopt/policy.py``. Paper: "Learning to Search Feasible and
Infeasible Regions of Routing Problems with Flexible Neural k-Opt" (2023, arXiv:2310.18264), section 4.1 and
appendix A.

Each step decodes ``K = k_basis`` basis-move nodes (:class:`NeuOptDecoder`) and executes them with
:func:`execute_neuopt_basis_sequence` on the ``tsp_kopt`` state; the reward is the negative tour length.

Changes from upstream: the loop is :class:`~src.models.nco.improvement_moves.MoveImprovementPolicy` (move replay,
``solution`` output); the new tour goes through :meth:`TSPkoptEnv.commit_solution`; an environment is required.

Attributes:
    NeuOptPolicy: The policy (registered as ``"nco_neuopt"``).
    execute_neuopt_basis_sequence: Basis-move sequence executor.
"""

from __future__ import annotations

from typing import Any, cast

import torch
from tensordict import TensorDict

from ...registry import register_model
from ..improvement_moves import MoveImprovementPolicy
from .decoder import NeuOptDecoder
from .encoder import NeuOptEncoder


def execute_neuopt_basis_sequence(solution: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    """Execute basis-move sequences ``[x_a, x_2, ..., x_K]`` on tours.

    The S-move ``S(x_a)`` removes the edge ``x_a -> succ(x_a)``, leaving an open Hamiltonian path from
    ``x_j = succ(x_a)`` to ``x_a``. Each I-move ``I(x_v)`` (``x_v`` inside the path) adds the edge ``x_i -> x_v``,
    removes ``x_v -> succ(x_v)`` and reverses the segment between ``x_j`` and ``x_v``. Choosing ``x_j`` (the E-move)
    closes the cycle; padding entries equal to ``x_a`` are skipped. The path is closed automatically at the end and
    re-aligned so the tour starts at the same node as before.

    Args:
        solution: Tours ``[B, N]``.
        actions: Basis-move nodes ``[B, K]``.

    Returns:
        New tours ``[B, N]``.
    """
    bs, n = solution.shape
    if n <= 2:
        return solution.clone()
    new_solution = solution.clone()
    sol_rows = solution.tolist()
    act_rows = actions.tolist()
    for b in range(bs):
        sol_b, act_b = sol_rows[b], act_rows[b]
        xa = act_b[0]
        if xa not in sol_b:
            continue
        idx_a = sol_b.index(xa)
        ranks = {sol_b[(idx_a + r) % n]: r for r in range(n)}
        path = [sol_b[(idx_a + 1 + r) % n] for r in range(n)]
        xj = sol_b[(idx_a + 1) % n]
        for xv in act_b[1:]:
            if xv == xa:
                continue
            if xv == xj or xv not in path:
                break
            idx_v = path.index(xv)
            if idx_v == len(path) - 1:
                continue
            if idx_v == 0:
                break
            new_path = path[idx_v + 1 :] + list(reversed(path[: idx_v + 1]))
            xw = new_path[0]
            if ranks[xw] < ranks[xj]:
                path = list(reversed(new_path))
            else:
                path = new_path
                xj = xw
        if sol_b[0] in path:
            idx_0 = path.index(sol_b[0])
            path = path[idx_0:] + path[:idx_0]
        new_solution[b] = torch.tensor(path, dtype=solution.dtype, device=solution.device)
    return new_solution


@register_model("nco_neuopt")
class NeuOptPolicy(MoveImprovementPolicy):
    """NeuOpt improvement policy."""

    def __init__(self, embed_dim: int = 128, num_heads: int = 8, num_layers: int = 3, **kwargs: Any) -> None:
        """Build the policy.

        Args:
            embed_dim: Embedding dimension.
            num_heads: Encoder attention heads.
            num_layers: Encoder layers.
            kwargs: Passed to the encoder and the decoder (``k_basis``, ``tanh_clipping``, ``seed``).
        """
        super().__init__(env_name="tsp_kopt", embed_dim=embed_dim)
        self.encoder = NeuOptEncoder(embed_dim, num_heads, num_layers, **kwargs)
        self.decoder = NeuOptDecoder(embed_dim, **kwargs)

    def forward(
        self, td: Any, env: Any = None, strategy: str = "greedy", k_basis: int | None = None, **kwargs: Any
    ) -> dict[str, Any]:
        """Run the refinement loop with ``k_basis`` basis moves per step.

        Args:
            td: Instance or reset state.
            env: Improvement environment.
            strategy: ``"greedy"`` or ``"sampling"``.
            k_basis: Basis moves per step (default: the decoder's ``k_basis``).
            kwargs: :meth:`MoveImprovementPolicy.forward` options.

        Returns:
            See :meth:`MoveImprovementPolicy.forward`.
        """
        effective_k = k_basis if k_basis is not None else getattr(self.decoder, "k_basis", 2)
        return super().forward(td, env, strategy=strategy, k_basis=effective_k, **kwargs)

    def apply_move(self, state: TensorDict, move: torch.Tensor, env: Any, memory: dict[str, Any]) -> TensorDict:
        """Execute the basis-move sequence and commit the tour to the environment.

        Args:
            state: Current state.
            move: ``[B', K]``.
            env: Improvement environment.
            memory: Search memory.

        Returns:
            The next state.
        """
        solution = execute_neuopt_basis_sequence(cast(torch.Tensor, state["solution"]), move)
        return cast(TensorDict, env.commit_solution(state, solution, move))


__all__ = ["NeuOptPolicy", "execute_neuopt_basis_sequence"]
