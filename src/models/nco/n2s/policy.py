"""N2S policy: neural neighbourhood search with request removal and reinsertion moves.

Adapted from WSmart-Route ``logic/src/models/core/n2s/policy.py``. Paper: "Efficient Neural Neighborhood Search for
Pickup and Delivery Problems" (2022, arXiv:2204.11399).

As upstream, N2S runs on the ``tsp_kopt`` environment and treats the nodes as pickup/delivery requests: an explicit
request map in the state (``partner_ids``, ``partners``, ``delivery``, role masks) or the canonical pairing
``u <-> u + (n - 1) / 2`` (needs an even number of customers). The search starts from the caller's tour when the
instance carries a precedence-feasible ``solution``; otherwise (including an infeasible given tour, unless the
request map is explicit or ``reject_infeasible=True``) it starts from the canonical feasible tour
``[depot, pickups, deliveries]``, replacing the environment's random tour, as upstream. Each step chooses a move
``[i+, i-, j, k]``, executes it (:func:`~src.models.nco.n2s.partners.execute_n2s_request_move`) and updates the
removal history (Eq. 13: removal count over a sliding window of ``window_size`` moves and the last three removal
indicators). The reward is the negative tour length of the environment.

Changes from upstream:

* The loop is :class:`~src.models.nco.improvement_moves.MoveImprovementPolicy` (move replay, ``solution`` output);
  the new tour goes through :meth:`TSPkoptEnv.commit_solution`, so ``i`` / ``done`` follow the environment.
* The caller's TensorDict is not modified. Upstream copied the final (best-start) tour and request map back into
  it; the output carries them as ``solution`` and ``partner_ids`` instead.
* An environment is required (upstream built a default one by name).

Attributes:
    N2SPolicy: The policy (registered as ``"nco_n2s"``).
    update_n2s_history: Removal-history update of Eq. 13.
"""

from __future__ import annotations

from typing import Any, cast

import torch
from tensordict import TensorDict, TensorDictBase

from ....exceptions import EnvironmentError as RoutingEnvError
from ...registry import register_model
from ..improvement_moves import MoveImprovementPolicy
from .decoder import N2SDecoder
from .encoder import N2SEncoder
from .partners import (
    PDP_KEYS,
    create_feasible_pdp_solution,
    execute_n2s_request_move,
    identify_delivery_nodes,
    resolve_partner_ids,
    validate_pdp_solution,
)


def update_n2s_history(
    history: torch.Tensor,
    move: torch.Tensor,
    window_queue: list[tuple[torch.Tensor, torch.Tensor]],
    window_size: int,
) -> None:
    """Update the removal history ``[B, N, 4]`` in place (count in the window, last three removals).

    Args:
        history: History ``[B, N, 4]``: ``c(i)``, ``1_last1``, ``1_last2``, ``1_last3``.
        move: Applied move ``[B, 4]`` (the two removed nodes are columns 0 and 1).
        window_queue: Removed node pairs still inside the window (updated in place).
        window_size: Window length.
    """
    x_rem, x_pair = move[:, 0], move[:, 1]
    window_queue.append((x_rem, x_pair))
    if len(window_queue) > window_size:
        old_rem, old_pair = window_queue.pop(0)
        history[:, :, 0].scatter_add_(
            1, old_rem.unsqueeze(-1), -torch.ones_like(old_rem.unsqueeze(-1), dtype=torch.float32)
        )
        history[:, :, 0].scatter_add_(
            1, old_pair.unsqueeze(-1), -torch.ones_like(old_pair.unsqueeze(-1), dtype=torch.float32)
        )
        history[:, :, 0].clamp_(min=0.0)
    history[:, :, 0].scatter_add_(1, x_rem.unsqueeze(-1), torch.ones_like(x_rem.unsqueeze(-1), dtype=torch.float32))
    history[:, :, 0].scatter_add_(1, x_pair.unsqueeze(-1), torch.ones_like(x_pair.unsqueeze(-1), dtype=torch.float32))
    history[:, :, 3] = history[:, :, 2]
    history[:, :, 2] = history[:, :, 1]
    history[:, :, 1] = 0.0
    history[:, :, 1].scatter_(1, x_rem.unsqueeze(-1), 1.0)
    history[:, :, 1].scatter_(1, x_pair.unsqueeze(-1), 1.0)


@register_model("nco_n2s")
class N2SPolicy(MoveImprovementPolicy):
    """N2S improvement policy."""

    def __init__(self, embed_dim: int = 128, num_heads: int = 8, k_neighbors: int = 20, **kwargs: Any) -> None:
        """Build the policy.

        Args:
            embed_dim: Embedding dimension.
            num_heads: Encoder attention heads (the decoder keeps its own default of 4 unless ``kwargs`` sets
                ``num_heads`` for it, as upstream).
            k_neighbors: Neighbours attended to by the encoder.
            kwargs: Passed to the encoder and the decoder (``tanh_clipping``, ``seed``, ...).
        """
        super().__init__(env_name="tsp_kopt", embed_dim=embed_dim)
        self.encoder = N2SEncoder(embed_dim, num_heads, k_neighbors, **kwargs)
        self.decoder = N2SDecoder(embed_dim, **kwargs)

    def prepare_state(self, td: TensorDictBase, env: Any, **kwargs: Any) -> TensorDict:
        """Reset, resolve the request map and set the initial feasible tour.

        Args:
            td: Instance or reset state.
            env: Improvement environment.
            kwargs: ``partner_ids``, ``reject_infeasible``.

        Returns:
            The initial state with ``partner_ids`` and ``solution``.

        Raises:
            RoutingEnvError: When the caller's tour is infeasible and the request map is explicit (or
                ``reject_infeasible``).
        """
        caller_solution = cast(torch.Tensor, td["solution"]).clone() if "solution" in td else None
        explicit = any(key in td for key in PDP_KEYS) or kwargs.get("partner_ids") is not None
        state = cast(TensorDict, env.reset(td))
        bs = state.batch_size[0]
        device = state.device if state.device is not None else torch.device("cpu")
        n = int(cast(torch.Tensor, state["solution"]).size(-1))
        partner_ids = resolve_partner_ids(state, bs, n, device, kwargs)
        is_delivery, _ = identify_delivery_nodes(None, partner_ids, bs, n, device, td=state)
        nodes = torch.arange(n, device=device).unsqueeze(0).expand(bs, -1)
        is_depot = (partner_ids == nodes) | (nodes == 0)
        is_pickup = ~is_delivery & ~is_depot
        state["partner_ids"] = partner_ids
        solution = None
        if caller_solution is not None:
            try:
                validate_pdp_solution(caller_solution.to(device), partner_ids, is_pickup, is_delivery)
            except RoutingEnvError:
                if explicit or kwargs.get("reject_infeasible", False):
                    raise
            else:
                solution = caller_solution.to(device)
        if solution is None:
            solution = create_feasible_pdp_solution(bs, n, partner_ids, is_pickup, device)
        state["solution"] = solution
        return state

    def init_search(self, state: TensorDict, **kwargs: Any) -> dict[str, Any]:
        """Empty removal history ``[B', N, 4]`` and window.

        Args:
            state: Initial state.
            kwargs: ``window_size`` (default 10).

        Returns:
            Memory.
        """
        n = int(cast(torch.Tensor, state["solution"]).size(-1))
        return {
            "history": torch.zeros(state.batch_size[0], n, 4, device=state.device),
            "window_queue": [],
            "window_size": int(kwargs.get("window_size", 10)),
        }

    def decoder_kwargs(self, memory: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        """Pass a snapshot of the history to the decoder.

        Args:
            memory: Search memory.
            kwargs: Forward options.

        Returns:
            Decoder options.
        """
        options = {k: v for k, v in kwargs.items() if k not in ("window_size", "reject_infeasible")}
        options["history"] = memory["history"].clone()
        return options

    def apply_move(self, state: TensorDict, move: torch.Tensor, env: Any, memory: dict[str, Any]) -> TensorDict:
        """Execute the request move and commit the tour to the environment.

        Args:
            state: Current state.
            move: ``[B', 4]``.
            env: Improvement environment.
            memory: Search memory.

        Returns:
            The next state.
        """
        solution = execute_n2s_request_move(cast(torch.Tensor, state["solution"]), move)
        return cast(TensorDict, env.commit_solution(state, solution, move))

    def update_search(self, memory: dict[str, Any], move: torch.Tensor) -> None:
        """Update the removal history.

        Args:
            memory: Search memory.
            move: Applied move.
        """
        update_n2s_history(memory["history"], move, memory["window_queue"], memory["window_size"])

    def extra_outputs(self, state: TensorDict) -> dict[str, Any]:
        """The request map.

        Args:
            state: Final state.

        Returns:
            ``{"partner_ids": [B', N]}``.
        """
        return {"partner_ids": state["partner_ids"]}


__all__ = ["N2SPolicy", "update_n2s_history"]
