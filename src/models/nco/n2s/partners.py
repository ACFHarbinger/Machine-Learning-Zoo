"""Request (pickup/delivery pair) helpers of N2S: partner map, roles, tour neighbours, move executor.

Adapted from WSmart-Route ``logic/src/models/core/n2s/decoder_partners.py`` and the module-level functions of
``logic/src/models/core/n2s/policy.py``. Paper: "Efficient Neural Neighborhood Search for Pickup and Delivery
Problems" (2022, arXiv:2204.11399).

A request is a node pair ``(i+, i-)``: the pickup must precede the delivery in the tour. Without an explicit
request map in the state, the canonical one pairs node ``u`` with ``u + m`` (``m = (n - 1) / 2``); node 0 (the
depot) is paired with itself. The canonical map requires an odd node count (an even number of customers); upstream
fails validation otherwise, and so does this port (with :class:`~src.exceptions.ConfigurationError`).

Changes from upstream: malformed maps, roles or moves raise :class:`~src.exceptions.ConfigurationError` /
:class:`~src.exceptions.EnvironmentError` instead of ``ValueError``.

Attributes:
    PDP_KEYS: State keys that make a request map explicit.
    get_tour_neighbors: Predecessor / successor of every node in the tour.
    validate_partner_ids: Check a symmetric request map.
    resolve_partner_ids: Request map from the state, the options or the canonical pairing.
    identify_delivery_nodes: Delivery role of every node, plus node positions in the tour.
    validate_pdp_solution: Check that a tour is a permutation with every pickup before its delivery.
    create_feasible_pdp_solution: Canonical feasible tour ``[depot, pickups, deliveries]``.
    execute_n2s_request_move: Remove a request and reinsert its two nodes after the given anchors.
"""

from __future__ import annotations

from typing import Any, cast

import torch
from tensordict import TensorDictBase

from ....exceptions import ConfigurationError
from ....exceptions import EnvironmentError as RoutingEnvError

PDP_KEYS = ("partner_ids", "partners", "delivery", "is_delivery", "is_pickup", "pickup_mask", "delivery_mask")


def get_tour_neighbors(td: TensorDictBase, bs: int, n: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Predecessor and successor of every node in ``td["solution"]`` (identity order without a tour).

    Args:
        td: State.
        bs: Batch size.
        n: Node count.
        device: Device.

    Returns:
        ``(pred [B, N], succ [B, N])`` indexed by node id.
    """
    if "solution" in td:
        sol = cast(torch.Tensor, td["solution"]).long()
        if sol.size(1) == n:
            pred_idx = torch.empty(bs, n, dtype=torch.long, device=device)
            succ_idx = torch.empty(bs, n, dtype=torch.long, device=device)
            pred_idx.scatter_(1, sol, sol.roll(shifts=1, dims=1))
            succ_idx.scatter_(1, sol, sol.roll(shifts=-1, dims=1))
            return pred_idx, succ_idx
    base = torch.arange(n, device=device).unsqueeze(0).expand(bs, -1)
    return (base - 1) % n, (base + 1) % n


def validate_partner_ids(p: torch.Tensor, bs: int, n: int, device: torch.device) -> torch.Tensor:
    """Check a symmetric request map with the depot self-paired.

    Args:
        p: Map ``[N]`` or ``[B, N]``.
        bs: Batch size.
        n: Node count.
        device: Device.

    Returns:
        The map ``[B, N]`` (long).

    Raises:
        ConfigurationError: For a malformed map.
    """
    if p.is_floating_point() or p.is_complex() or p.dtype == torch.bool:
        raise ConfigurationError("PDP partner IDs must be integers")
    if p.dim() == 1:
        p = p.unsqueeze(0).expand(bs, -1)
    if p.shape != (bs, n) or n < 3:
        raise ConfigurationError("PDP partner map must have shape [batch, nodes] with at least one request")
    p = p.to(device=device, dtype=torch.long)
    if bool(((p < 0) | (p >= n)).any()):
        raise ConfigurationError("PDP partner IDs must be in node range")
    nodes = torch.arange(n, device=device).unsqueeze(0).expand(bs, -1)
    if bool((p[:, 0] != 0).any()) or bool((p[:, 1:] == nodes[:, 1:]).any()):
        raise ConfigurationError(
            "Only depot 0 may be self-paired, and it must be self-paired (the canonical request map needs an even "
            "number of customers)"
        )
    if not torch.equal(p.gather(1, p), nodes):
        raise ConfigurationError("PDP partner map must contain symmetric disjoint pairs")
    return p


def resolve_partner_ids(
    td: TensorDictBase, bs: int, n: int, device: torch.device, options: dict[str, Any]
) -> torch.Tensor:
    """Request map: ``partner_ids`` / ``partners`` / ``delivery`` in the state, ``partner_ids`` in the options,
    else the canonical pairing ``u <-> u + (n - 1) / 2``.

    Args:
        td: State.
        bs: Batch size.
        n: Node count.
        device: Device.
        options: Forward options.

    Returns:
        The validated map ``[B, N]``.
    """
    for key in ("partner_ids", "partners", "delivery"):
        if key in td:
            return validate_partner_ids(cast(torch.Tensor, td[key]), bs, n, device)
    given = options.get("partner_ids")
    if isinstance(given, torch.Tensor):
        return validate_partner_ids(given, bs, n, device)
    p = torch.arange(n, device=device)
    if n > 1 and n % 2 == 1:
        half = (n - 1) // 2
        p[0] = 0
        p[1 : half + 1] = p[1 : half + 1] + half
        p[half + 1 :] = p[half + 1 :] - half
    else:
        half = max(1, n // 2)
        p[:half] = (p[:half] + half) % n
        p[half:] = (p[half:] - half) % n
    return validate_partner_ids(p.unsqueeze(0).expand(bs, -1).clone(), bs, n, device)


def identify_delivery_nodes(
    sol_tensor: torch.Tensor | None,
    partner_ids: torch.Tensor,
    bs: int,
    n: int,
    device: torch.device,
    td: TensorDictBase | None = None,
    validate_solution: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Delivery role of every node (from the state, else the lower id of a pair is the pickup).

    Args:
        sol_tensor: Tours ``[B, N]`` or None.
        partner_ids: Request map ``[B, N]``.
        bs: Batch size.
        n: Node count.
        device: Device.
        td: State (``is_delivery`` / ``delivery_mask`` / ``is_pickup`` / ``pickup_mask``).
        validate_solution: Also check the pickup-before-delivery precedence of ``sol_tensor``.

    Returns:
        ``(is_delivery [B, N], position of each node in the tour [B, N] or None)``.

    Raises:
        ConfigurationError: For inconsistent roles.
        RoutingEnvError: When ``validate_solution`` finds a precedence violation.
    """
    nodes = torch.arange(n, device=device).unsqueeze(0).expand(bs, -1)
    is_depot = (partner_ids == nodes) | (nodes == 0)
    keys = td.keys() if td is not None else []
    if td is not None and ("is_delivery" in keys or "delivery_mask" in keys):
        key = "is_delivery" if "is_delivery" in keys else "delivery_mask"
        is_delivery = cast(torch.Tensor, td[key]).to(dtype=torch.bool, device=device)
        if is_delivery.dim() == 1:
            is_delivery = is_delivery.unsqueeze(0).expand(bs, -1)
    elif td is not None and ("is_pickup" in keys or "pickup_mask" in keys):
        key = "is_pickup" if "is_pickup" in keys else "pickup_mask"
        is_pickup = cast(torch.Tensor, td[key]).to(dtype=torch.bool, device=device)
        if is_pickup.dim() == 1:
            is_pickup = is_pickup.unsqueeze(0).expand(bs, -1)
        is_delivery = ~is_pickup & ~is_depot
    else:
        is_delivery = (partner_ids < nodes) & ~is_depot
    if is_delivery.shape != (bs, n) or bool(is_delivery[:, 0].any()):
        raise ConfigurationError("PDP delivery roles must have shape [batch, nodes] and exclude depot")
    if bool((is_delivery[:, 1:] == is_delivery.gather(1, partner_ids)[:, 1:]).any()):
        raise ConfigurationError("Each PDP request must have exactly one pickup and one delivery")

    sol_pos = None
    if sol_tensor is not None and sol_tensor.size(1) == n:
        sol_pos = torch.zeros(bs, n, dtype=torch.long, device=device)
        sol_pos.scatter_(1, sol_tensor.long(), nodes.clone())
        if validate_solution:
            is_pickup = ~is_delivery & ~is_depot
            violating = is_pickup & (sol_pos >= sol_pos.gather(1, partner_ids))
            if bool(violating.any()):
                raise RoutingEnvError("PDP solution violates the pickup-before-delivery precedence")
    return is_delivery, sol_pos


def validate_pdp_solution(
    solution: torch.Tensor, partner_ids: torch.Tensor, is_pickup: torch.Tensor, is_delivery: torch.Tensor
) -> None:
    """Check that tours are permutations with every pickup before its delivery.

    Args:
        solution: Tours ``[B, N]``.
        partner_ids: Request map ``[B, N]``.
        is_pickup: Pickup roles ``[B, N]``.
        is_delivery: Delivery roles ``[B, N]`` (unused, kept for the upstream signature).

    Raises:
        RoutingEnvError: If a tour is not a permutation or violates precedence.
    """
    bs, n = solution.shape
    if solution.is_floating_point() or solution.is_complex() or solution.dtype == torch.bool:
        raise RoutingEnvError("PDP solution must be an integer permutation")
    expected = torch.arange(n, device=solution.device).unsqueeze(0).expand(bs, -1)
    if not torch.equal(solution.sort(dim=1).values, expected):
        raise RoutingEnvError("PDP solution must be a permutation of all node IDs")
    sol_pos = torch.zeros(bs, n, dtype=torch.long, device=solution.device)
    sol_pos.scatter_(1, solution.long(), expected.clone())
    if bool((is_pickup & (sol_pos >= sol_pos.gather(1, partner_ids))).any()):
        raise RoutingEnvError("PDP solution violates the pickup-before-delivery precedence")


def pdp_precedence_ok(solution: torch.Tensor, partner_ids: torch.Tensor, is_pickup: torch.Tensor) -> torch.Tensor:
    """Per-row precedence check (every pickup before its delivery).

    Args:
        solution: Tours ``[B, N]``.
        partner_ids: Request map ``[B, N]``.
        is_pickup: Pickup roles ``[B, N]``.

    Returns:
        Bool ``[B]``.
    """
    bs, n = solution.shape
    nodes = torch.arange(n, device=solution.device).unsqueeze(0).expand(bs, -1).clone()
    sol_pos = torch.zeros(bs, n, dtype=torch.long, device=solution.device)
    sol_pos.scatter_(1, solution.long(), nodes)
    return ~(is_pickup & (sol_pos >= sol_pos.gather(1, partner_ids))).any(dim=1)


def create_feasible_pdp_solution(
    bs: int, n: int, partner_ids: torch.Tensor, is_pickup: torch.Tensor, device: torch.device
) -> torch.Tensor:
    """Canonical feasible tour of each instance: ``[depot(s), pickups, deliveries]``.

    Args:
        bs: Batch size.
        n: Node count.
        partner_ids: Request map ``[B, N]``.
        is_pickup: Pickup roles ``[B, N]``.
        device: Device.

    Returns:
        Tours ``[B, N]``.
    """
    solution = torch.zeros(bs, n, dtype=torch.long, device=device)
    nodes = torch.arange(n, device=device).unsqueeze(0).expand(bs, -1)
    is_depot = (partner_ids == nodes) | (nodes == 0)
    for b in range(bs):
        depots = [i for i in range(n) if bool(is_depot[b, i])]
        pickups = [i for i in range(n) if bool(is_pickup[b, i])]
        deliveries = [int(partner_ids[b, p]) for p in pickups]
        solution[b] = torch.tensor(depots + pickups + deliveries, dtype=torch.long, device=device)
    return solution


def execute_n2s_request_move(solution: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    """Remove request ``(i+, i-)`` and reinsert ``i+`` after anchor ``j`` and ``i-`` after anchor ``k``.

    The anchors are nodes of the residual tour (``j`` not after ``k``); with ``j == k`` the pickup is inserted
    right before the delivery.

    Args:
        solution: Tours ``[B, N]``.
        actions: Moves ``[B, 4]`` = ``[i+, i-, j, k]`` (node ids).

    Returns:
        New tours ``[B, N]``.

    Raises:
        RoutingEnvError: For a malformed move.
    """
    bs, _ = solution.shape
    if actions.ndim != 2 or actions.shape != (bs, 4):
        raise RoutingEnvError("N2S request actions must have shape [batch, 4]")
    if actions.is_floating_point() or actions.is_complex() or actions.dtype == torch.bool:
        raise RoutingEnvError("N2S request actions must contain integer node IDs")
    new_solution = solution.clone()
    for b in range(bs):
        sol_b = solution[b].tolist()
        i_plus, i_minus, j_node, k_node = (int(v) for v in actions[b].tolist())
        residual = [x for x in sol_b if x != i_plus and x != i_minus]
        if i_plus == i_minus or sol_b.count(i_plus) != 1 or sol_b.count(i_minus) != 1:
            raise RoutingEnvError("Request nodes must be distinct and each occur once in the tour")
        if j_node not in residual or k_node not in residual:
            raise RoutingEnvError("Insertion anchors must belong to the residual tour")
        pos_j, pos_k = residual.index(j_node), residual.index(k_node)
        if pos_j > pos_k:
            raise RoutingEnvError("Pickup insertion must not follow delivery insertion")
        if pos_j == pos_k:
            updated = residual[: pos_j + 1] + [i_plus, i_minus] + residual[pos_j + 1 :]
        else:
            updated = (
                residual[: pos_j + 1] + [i_plus] + residual[pos_j + 1 : pos_k + 1] + [i_minus] + residual[pos_k + 1 :]
            )
        new_solution[b] = torch.tensor(updated, dtype=solution.dtype, device=solution.device)
    return new_solution


__all__ = [
    "PDP_KEYS",
    "create_feasible_pdp_solution",
    "execute_n2s_request_move",
    "get_tour_neighbors",
    "identify_delivery_nodes",
    "pdp_precedence_ok",
    "resolve_partner_ids",
    "validate_partner_ids",
    "validate_pdp_solution",
]
