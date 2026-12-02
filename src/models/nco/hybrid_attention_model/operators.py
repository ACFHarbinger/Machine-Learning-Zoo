"""Vectorised single-tour local-search operators used by the hybrid two-stage policy.

Adapted from WSmart-Route ``logic/src/policies/vectorized/routing/operators/route/two_opt.py``,
``operators/move/relocate.py`` and ``operators/move/swap.py``. A tour is a closed node sequence ``[B, L]`` that starts
and ends at the depot (``[0, c_1, ..., c_n, 0]``); positions 0 and ``L - 1`` never move. A move is applied only when
its gain exceeds :data:`IMPROVEMENT_EPSILON`.

Fixes against upstream (each covered by a regression test):

* ``vectorized_relocate``: moving a node to an earlier position (``j < i``) shifted the segment one position short,
  so the moved node was duplicated and its right neighbour lost.
* ``vectorized_swap``: the gain of swapping two adjacent nodes counted the edge between them twice, so worsening
  swaps could be accepted; the input tours were also modified in place.

The other upstream operators of the hybrid policy (removal/insertion, exchange, unstringing, LKH, SWAP*, 3-opt,
2-opt*) and its initial solvers (HGS, ALNS, ACO) are not ported; any callable with the same signature can be passed
to :class:`~src.models.nco.hybrid_attention_model.HybridTwoStagePolicy`.

Attributes:
    IMPROVEMENT_EPSILON: Minimum gain of an accepted move (upstream value).
    vectorized_two_opt: Best-improvement 2-opt.
    vectorized_relocate: Random relocate moves.
    vectorized_swap: Random swap moves.
    tour_length: Closed tour length from a distance matrix.

Example:
    >>> tours = vectorized_two_opt(tours, torch.cdist(locs, locs))
"""

from __future__ import annotations

import torch

IMPROVEMENT_EPSILON = 1e-3


def _batched_matrix(dist: torch.Tensor, batch: int) -> torch.Tensor:
    """Distance matrix as ``[B, N, N]``.

    Args:
        dist: ``[N, N]``, ``[1, N, N]`` or ``[B, N, N]``.
        batch: ``B``.

    Returns:
        ``[B, N, N]``.
    """
    if dist.dim() == 2:
        dist = dist.unsqueeze(0)
    if dist.size(0) == 1 and batch > 1:
        dist = dist.expand(batch, -1, -1)
    return dist


def tour_length(tours: torch.Tensor, dist: torch.Tensor) -> torch.Tensor:
    """Length of the node sequence ``tours`` (consecutive edges only; a closed tour lists the depot twice).

    Args:
        tours: ``[B, L]``.
        dist: ``[B, N, N]`` or ``[N, N]``.

    Returns:
        ``[B]``.
    """
    dist = _batched_matrix(dist, tours.size(0))
    rows = torch.arange(tours.size(0), device=tours.device).unsqueeze(1)
    return dist[rows, tours[:, :-1], tours[:, 1:]].sum(dim=-1)


def vectorized_two_opt(
    tours: torch.Tensor,
    distance_matrix: torch.Tensor,
    max_iterations: int = 200,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Best-improvement 2-opt: each iteration reverses the segment with the largest gain in every tour.

    Args:
        tours: ``[B, L]`` (or ``[L]``).
        distance_matrix: ``[B, N, N]`` or ``[N, N]``.
        max_iterations: Maximum improvement iterations.
        generator: Unused (the operator is deterministic).

    Returns:
        The improved tours (same shape).
    """
    is_batch = tours.dim() == 2
    if not is_batch:
        tours = tours.unsqueeze(0)
    batch, length = tours.shape
    if length < 4:
        return tours if is_batch else tours.squeeze(0)
    device = tours.device
    dist = _batched_matrix(distance_matrix, batch)
    rows = torch.arange(batch, device=device).view(batch, 1)
    indices = torch.arange(length, device=device)
    i_grid, j_grid = torch.meshgrid(indices[1:-2], indices[2:-1], indexing="ij")
    pair_mask = j_grid > i_grid
    i_vals, j_vals = i_grid[pair_mask], j_grid[pair_mask]
    num_pairs = i_vals.size(0)
    b_exp = rows.expand(batch, num_pairs)
    for _ in range(max_iterations):
        prev_i, curr_i = tours[:, i_vals - 1], tours[:, i_vals]
        curr_j, next_j = tours[:, j_vals], tours[:, j_vals + 1]
        d_curr = dist[b_exp, prev_i, curr_i] + dist[b_exp, curr_j, next_j]
        d_next = dist[b_exp, prev_i, curr_j] + dist[b_exp, curr_i, next_j]
        best_gain, best_idx = torch.max(d_curr - d_next, dim=1)
        improved = best_gain > IMPROVEMENT_EPSILON
        if not bool(improved.any()):
            break
        target_i = i_vals[best_idx].view(batch, 1)
        target_j = j_vals[best_idx].view(batch, 1)
        k = indices.view(1, length).expand(batch, length)
        idx_map = k.clone()
        reversal = (k >= target_i) & (k <= target_j) & improved.view(batch, 1)
        idx_map[reversal] = (target_i + target_j - k)[reversal]
        tours = torch.gather(tours, 1, idx_map)
    return tours if is_batch else tours.squeeze(0)


def vectorized_relocate(
    tours: torch.Tensor,
    dist_matrix: torch.Tensor,
    max_iterations: int = 200,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Random relocate: each iteration samples a node position ``i`` and a position ``j`` per tour and moves the node
    to just after position ``j`` when that shortens the tour.

    Args:
        tours: ``[B, L]``.
        dist_matrix: ``[B, N, N]`` or ``[N, N]``.
        max_iterations: Number of sampled moves.
        generator: Torch generator of the sampling.

    Returns:
        The improved tours ``[B, L]``.
    """
    device = tours.device
    batch, length = tours.shape
    if length < 4:
        return tours
    dist = _batched_matrix(dist_matrix, batch)
    rows = torch.arange(batch, device=device).view(batch, 1)
    seq = torch.arange(length, device=device).view(1, length).expand(batch, length)
    for _ in range(max_iterations):
        idx = torch.randint(1, length - 1, (batch, 2), device=device, generator=generator)
        i, j = idx[:, 0:1], idx[:, 1:2]
        node_i = torch.gather(tours, 1, i)
        valid = (node_i != 0) & (i != j) & (i != j + 1)
        if not bool(valid.any()):
            continue
        prev_i, next_i = torch.gather(tours, 1, i - 1), torch.gather(tours, 1, i + 1)
        node_j, next_j = torch.gather(tours, 1, j), torch.gather(tours, 1, j + 1)
        d_remove = -dist[rows, prev_i, node_i] - dist[rows, node_i, next_i] + dist[rows, prev_i, next_i]
        d_insert = -dist[rows, node_j, next_j] + dist[rows, node_j, node_i] + dist[rows, node_i, next_j]
        improved = (-(d_remove + d_insert) > IMPROVEMENT_EPSILON) & valid
        if not bool(improved.any()):
            continue
        idx_map = seq.clone()
        right = (i < j) & improved  # node moves right: positions [i, j) take their right neighbour
        shift_left = right & (seq >= i) & (seq < j)
        idx_map[shift_left] = seq[shift_left] + 1
        at_j = right & (seq == j)
        idx_map[at_j] = i.expand(-1, length)[at_j]
        left = (j < i) & improved  # node moves left: positions (j + 1, i] take their left neighbour
        shift_right = left & (seq > j + 1) & (seq <= i)
        idx_map[shift_right] = seq[shift_right] - 1
        at_j1 = left & (seq == j + 1)
        idx_map[at_j1] = i.expand(-1, length)[at_j1]
        tours = torch.gather(tours, 1, idx_map)
    return tours


def vectorized_swap(
    tours: torch.Tensor,
    dist_matrix: torch.Tensor,
    max_iterations: int = 200,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Random swap: each iteration samples two positions per tour and exchanges their nodes when that shortens the
    tour.

    Args:
        tours: ``[B, L]`` (or ``[L]``).
        dist_matrix: ``[B, N, N]`` or ``[N, N]``.
        max_iterations: Number of sampled moves.
        generator: Torch generator of the sampling.

    Returns:
        The improved tours (a new tensor, same shape).
    """
    is_batch = tours.dim() == 2
    if not is_batch:
        tours = tours.unsqueeze(0)
    tours = tours.clone()
    device = tours.device
    batch, length = tours.shape
    if length < 4:
        return tours if is_batch else tours.squeeze(0)
    dist = _batched_matrix(dist_matrix, batch)
    rows = torch.arange(batch, device=device).view(batch, 1)
    for _ in range(max_iterations):
        idx = torch.randint(1, length - 1, (batch, 2), device=device, generator=generator)
        i = idx.min(dim=1).values.view(batch, 1)
        j = idx.max(dim=1).values.view(batch, 1)
        node_i, node_j = torch.gather(tours, 1, i), torch.gather(tours, 1, j)
        valid = (node_i != 0) & (node_j != 0) & (i != j)
        if not bool(valid.any()):
            continue
        p_i, n_i = torch.gather(tours, 1, i - 1), torch.gather(tours, 1, i + 1)
        p_j, n_j = torch.gather(tours, 1, j - 1), torch.gather(tours, 1, j + 1)
        d_curr = dist[rows, p_i, node_i] + dist[rows, node_i, n_i] + dist[rows, p_j, node_j] + dist[rows, node_j, n_j]
        d_new = dist[rows, p_i, node_j] + dist[rows, node_j, n_i] + dist[rows, p_j, node_i] + dist[rows, node_i, n_j]
        adjacent = j == i + 1  # p_i -> i -> j -> n_j becomes p_i -> j -> i -> n_j
        d_curr_adj = dist[rows, p_i, node_i] + dist[rows, node_i, node_j] + dist[rows, node_j, n_j]
        d_new_adj = dist[rows, p_i, node_j] + dist[rows, node_j, node_i] + dist[rows, node_i, n_j]
        gain = torch.where(adjacent, d_curr_adj - d_new_adj, d_curr - d_new)
        improved = ((gain > IMPROVEMENT_EPSILON) & valid).squeeze(1)
        if bool(improved.any()):
            sub = tours[improved]
            sub_i, sub_j = i[improved], j[improved]
            val_i, val_j = torch.gather(sub, 1, sub_i), torch.gather(sub, 1, sub_j)
            sub = sub.scatter(1, sub_i, val_j).scatter(1, sub_j, val_i)
            tours[improved] = sub
    return tours if is_batch else tours.squeeze(0)


DEFAULT_OPERATORS = (vectorized_two_opt, vectorized_relocate, vectorized_swap)

__all__ = [
    "DEFAULT_OPERATORS",
    "IMPROVEMENT_EPSILON",
    "tour_length",
    "vectorized_relocate",
    "vectorized_swap",
    "vectorized_two_opt",
]
