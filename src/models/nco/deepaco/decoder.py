"""Ant-colony construction from a heatmap (DeepACO decoder), with optional 2-opt refinement.

Adapted from WSmart-Route ``logic/src/models/subnets/decoders/deepaco/decoder.py``. The ant logic is unchanged:

* ``prob = exp(heatmap) ** alpha * (1 / distance) ** beta``;
* each of ``n_ants`` ants starts at node 0 and samples the next unvisited node proportionally to ``prob``
  (``torch.multinomial`` with the decoder's seeded generator), summing the log-probabilities;
* the best ant per instance is kept, and the returned log-likelihood is the **mean** log-likelihood of all ants;
* optional 2-opt (segment reversals with node 0 fixed, at most 10 sweeps).

Changes (interface level):

* Tours are Hamiltonian cycles over every node (the TSP; upstream ignored any other constraint), so the decoder
  only supports the ``tsp`` environment. The internal tour ``[0, c1, ..., cN]`` is returned as the zoo TSP action
  sequence ``[c1, ..., cN, 0]`` (the environment starts at the depot and ends the episode by returning to it);
  the cost of the closed tour is identical.
* ``construct`` accepts a ``generator`` override; ``n_iterations`` and ``rho`` are stored as upstream (where they
  were not used either: there is no pheromone update between iterations).
* The sampling distribution is detached before ``torch.multinomial`` (it never carried a gradient there).

Attributes:
    ACODecoder: Ant colony decoder.
    tours_to_actions: Internal tours -> environment actions.

Example:
    >>> dec = ACODecoder(n_ants=8, use_local_search=True, seed=0)
    >>> out = dec.construct(env.reset(instances), heatmap, env)
    >>> out["actions"].shape, out["reward"].shape, out["log_likelihood"].shape
"""

from __future__ import annotations

from typing import Any, cast

import torch
from tensordict import TensorDictBase

from ..common.non_autoregressive import NonAutoregressiveDecoder


def tours_to_actions(tours: torch.Tensor) -> torch.Tensor:
    """Turn tours that start at node 0 into actions that end at node 0.

    Args:
        tours: ``[..., N]`` with ``tours[..., 0] == 0``.

    Returns:
        ``[..., N]``: ``tours`` rotated left by one.
    """
    return torch.roll(tours, shifts=-1, dims=-1)


class ACODecoder(NonAutoregressiveDecoder):
    """Ant Colony Optimisation decoder.

    Attributes:
        n_ants: Ants per instance.
        n_iterations: ACO iterations (stored; upstream performed a single construction round).
        alpha: Pheromone exponent.
        beta: Heuristic (inverse distance) exponent.
        rho: Evaporation rate (stored; unused upstream).
        use_local_search: Apply 2-opt.
        seed: Seed of :attr:`generator`.
        generator: Torch generator of the ant draws.
    """

    def __init__(
        self,
        n_ants: int = 20,
        n_iterations: int = 1,
        alpha: float = 1.0,
        beta: float = 2.0,
        rho: float = 0.1,
        use_local_search: bool = True,
        seed: int = 42,
        **kwargs: Any,
    ) -> None:
        """Initialise the decoder (upstream defaults).

        Args:
            n_ants: Ants per instance.
            n_iterations: ACO iterations.
            alpha: Pheromone exponent.
            beta: Heuristic exponent.
            rho: Evaporation rate.
            use_local_search: Apply 2-opt.
            seed: Generator seed.
            kwargs: ``device`` of the generator; others ignored.
        """
        super().__init__()
        self.n_ants = n_ants
        self.n_iterations = n_iterations
        self.alpha = alpha
        self.beta = beta
        self.rho = rho
        self.use_local_search = use_local_search
        self.seed = seed
        self.init_device = kwargs.get("device", "cpu")
        self.generator = torch.Generator(device=self.init_device).manual_seed(seed)

    def __getstate__(self) -> dict[str, Any]:
        """Pickle / deepcopy state (the generator is stored as its state).

        Returns:
            State dict.
        """
        state = self.__dict__.copy()
        state["generator_state"] = self.generator.get_state()
        state["generator_device"] = str(self.generator.device)
        del state["generator"]
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore the state and the generator.

        Args:
            state: State from :meth:`__getstate__`.
        """
        gen_state = state.pop("generator_state")
        gen_device = state.pop("generator_device")
        self.__dict__.update(state)
        self.generator = torch.Generator(device=gen_device)
        self.generator.set_state(gen_state)

    def manual_seed(self, seed: int) -> None:
        """Re-seed the ant generator.

        Args:
            seed: Seed.
        """
        self.seed = seed
        self.generator.manual_seed(seed)

    def forward(
        self, td: TensorDictBase, heatmap: torch.Tensor, env: Any, **kwargs: Any
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Step logits for step-wise decoding: the heatmap row of the current node.

        Args:
            td: Current state.
            heatmap: ``[B, N, N]``.
            env: Environment (unused).
            kwargs: Ignored.

        Returns:
            ``(logits [B, N], action_mask [B, N])``.
        """
        current = td.get("current_node", None)
        if current is None:
            current = torch.zeros(td.batch_size[0], dtype=torch.long, device=heatmap.device)
        current = cast(torch.Tensor, current).reshape(-1)
        logits = heatmap.gather(1, current.view(-1, 1, 1).expand(-1, 1, heatmap.size(-1))).squeeze(1)
        return logits, cast(torch.Tensor, td["action_mask"])

    def construct(
        self,
        td: TensorDictBase,
        heatmap: torch.Tensor,
        env: Any = None,
        num_starts: int = 1,
        return_all: bool = False,
        generator: torch.Generator | None = None,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        """Run the ants on ``heatmap``.

        Args:
            td: Reset state with ``locs`` ``[B, N, 2]``.
            heatmap: Edge log-probabilities ``[B, N, N]``.
            env: Environment (unused, as upstream).
            num_starts: Unused (kept from upstream).
            return_all: Return every ant (``[B, n_ants, ...]``) instead of the best one.
            generator: Generator override (default :attr:`generator`).
            kwargs: Ignored.

        Returns:
            Best ant: ``actions [B, N]``, ``reward [B]`` (-tour length), ``log_likelihood [B]`` (mean over ants).
            With ``return_all``: ``actions [B, A, N]``, ``reward [B, A]``, ``log_likelihood [B, A]`` and, with
            local search, ``ls_actions``, ``ls_reward`` and ``ls_log_likelihood`` (= ``log_likelihood``).
        """
        gen = generator if generator is not None else self.generator
        pheromone = heatmap.exp()
        locs = cast(torch.Tensor, td["locs"])
        dist_matrix = torch.cdist(locs, locs, p=2)
        heuristic = 1.0 / (dist_matrix + 1e-10)
        prob_matrix = (pheromone**self.alpha) * (heuristic**self.beta)

        if return_all:
            all_tours, all_costs, all_log_probs = self._run_ants_all(prob_matrix, dist_matrix, gen)
            out = {
                "actions": tours_to_actions(all_tours),
                "reward": -all_costs,
                "log_likelihood": all_log_probs,
            }
            if self.use_local_search:
                b, a, n = all_tours.shape
                flat_dist = dist_matrix.unsqueeze(1).expand(b, a, n, n).reshape(b * a, n, n)
                ls_tours, ls_costs = self._two_opt(all_tours.reshape(b * a, n), flat_dist)
                out["ls_actions"] = tours_to_actions(ls_tours.reshape(b, a, n))
                out["ls_reward"] = -ls_costs.reshape(b, a)
                out["ls_log_likelihood"] = all_log_probs
            return out

        best_tours, best_costs, log_probs = self._run_ants(prob_matrix, dist_matrix, gen)
        if self.use_local_search:
            best_tours, best_costs = self._two_opt(best_tours, dist_matrix)
        return {"actions": tours_to_actions(best_tours), "reward": -best_costs, "log_likelihood": log_probs}

    def _run_ants(
        self, prob_matrix: torch.Tensor, dist_matrix: torch.Tensor, generator: torch.Generator
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Best ant per instance and the mean log-likelihood of all ants.

        Args:
            prob_matrix: ``[B, N, N]``.
            dist_matrix: ``[B, N, N]``.
            generator: Generator of the draws.

        Returns:
            ``(best_tours [B, N], best_costs [B], mean_log_prob [B])``.
        """
        batch_size, num_nodes, _ = prob_matrix.shape
        device = prob_matrix.device
        best_tours = torch.zeros(batch_size, num_nodes, dtype=torch.long, device=device)
        best_costs = torch.full((batch_size,), float("inf"), device=device)
        total_log_probs = torch.zeros(batch_size, device=device)
        for _ in range(self.n_ants):
            tours, costs, log_probs = self._construct_tour(prob_matrix, dist_matrix, generator)
            improved = costs < best_costs
            best_costs = torch.where(improved, costs, best_costs)
            best_tours = torch.where(improved.unsqueeze(-1), tours, best_tours)
            total_log_probs = total_log_probs + log_probs
        return best_tours, best_costs, total_log_probs / self.n_ants

    def _run_ants_all(
        self, prob_matrix: torch.Tensor, dist_matrix: torch.Tensor, generator: torch.Generator
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Every ant.

        Args:
            prob_matrix: ``[B, N, N]``.
            dist_matrix: ``[B, N, N]``.
            generator: Generator of the draws.

        Returns:
            ``(tours [B, A, N], costs [B, A], log_probs [B, A])``.
        """
        tours, costs, log_probs = [], [], []
        for _ in range(self.n_ants):
            t, c, lp = self._construct_tour(prob_matrix, dist_matrix, generator)
            tours.append(t)
            costs.append(c)
            log_probs.append(lp)
        return torch.stack(tours, dim=1), torch.stack(costs, dim=1), torch.stack(log_probs, dim=1)

    def _construct_tour(
        self, prob_matrix: torch.Tensor, dist_matrix: torch.Tensor, generator: torch.Generator
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """One ant per instance, starting at node 0.

        Args:
            prob_matrix: ``[B, N, N]``.
            dist_matrix: ``[B, N, N]``.
            generator: Generator of the draws.

        Returns:
            ``(tour [B, N], cost [B], log_prob [B])``.
        """
        batch_size, num_nodes, _ = prob_matrix.shape
        device = prob_matrix.device
        rows = torch.arange(batch_size, device=device)
        tour = [torch.zeros(batch_size, dtype=torch.long, device=device)]
        visited = torch.zeros(batch_size, num_nodes, dtype=torch.bool, device=device)
        visited[:, 0] = True
        total_log_prob = torch.zeros(batch_size, device=device, dtype=prob_matrix.dtype)
        current = tour[0]
        for _ in range(num_nodes - 1):
            probs = prob_matrix[rows, current].masked_fill(visited, 0.0)
            probs = probs / (probs.sum(dim=-1, keepdim=True) + 1e-10)
            next_node = torch.multinomial(probs.detach(), 1, generator=generator).squeeze(-1)
            tour.append(next_node)
            visited = visited.clone()
            visited[rows, next_node] = True
            total_log_prob = total_log_prob + torch.log(probs[rows, next_node] + 1e-10)
            current = next_node
        tour_tensor = torch.stack(tour, dim=1)
        return tour_tensor, self._compute_tour_cost(tour_tensor, dist_matrix), total_log_prob

    @staticmethod
    def _compute_tour_cost(tour: torch.Tensor, dist_matrix: torch.Tensor) -> torch.Tensor:
        """Closed tour length.

        Args:
            tour: ``[B, N]``.
            dist_matrix: ``[B, N, N]``.

        Returns:
            ``[B]``.
        """
        batch_idx = torch.arange(tour.size(0), device=tour.device).unsqueeze(-1)
        return dist_matrix[batch_idx, tour, torch.roll(tour, -1, dims=1)].sum(dim=-1)

    def _two_opt(self, tours: torch.Tensor, dist_matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """2-opt by segment reversal (position 0 fixed), at most 10 sweeps, keeping strict improvements.

        Args:
            tours: ``[B, N]``.
            dist_matrix: ``[B, N, N]``.

        Returns:
            ``(tours [B, N], costs [B])``.
        """
        num_nodes = tours.size(1)
        best_tours = tours.clone()
        best_costs = self._compute_tour_cost(best_tours, dist_matrix)
        max_iters = 10
        for _ in range(max_iters):
            improved = False
            for i in range(1, num_nodes - 1):
                for j in range(i + 1, num_nodes):
                    new_tours = best_tours.clone()
                    new_tours[:, i : j + 1] = torch.flip(best_tours[:, i : j + 1], dims=[1])
                    new_costs = self._compute_tour_cost(new_tours, dist_matrix)
                    improved_mask = new_costs < best_costs
                    if bool(improved_mask.any()):
                        improved = True
                        best_costs = torch.where(improved_mask, new_costs, best_costs)
                        best_tours = torch.where(improved_mask.unsqueeze(-1), new_tours, best_tours)
            if not improved:
                break
        return best_tours, best_costs


__all__ = ["ACODecoder", "tours_to_actions"]
