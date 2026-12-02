"""Prize-Collecting Travelling Salesman Problem (PCTSP): environment, generator and static evaluator.

Adapted from WSmart-Route ``logic/src/envs/pctsp.py``. The route must collect at least ``prize_required`` prize
(or visit every customer) before returning to the depot; skipped customers cost their penalty.

Instance keys: ``locs`` ``[B, N, 2]``, ``depot`` ``[B, 2]``, ``penalty`` ``[B, N]``,
``deterministic_prize`` ``[B, N]``, ``stochastic_prize`` ``[B, N]``. After reset: ``penalty`` ``[B, N+1]`` and
``real_prize`` ``[B, N+1]`` (depot 0), ``expected_prize`` ``[B, N]`` (customers only, the deterministic prize),
``cur_total_prize`` ``[B]``, ``cur_total_penalty`` ``[B]`` (penalties still owed), ``prize_required`` ``[B]``.

Two definitions of the objective coexist, as upstream:

* :meth:`PCTSPEnv.get_reward` (the RL training signal) is ``saved_penalty - (tour_length + remaining_penalty)``.
* :meth:`PCTSP.evaluate_tour` ``cost`` is ``tour_length + remaining_penalty`` (the usual PCTSP cost).

Since ``saved + remaining`` is the constant total penalty, the training reward weighs penalties twice as much as
``-cost`` does. The port keeps the upstream reward unchanged; use ``cost`` (``env.evaluate``) when comparing with
reference solutions.

Difference from upstream: ``current_node`` is ``[B, 1]`` like every other routing env (upstream used ``[B]``
here only).

Attributes:
    MAX_PENALTIES: Penalty scale per problem size.
    PCTSPGenerator: Instance generator.
    PCTSPEnv: PCTSP environment.
    PCTSP: Static evaluator.
    PCTSP_SPEC: Problem specification.

Example:
    >>> env = PCTSPEnv(num_loc=10, seed=0)
    >>> td = env.reset(batch_size=[2])
    >>> td["penalty"].shape, td["expected_prize"].shape
    (torch.Size([2, 11]), torch.Size([2, 10]))
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, cast

import torch
from tensordict import TensorDict, TensorDictBase

from .base import as_batch_nodes
from .generators import Generator
from .problem import BaseProblem
from .registry import register_routing_env, register_routing_generator
from .routing import RoutingEnv
from .spec import PROBLEMS, ProblemSpec

MAX_PENALTIES: dict[int, float] = {20: 2.0, 50: 3.0, 100: 4.0}


@register_routing_generator("pctsp")
class PCTSPGenerator(Generator):
    """Generator of PCTSP instances.

    Attributes:
        penalty_factor: Scale factor of the maximum penalty.
        prize_required: Minimum total prize before the route may return.
        max_penalty: Maximum per-node skip penalty (``table value * penalty_factor / num_loc``).
        depot_type: Depot placement.
    """

    def __init__(
        self,
        num_loc: int = 20,
        min_loc: float = 0.0,
        max_loc: float = 1.0,
        loc_distribution: str | Callable[..., torch.Tensor] = "uniform",
        penalty_factor: float = 3.0,
        prize_required: float = 1.0,
        depot_type: str = "random",
        device: str | torch.device = "cpu",
        **kwargs: Any,
    ) -> None:
        """Initialise the PCTSP generator.

        Args:
            num_loc: Number of customers.
            min_loc: Lower coordinate bound.
            max_loc: Upper coordinate bound.
            loc_distribution: Location distribution.
            penalty_factor: Scales the maximum penalty.
            prize_required: Minimum total prize to collect before returning.
            depot_type: Depot placement (``"random"``, ``"center"``, ``"corner"``).
            device: Device of the generated tensors.
            kwargs: Forwarded to :class:`Generator` (``seed`` ...).
        """
        super().__init__(
            num_loc=num_loc,
            min_loc=min_loc,
            max_loc=max_loc,
            loc_distribution=loc_distribution,
            device=device,
            **kwargs,
        )
        self.penalty_factor = penalty_factor
        self.prize_required = prize_required
        self.depot_type = depot_type
        self._record_init(penalty_factor=penalty_factor, prize_required=prize_required, depot_type=depot_type)
        closest = min(MAX_PENALTIES.keys(), key=lambda x: abs(x - num_loc))
        base_max_pen = MAX_PENALTIES.get(num_loc, MAX_PENALTIES[closest])
        self.max_penalty = base_max_pen * penalty_factor / num_loc

    def _generate(self, batch_size: tuple[int, ...]) -> TensorDict:
        """Draw a batch of PCTSP instances.

        Args:
            batch_size: Batch shape.

        Returns:
            TensorDict with ``locs``, ``depot``, ``penalty``, ``deterministic_prize`` and ``stochastic_prize``.
        """
        locs = self._generate_locations(batch_size)
        depot = self._generate_depot(batch_size)
        penalty = torch.rand(*batch_size, self.num_loc, device=self.device, generator=self.generator) * self.max_penalty
        # Deterministic prize uniform in [0, 4 / n]: expected total 2, so about half the nodes are needed.
        max_det_prize = 4.0 / self.num_loc
        deterministic_prize = (
            torch.rand(*batch_size, self.num_loc, device=self.device, generator=self.generator) * max_det_prize
        )
        # Stochastic prize uniform in [0, 2 * deterministic], mean = deterministic.
        stochastic_prize = (
            torch.rand(*batch_size, self.num_loc, device=self.device, generator=self.generator)
            * 2.0
            * deterministic_prize
        )
        return TensorDict(
            {
                "locs": locs,
                "depot": depot,
                "penalty": penalty,
                "deterministic_prize": deterministic_prize,
                "stochastic_prize": stochastic_prize,
            },
            batch_size=list(batch_size),
            device=self.device,
        )

    def _generate_depot(self, batch_size: tuple[int, ...]) -> torch.Tensor:
        """Depot coordinates.

        Args:
            batch_size: Batch shape.

        Returns:
            Depot ``[*B, 2]``.
        """
        if self.depot_type == "center":
            center = (self.max_loc + self.min_loc) / 2.0
            return torch.full((*batch_size, 2), center, device=self.device, dtype=torch.float32)
        if self.depot_type == "corner":
            return torch.full((*batch_size, 2), self.min_loc, device=self.device, dtype=torch.float32)
        return self._uniform_locations(batch_size, 1).squeeze(-2)


class PCTSP(BaseProblem):
    """Static evaluation of PCTSP tours."""

    NAME = "pctsp"

    @staticmethod
    def evaluate_tour(
        dataset: Mapping[str, Any],
        pi: torch.Tensor,
        dist_matrix: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        """Tour length plus the penalties of the skipped customers.

        Args:
            dataset: Instance or reset state (``penalty``, ``locs``).
            pi: Tours ``[B, L]``.
            dist_matrix: Optional distance matrix.
            kwargs: Unused.

        Returns:
            ``cost`` (= length + remaining penalty), ``reward`` (= -cost), ``saved_penalty``, ``length``,
            ``valid`` and ``total`` tensors ``[B]``.
        """
        if pi.size(-1) <= 1:
            pen = dataset["penalty"].sum(-1) if "penalty" in dataset else torch.zeros(pi.size(0), device=pi.device)
            return {
                "cost": pen,
                "reward": -pen,
                "saved_penalty": torch.zeros_like(pen),
                "length": torch.zeros_like(pen),
                "valid": torch.ones_like(pen, dtype=torch.bool),
                "total": pen,
            }
        penalty = dataset.get("penalty", torch.zeros(pi.size(0), pi.size(1), device=pi.device))
        if "visited" in dataset:
            num_nodes = dataset["visited"].size(-1)
        elif "locs" in dataset:
            loc_s = dataset["locs"].shape[-2]
            num_nodes = loc_s + 1 if "depot" in dataset else loc_s
        else:
            num_nodes = penalty.shape[-1] + 1
        if penalty.shape[-1] == num_nodes - 1 or penalty.shape[-1] <= int(pi.max().item()):
            penalty = torch.cat([torch.zeros_like(penalty[:, :1]), penalty], dim=-1)

        # A customer's penalty is saved once, however often the index appears (only the depot may repeat).
        visited = torch.zeros_like(penalty, dtype=torch.bool).scatter(1, pi, True)
        saved_penalty = (penalty * visited.float()).sum(-1)
        length = PCTSP.get_tour_length(dataset, pi, dist_matrix)
        remaining_penalty = penalty.sum(-1) - saved_penalty
        neg_reward = length + remaining_penalty
        return {
            "cost": neg_reward,
            "reward": -neg_reward,
            "saved_penalty": saved_penalty,
            "length": length,
            "valid": torch.ones_like(neg_reward, dtype=torch.bool),
            "total": neg_reward,
        }


@register_routing_env("pctsp")
class PCTSPEnv(RoutingEnv):
    """PCTSP environment on the routing base.

    Attributes:
        stochastic: Whether the collected prize is the stochastic one (SPCTSP) rather than the deterministic one.
    """

    name: str = "pctsp"
    node_dim: int = 2
    require_all_customers: bool = False
    stochastic: bool = False
    problem = PCTSP

    def __init__(
        self,
        generator: PCTSPGenerator | None = None,
        generator_params: dict[str, Any] | None = None,
        device: str | torch.device = "cpu",
        **kwargs: Any,
    ) -> None:
        """Initialise the PCTSP environment.

        Args:
            generator: Instance generator (built from ``generator_params`` / ``kwargs`` when None).
            generator_params: Generator parameters (``num_loc``, ``penalty_factor``, ``prize_required``, ``seed``).
            device: Device of the episode tensors.
            kwargs: Generator parameters when ``generator_params`` is None.
        """
        generator_params = generator_params or kwargs
        if generator is None:
            generator = PCTSPGenerator(**generator_params, device=device)
        super().__init__(
            generator=generator,
            generator_params=generator_params,
            resources=(),
            revenue=1.0,
            cost_weight=1.0,
            device=device,
            **kwargs,
        )

    def _reset_instance(self, tensordict: TensorDictBase) -> TensorDictBase:
        """Initialise the PCTSP episode state.

        Args:
            tensordict: Instance (or initial state, returned unchanged).

        Returns:
            The initial state.
        """
        if "visited" in tensordict:
            return tensordict
        device = tensordict.device
        bs = tensordict.batch_size
        if self._needs_depot_prepend(tensordict):
            tensordict["locs"] = torch.cat(
                [cast(torch.Tensor, tensordict["depot"]).unsqueeze(-2), cast(torch.Tensor, tensordict["locs"])],
                dim=-2,
            )
        locs = cast(torch.Tensor, tensordict["locs"])
        num_nodes = locs.shape[-2]
        zero = torch.zeros(*bs, 1, device=device)
        prize_key = "stochastic_prize" if self.stochastic else "deterministic_prize"
        tensordict["real_prize"] = torch.cat([zero, cast(torch.Tensor, tensordict[prize_key])], dim=-1)
        penalty = cast(torch.Tensor, tensordict["penalty"])
        if penalty.shape[-1] == num_nodes - 1:
            penalty = torch.cat([zero, penalty], dim=-1)
        tensordict["penalty"] = penalty
        tensordict["expected_prize"] = tensordict["deterministic_prize"]

        tensordict["current_node"] = torch.zeros(*bs, 1, dtype=torch.long, device=device)
        tensordict["prev_node"] = torch.zeros(*bs, dtype=torch.long, device=device)
        tensordict["visited"] = torch.zeros(*bs, num_nodes, dtype=torch.bool, device=device)
        tensordict["cur_total_prize"] = torch.zeros(*bs, dtype=torch.float32, device=device)
        tensordict["cur_total_penalty"] = penalty[..., 1:].sum(-1)
        prize_required = getattr(self.generator, "prize_required", 1.0)
        tensordict["prize_required"] = torch.full((*bs,), float(prize_required), device=device, dtype=torch.float32)
        tensordict["tour"] = torch.zeros(*bs, 0, dtype=torch.long, device=device)
        tensordict["tour_length"] = torch.zeros(*bs, dtype=torch.float32, device=device)
        tensordict["step_distance"] = torch.zeros(*bs, dtype=torch.float32, device=device)
        return tensordict

    def _step_instance(self, tensordict: TensorDictBase) -> TensorDictBase:
        """Move, collect the real prize and remove the node's penalty from the amount owed.

        Args:
            tensordict: State copy with ``action``.

        Returns:
            The updated state.
        """
        action = as_batch_nodes(cast(torch.Tensor, tensordict["action"]))
        current = as_batch_nodes(cast(torch.Tensor, tensordict["current_node"]))
        locs = cast(torch.Tensor, tensordict["locs"])
        current_loc = locs.gather(1, current[:, None, None].expand(-1, -1, 2)).squeeze(1)
        next_loc = locs.gather(1, action[:, None, None].expand(-1, -1, 2)).squeeze(1)
        distance = torch.norm(next_loc - current_loc, dim=-1)
        tensordict["step_distance"] = distance
        tensordict["prev_node"] = current.clone()
        tensordict["tour_length"] = cast(torch.Tensor, tensordict["tour_length"]) + distance

        # Only a first visit collects the prize and saves the penalty (a done route idles at the depot,
        # whose prize and penalty are 0).
        first_visit = ~cast(torch.Tensor, tensordict["visited"]).gather(1, action.unsqueeze(-1)).squeeze(-1)
        prize_here = cast(torch.Tensor, tensordict["real_prize"]).gather(-1, action.unsqueeze(-1)).squeeze(-1)
        penalty_here = cast(torch.Tensor, tensordict["penalty"]).gather(-1, action.unsqueeze(-1)).squeeze(-1)
        tensordict["cur_total_prize"] = cast(torch.Tensor, tensordict["cur_total_prize"]) + prize_here * first_visit
        tensordict["cur_total_penalty"] = (
            cast(torch.Tensor, tensordict["cur_total_penalty"]) - penalty_here * first_visit
        )
        tensordict["visited"] = cast(torch.Tensor, tensordict["visited"]).scatter(1, action.unsqueeze(-1), True)
        tensordict["current_node"] = action.unsqueeze(-1)
        tensordict["tour"] = torch.cat([cast(torch.Tensor, tensordict["tour"]), action.unsqueeze(-1)], dim=-1)
        return tensordict

    def _check_done(self, tensordict: TensorDictBase) -> torch.Tensor:
        """Done when back at the depot after at least one step.

        Args:
            tensordict: Next state.

        Returns:
            Bool tensor ``[B]``.
        """
        current = cast(torch.Tensor, tensordict["current_node"]).reshape(-1)
        step = cast(torch.Tensor, tensordict["i"]).reshape(-1)
        return (current == 0) & (step > 0)

    def _get_action_mask(self, tensordict: TensorDictBase) -> torch.Tensor:
        """Unvisited customers until the depot is reached; the depot opens once the prize is met.

        Args:
            tensordict: State.

        Returns:
            Bool mask ``[B, N+1]``.
        """
        visited = cast(torch.Tensor, tensordict["visited"])
        depot_done = visited[..., 0:1]
        mask = ~(visited | depot_done)
        prize_met = cast(torch.Tensor, tensordict["cur_total_prize"]) >= cast(
            torch.Tensor, tensordict["prize_required"]
        )
        all_visited = visited[..., 1:].all(dim=-1)
        mask[..., 0] = prize_met | all_visited
        return mask

    def _get_reward(self, tensordict: TensorDictBase, actions: torch.Tensor | None = None) -> torch.Tensor:
        """Upstream training reward ``saved_penalty - (tour_length + remaining_penalty)``.

        Args:
            tensordict: State with ``penalty``, ``tour_length`` and ``cur_total_penalty``.
            actions: Optional action sequence ``[B, L]``; when given, the saved penalties are read from it.

        Returns:
            Reward ``[B]``.
        """
        penalty = cast(torch.Tensor, tensordict["penalty"])
        if actions is not None and actions.dim() == 2 and actions.size(-1) > 0:
            visited = torch.zeros_like(penalty, dtype=torch.bool).scatter(1, actions.long(), True)
            saved_pen = (penalty * visited.float()).sum(-1)
            remaining_pen = penalty[..., 1:].sum(-1) - saved_pen
        else:
            remaining_pen = cast(torch.Tensor, tensordict["cur_total_penalty"])
            saved_pen = penalty[..., 1:].sum(-1) - remaining_pen
        return saved_pen - (cast(torch.Tensor, tensordict["tour_length"]) + remaining_pen)

    def _check_solution(self, td: Any, actions: torch.Tensor) -> torch.Tensor:
        """Elementary tours that collect ``prize_required`` or visit every customer.

        Args:
            td: Reset initial state.
            actions: Tours ``[B, L]``.

        Returns:
            Bool tensor ``[B]``.
        """
        real_prize = cast(torch.Tensor, td["real_prize"])
        visited = torch.zeros_like(real_prize, dtype=torch.bool).scatter(1, actions, True)
        collected = (real_prize * visited.float()).sum(-1)
        enough = (collected >= cast(torch.Tensor, td["prize_required"]) - 1e-6) | visited[:, 1:].all(-1)
        return super()._check_solution(td, actions) & enough


def _pctsp_objective(cost: Any, **kwargs: Any) -> float:
    """PCTSP objective (negative length plus remaining penalty).

    Args:
        cost: Tour length plus remaining penalty.
        kwargs: Unused.

    Returns:
        ``-cost``.
    """
    return -float(cost)


PCTSP_SPEC = PROBLEMS.register(
    ProblemSpec(
        name="pctsp",
        objective=_pctsp_objective,
        metrics=("cost", "reward", "saved_penalty", "length"),
        env_target=f"{__name__}:PCTSPEnv",
        expand_pool=True,
    )
)

__all__ = ["MAX_PENALTIES", "PCTSP", "PCTSP_SPEC", "PCTSPEnv", "PCTSPGenerator"]
