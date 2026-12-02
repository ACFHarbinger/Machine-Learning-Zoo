"""Orienteering Problem (OP): environment, generator and static evaluator.

Adapted from WSmart-Route ``logic/src/envs/op.py``. The vehicle collects prizes on a single route from the
depot whose length may not exceed ``max_length``; the reward is the collected prize.

Instance keys: ``locs`` ``[B, N, 2]``, ``depot`` ``[B, 2]``, ``prize`` ``[B, N]``, ``max_length`` ``[B]``.
After reset: ``prize`` ``[B, N+1]`` (depot 0), ``max_length`` ``[B]`` unchanged, ``node_budget`` ``[B, N+1]``
(the length budget left at each node once the return to the depot is reserved:
``max_length - dist(node, depot) - 1e-6``) and ``current_total_prize`` ``[B]``.

Differences from upstream: upstream overwrote ``max_length`` with the per-node budget at reset; this port keeps
``max_length`` as the scalar budget and stores the per-node budget under ``node_budget``, so static evaluation
of a reset state reads the right budget. The ``"uniform"`` prize is drawn from the generator's private RNG
(upstream used the global torch RNG).

Attributes:
    MAX_LENGTHS: Default length budget per problem size.
    OPGenerator: Instance generator.
    OPEnv: OP environment (reward = collected prize).
    OP: Static evaluator (``cost`` = -prize, so lower is better as for every problem).
    OP_SPEC: Problem specification.

Example:
    >>> env = OPEnv(num_loc=10, max_length=2.0, seed=0)
    >>> td = env.reset(batch_size=[2])
    >>> td["node_budget"].shape
    torch.Size([2, 11])
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, cast

import torch
from tensordict import TensorDict, TensorDictBase

from ...exceptions import ConfigurationError
from .base import as_batch_nodes
from .generators import RoutingGenerator
from .problem import BaseProblem
from .registry import register_routing_env, register_routing_generator
from .routing import RoutingEnv
from .spec import PROBLEMS, ProblemSpec

MAX_LENGTHS: dict[int, float] = {20: 2.0, 50: 3.0, 100: 4.0}


@register_routing_generator("op")
class OPGenerator(RoutingGenerator):
    """Generator of OP instances.

    Attributes:
        prize_type: ``"uniform"`` (continuous in [0, 1)), ``"dist"`` (grows with the distance to the depot),
            ``"unif"`` (uniform over {0.01, ..., 1.0}) or ``"const"`` (1.0).
        max_length: Route length budget.
    """

    def __init__(
        self,
        num_loc: int = 50,
        min_loc: float = 0.0,
        max_loc: float = 1.0,
        loc_distribution: str | Callable[..., torch.Tensor] = "uniform",
        prize_type: str = "uniform",
        max_length: float | None = 2.0,
        depot_type: str = "random",
        device: str | torch.device = "cpu",
        **kwargs: Any,
    ) -> None:
        """Initialise the OP generator.

        Args:
            num_loc: Number of customers.
            min_loc: Lower coordinate bound.
            max_loc: Upper coordinate bound.
            loc_distribution: Location distribution.
            prize_type: Prize generation method.
            max_length: Length budget; None takes the :data:`MAX_LENGTHS` entry closest to ``num_loc``.
            depot_type: Depot placement.
            device: Device of the generated tensors.
            kwargs: Forwarded to :class:`RoutingGenerator`.
        """
        super().__init__(
            num_loc=num_loc,
            min_loc=min_loc,
            max_loc=max_loc,
            loc_distribution=loc_distribution,
            depot_type=depot_type,
            device=device,
            **kwargs,
        )
        self.prize_type = prize_type
        self._record_init(prize_type=prize_type, max_length=max_length)
        if max_length is None:
            closest = min(MAX_LENGTHS.keys(), key=lambda x: abs(x - num_loc))
            max_length = MAX_LENGTHS[closest]
        self.max_length = float(max_length)

    def _generate(self, batch_size: tuple[int, ...]) -> TensorDict:
        """Draw a batch of OP instances.

        Args:
            batch_size: Batch shape.

        Returns:
            TensorDict with ``locs``, ``depot``, ``prize`` and ``max_length``.
        """
        td = super()._generate(batch_size)
        bs = tuple(td.batch_size)
        td["prize"] = self._generate_prize(bs, cast(torch.Tensor, td["locs"]), cast(torch.Tensor, td["depot"]))
        td["max_length"] = torch.full(bs, self.max_length, device=self.device)
        return td

    def _generate_prize(self, batch_size: tuple[int, ...], locs: torch.Tensor, depot: torch.Tensor) -> torch.Tensor:
        """Prizes ``[*B, num_loc]`` for :attr:`prize_type`.

        Args:
            batch_size: Batch shape.
            locs: Customer coordinates.
            depot: Depot coordinates.

        Returns:
            Prizes.

        Raises:
            ConfigurationError: On an unknown prize type.
        """
        if self.prize_type == "uniform":
            return torch.rand((*batch_size, self.num_loc), device=self.device, generator=self.generator)
        if self.prize_type == "const":
            return torch.ones(*batch_size, self.num_loc, device=self.device, dtype=torch.float32)
        if self.prize_type == "unif":
            draws = torch.randint(0, 100, (*batch_size, self.num_loc), device=self.device, generator=self.generator)
            return (1 + draws.float()) / 100.0
        if self.prize_type == "dist":
            dist_to_depot = (depot.unsqueeze(-2) - locs).norm(p=2, dim=-1)
            return (1 + (dist_to_depot / dist_to_depot.max(dim=-1, keepdim=True)[0] * 99).int().float()) / 100.0
        raise ConfigurationError(f"Unknown prize type: {self.prize_type}")


class OP(BaseProblem):
    """Static evaluation of OP tours."""

    NAME = "op"

    @staticmethod
    def evaluate_tour(
        dataset: Mapping[str, Any],
        pi: torch.Tensor,
        dist_matrix: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        """Collected prize, length and budget feasibility of ``pi``.

        Args:
            dataset: Instance or reset state (``prize``, ``max_length``, ``locs``).
            pi: Tours ``[B, L]``.
            dist_matrix: Optional distance matrix.
            kwargs: Unused.

        Returns:
            ``cost`` (= -prize), ``reward`` (= prize), ``prize``, ``length``, ``valid`` (length within budget)
            and ``total`` tensors ``[B]``.
        """
        if pi.size(-1) <= 1:
            z = torch.zeros(pi.size(0), device=pi.device)
            return {
                "cost": z,
                "reward": z,
                "prize": z,
                "length": z,
                "valid": torch.ones_like(z, dtype=torch.bool),
                "total": z,
            }
        prize_all = dataset.get("prize", torch.zeros(pi.size(0), pi.size(1), device=pi.device))
        num_nodes = dataset.get("num_loc")
        if num_nodes is None:
            if "visited" in dataset:
                num_nodes = dataset["visited"].size(-1)
            elif "locs" in dataset:
                loc_s = dataset["locs"].shape[-2]
                num_nodes = loc_s + 1 if "depot" in dataset else loc_s
            else:
                num_nodes = prize_all.shape[-1] + 1
        else:
            num_nodes = int(num_nodes) + 1
        if prize_all.shape[-1] == num_nodes - 1 or prize_all.shape[-1] <= int(pi.max().item()):
            prize_all = torch.cat([torch.zeros_like(prize_all[:, :1]), prize_all], dim=-1)

        collected_prize = prize_all.gather(1, pi).sum(-1)
        length = OP.get_tour_length(dataset, pi, dist_matrix)
        max_len = dataset.get("max_length", 2.0)
        max_len_t = torch.as_tensor(max_len, dtype=torch.float32, device=pi.device).reshape(-1)
        if max_len_t.size(0) != pi.size(0):
            max_len_t = max_len_t.expand(pi.size(0))
        return {
            "cost": -collected_prize,
            "reward": collected_prize,
            "prize": collected_prize,
            "length": length,
            "valid": length <= max_len_t + 1e-4,
            "total": -collected_prize,
        }


@register_routing_env("op")
class OPEnv(RoutingEnv):
    """OP environment on the routing base (reward = collected prize).

    A customer is offered only if the route can reach it and still return to the depot within ``max_length``.
    """

    name: str = "op"
    node_dim: int = 3
    require_all_customers: bool = False
    problem = OP

    def __init__(
        self,
        generator: OPGenerator | None = None,
        generator_params: dict[str, Any] | None = None,
        device: str | torch.device = "cpu",
        **kwargs: Any,
    ) -> None:
        """Initialise the OP environment.

        Args:
            generator: Instance generator (built from ``generator_params`` / ``kwargs`` when None).
            generator_params: Generator parameters (``num_loc``, ``max_length``, ``prize_type``, ``seed`` ...).
            device: Device of the episode tensors.
            kwargs: Generator parameters when ``generator_params`` is None.
        """
        generator_params = generator_params or kwargs
        if generator is None:
            generator = OPGenerator(**generator_params, device=device)
        super().__init__(
            generator=generator,
            generator_params=generator_params,
            resources=(),
            revenue=1.0,
            cost_weight=0.0,
            device=device,
            **kwargs,
        )

    def _reset_instance(self, tensordict: TensorDictBase) -> TensorDictBase:
        """Pad the prizes with the depot and compute the per-node length budget.

        Args:
            tensordict: Instance (or initial state, returned unchanged).

        Returns:
            The initial state.
        """
        if "visited" in tensordict:
            return tensordict
        prize = cast(torch.Tensor, tensordict["prize"])
        tensordict = super()._reset_instance(tensordict)
        locs = cast(torch.Tensor, tensordict["locs"])
        if prize.shape[-1] == locs.shape[-2] - 1:
            prize = torch.cat([torch.zeros_like(prize[..., :1]), prize], dim=-1)
        tensordict["prize"] = prize
        max_length = cast(torch.Tensor, tensordict["max_length"])
        if max_length.dim() > 1:
            max_length = max_length.squeeze(-1)
        tensordict["max_length"] = max_length
        dist_to_depot = (locs[..., 0:1, :] - locs).norm(p=2, dim=-1)
        tensordict["node_budget"] = max_length.unsqueeze(-1) - dist_to_depot - 1e-6
        tensordict["current_total_prize"] = torch.zeros(*tensordict.batch_size, device=tensordict.device)
        return tensordict

    def _step_instance(self, tensordict: TensorDictBase) -> TensorDictBase:
        """Routing step plus prize collection.

        Args:
            tensordict: State copy with ``action``.

        Returns:
            The updated state.
        """
        tensordict = super()._step_instance(tensordict)
        action = as_batch_nodes(cast(torch.Tensor, tensordict["action"]))
        prize_here = cast(torch.Tensor, tensordict["prize"]).gather(-1, action.unsqueeze(-1)).squeeze(-1)
        tensordict["current_total_prize"] = cast(torch.Tensor, tensordict["current_total_prize"]) + prize_here
        return tensordict

    def _get_action_mask(self, tensordict: TensorDictBase) -> torch.Tensor:
        """Unvisited customers reachable within the budget; the depot is always allowed.

        Args:
            tensordict: State.

        Returns:
            Bool mask ``[B, N+1]``.
        """
        current = cast(torch.Tensor, tensordict["current_node"]).reshape(-1)
        locs = cast(torch.Tensor, tensordict["locs"])
        current_loc = locs.gather(1, current[:, None, None].expand(-1, -1, 2)).squeeze(1)
        dist_current_to_node = (locs - current_loc.unsqueeze(1)).norm(p=2, dim=-1)
        tour_length = cast(torch.Tensor, tensordict["tour_length"]).unsqueeze(-1)
        exceeds_budget = tour_length + dist_current_to_node > cast(torch.Tensor, tensordict["node_budget"])
        mask = ~(cast(torch.Tensor, tensordict["visited"]) | exceeds_budget)
        mask[..., 0] = True
        return mask

    def _get_reward(self, tensordict: TensorDictBase, actions: torch.Tensor | None = None) -> torch.Tensor:
        """Collected prize.

        Args:
            tensordict: State.
            actions: Unused.

        Returns:
            Reward ``[B]``.
        """
        return cast(torch.Tensor, tensordict["current_total_prize"])

    def _check_solution(self, td: Any, actions: torch.Tensor) -> torch.Tensor:
        """Elementary tours within the length budget.

        Args:
            td: Reset initial state.
            actions: Tours ``[B, L]``.

        Returns:
            Bool tensor ``[B]``.
        """
        return super()._check_solution(td, actions) & OP.evaluate_tour(td, actions)["valid"]


def _op_objective(prize: Any, **kwargs: Any) -> float:
    """OP objective (collected prize).

    Args:
        prize: Collected prize.
        kwargs: Unused.

    Returns:
        The prize.
    """
    return float(prize)


OP_SPEC = PROBLEMS.register(
    ProblemSpec(
        name="op",
        objective=_op_objective,
        metrics=("cost", "reward", "prize", "length"),
        env_target=f"{__name__}:OPEnv",
        expand_pool=True,
    )
)

__all__ = ["MAX_LENGTHS", "OP", "OP_SPEC", "OPEnv", "OPGenerator"]
