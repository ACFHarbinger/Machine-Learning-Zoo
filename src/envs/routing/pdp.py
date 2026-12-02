"""Pickup and Delivery Problem (PDP): environment, generator and static evaluator.

Adapted from WSmart-Route ``logic/src/envs/pdp.py``. One vehicle leaves the depot and serves ``N`` customers
(``N`` even): customers ``1 .. N/2`` are pickups and customer ``i + N/2`` is the delivery paired with pickup
``i``. A delivery opens only after its pickup, the depot is never an action, and the episode ends when every
customer has been served; the reward is minus the closed tour length (the return leg to the depot is added by
:meth:`~src.envs.routing.routing.RoutingEnv._get_reward`).

Instance keys: ``locs`` ``[B, N, 2]`` (pickups first, then their deliveries), ``depot`` ``[B, 2]``, ``capacity``
``[B]`` (1.0, kept from upstream; no capacity constraint is applied). Extra state keys after reset:
``to_deliver`` ``[B, N+1]`` bool (depot, pickups and the unlocked deliveries) and ``available`` ``[B, N+1]``
bool (customers not served yet; the depot is never available).

Differences from upstream (interface level): the environment is built on the zoo's plain-torch
:class:`~src.envs.routing.routing.RoutingEnv` (no torchrl specs), and :meth:`PDPEnv._check_solution` adds a
static precedence check (every delivery after its pickup, every customer served) on top of the replayed action
mask.

Attributes:
    PDPGenerator: Instance generator (even number of customers).
    PDPEnv: PDP environment.
    PDP: Static evaluator.
    PDP_SPEC: Problem specification.

Example:
    >>> env = PDPEnv(num_loc=10, seed=0)
    >>> td = env.reset(batch_size=[2])
    >>> td["action_mask"][0].tolist()[:7]
    [False, True, True, True, True, True, False]
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, cast

import torch
from tensordict import TensorDict, TensorDictBase

from .base import as_batch_nodes
from .generators import RoutingGenerator
from .problem import BaseProblem, tours_are_elementary
from .registry import register_routing_env, register_routing_generator
from .routing import RoutingEnv
from .spec import PROBLEMS, ProblemSpec


@register_routing_generator("pdp")
class PDPGenerator(RoutingGenerator):
    """Generator of PDP instances: customer locations (pickups, then deliveries), a depot and a capacity.

    ``num_loc`` must be even; an odd value is incremented by one, as upstream.
    """

    def __init__(
        self,
        num_loc: int = 50,
        min_loc: float = 0.0,
        max_loc: float = 1.0,
        loc_distribution: str | Callable[..., torch.Tensor] = "uniform",
        depot_type: str = "random",
        device: str | torch.device = "cpu",
        **kwargs: Any,
    ) -> None:
        """Initialise the PDP generator.

        Args:
            num_loc: Number of customers (pickups plus deliveries; made even).
            min_loc: Lower coordinate bound.
            max_loc: Upper coordinate bound.
            loc_distribution: Location distribution.
            depot_type: Depot placement (``"random"``, ``"center"``, ``"corner"``).
            device: Device of the generated tensors.
            kwargs: Forwarded to :class:`RoutingGenerator` (``seed`` ...).
        """
        if num_loc % 2 != 0:
            num_loc += 1
        super().__init__(
            num_loc=num_loc,
            min_loc=min_loc,
            max_loc=max_loc,
            loc_distribution=loc_distribution,
            depot_type=depot_type,
            device=device,
            **kwargs,
        )

    def _generate(self, batch_size: tuple[int, ...]) -> TensorDict:
        """Draw a batch of PDP instances.

        Args:
            batch_size: Batch shape.

        Returns:
            TensorDict with ``locs`` ``[*B, num_loc, 2]``, ``depot`` ``[*B, 2]`` and ``capacity`` ``[*B]``.
        """
        td = super()._generate(batch_size)
        td["capacity"] = torch.full(tuple(td.batch_size), 1.0, device=self.device)
        return td


class PDP(BaseProblem):
    """Static evaluation of PDP tours (closed tour length)."""

    NAME = "pdp"

    @staticmethod
    def evaluate_tour(
        dataset: Mapping[str, Any],
        pi: torch.Tensor,
        dist_matrix: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        """Closed tour length of ``pi`` (depot at both ends).

        Args:
            dataset: Instance or reset state.
            pi: Tours ``[B, L]`` (depot padding allowed).
            dist_matrix: Optional distance matrix.
            kwargs: Unused.

        Returns:
            ``cost`` (= length), ``reward`` (= -length), ``length``, ``valid``, ``total`` tensors ``[B]``.
        """
        if pi.size(-1) <= 1:
            z = torch.zeros(pi.size(0), device=pi.device)
            return {"cost": z, "reward": z, "length": z, "valid": torch.ones_like(z, dtype=torch.bool), "total": z}
        length = PDP.get_tour_length(dataset, pi, dist_matrix)
        return {
            "cost": length,
            "reward": -length,
            "length": length,
            "valid": torch.ones_like(length, dtype=torch.bool),
            "total": length,
        }


@register_routing_env("pdp")
class PDPEnv(RoutingEnv):
    """PDP environment on the routing base (reward = -closed tour length)."""

    name: str = "pdp"
    node_dim: int = 3
    require_all_customers: bool = True
    problem = PDP

    def __init__(
        self,
        generator: PDPGenerator | None = None,
        generator_params: dict[str, Any] | None = None,
        device: str | torch.device = "cpu",
        **kwargs: Any,
    ) -> None:
        """Initialise the PDP environment.

        Args:
            generator: Instance generator (built from ``generator_params`` / ``kwargs`` when None).
            generator_params: Generator parameters (``num_loc``, ``seed``, ...).
            device: Device of the episode tensors.
            kwargs: Generator parameters when ``generator_params`` is None.
        """
        generator_params = generator_params or kwargs
        if generator is None:
            generator = PDPGenerator(**generator_params, device=device)
        super().__init__(
            generator=generator,
            generator_params=generator_params,
            resources=(),
            revenue=0.0,
            cost_weight=1.0,
            device=device,
            **kwargs,
        )

    def _reset_instance(self, tensordict: TensorDictBase) -> TensorDictBase:
        """Routing reset plus the pickup/delivery flags.

        Args:
            tensordict: Instance (or initial state, returned unchanged).

        Returns:
            The initial state.
        """
        if "visited" in tensordict:
            return tensordict
        tensordict = super()._reset_instance(tensordict)
        bs, device = tensordict.batch_size, tensordict.device
        num_loc = cast(torch.Tensor, tensordict["locs"]).shape[-2] - 1
        k = num_loc // 2
        tensordict["to_deliver"] = torch.cat(
            [
                torch.ones(*bs, k + 1, dtype=torch.bool, device=device),  # depot and pickups
                torch.zeros(*bs, num_loc - k, dtype=torch.bool, device=device),  # deliveries, locked
            ],
            dim=-1,
        )
        available = torch.ones(*bs, num_loc + 1, dtype=torch.bool, device=device)
        available[..., 0] = False
        tensordict["available"] = available
        return tensordict

    def _step_instance(self, tensordict: TensorDictBase) -> TensorDictBase:
        """Routing step; serving pickup ``i`` unlocks delivery ``i + N/2``.

        Args:
            tensordict: State copy with ``action``.

        Returns:
            The updated state.
        """
        tensordict = super()._step_instance(tensordict)
        action = as_batch_nodes(cast(torch.Tensor, tensordict["action"]))
        num_loc = cast(torch.Tensor, tensordict["locs"]).shape[-2] - 1
        k = num_loc // 2
        tensordict["available"] = cast(torch.Tensor, tensordict["available"]).scatter(-1, action.unsqueeze(-1), False)
        unlocked = (action + k) % (num_loc + 1)
        tensordict["to_deliver"] = cast(torch.Tensor, tensordict["to_deliver"]).scatter(
            -1, unlocked.unsqueeze(-1), True
        )
        return tensordict

    def _get_action_mask(self, tensordict: TensorDictBase) -> torch.Tensor:
        """Customers not served yet whose pickup (if any) is done; never the depot.

        Args:
            tensordict: State.

        Returns:
            Bool mask ``[B, N+1]``.
        """
        return cast(torch.Tensor, tensordict["available"]) & cast(torch.Tensor, tensordict["to_deliver"])

    def _check_done(self, tensordict: TensorDictBase) -> torch.Tensor:
        """Done once every customer is served.

        Args:
            tensordict: Next state.

        Returns:
            Bool tensor ``[B]``.
        """
        return ~cast(torch.Tensor, tensordict["available"])[..., 1:].any(dim=-1)

    def _check_solution(self, td: TensorDictBase, actions: torch.Tensor) -> torch.Tensor:
        """Elementary tours serving every customer, each delivery after its pickup.

        Args:
            td: Reset initial state.
            actions: Tours ``[B, L]`` (depot padding allowed).

        Returns:
            Bool tensor ``[B]``.
        """
        num_nodes = cast(torch.Tensor, td["locs"]).shape[-2]
        k = (num_nodes - 1) // 2
        steps = torch.arange(actions.size(1), device=actions.device).expand_as(actions)
        never = actions.size(1) + 1
        # position[b, node] = first step at which node is visited (``never`` if absent)
        position = torch.full((actions.size(0), num_nodes), never, dtype=torch.long, device=actions.device)
        position = position.scatter_reduce(1, actions, steps, reduce="amin")
        served = (position[:, 1:] < never).all(dim=-1)
        ordered = (position[:, 1 : k + 1] < position[:, k + 1 :]).all(dim=-1)
        return tours_are_elementary(actions) & served & ordered


def _pdp_objective(distance: Any, **kwargs: Any) -> float:
    """PDP objective (negative tour length).

    Args:
        distance: Tour length.
        kwargs: Unused.

    Returns:
        ``-distance``.
    """
    return -float(distance)


PDP_SPEC = PROBLEMS.register(
    ProblemSpec(
        name="pdp",
        objective=_pdp_objective,
        metrics=("cost", "reward", "length"),
        env_target=f"{__name__}:PDPEnv",
        expand_pool=False,
    )
)

__all__ = ["PDP", "PDP_SPEC", "PDPEnv", "PDPGenerator"]
