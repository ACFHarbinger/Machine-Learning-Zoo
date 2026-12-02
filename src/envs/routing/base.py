"""Plain-torch base environment of the NCO routing problems.

Adapted from WSmart-Route ``logic/src/envs/base/base.py`` (``RL4COEnvBase``) and ``logic/src/envs/base/ops.py``
(``OpsMixin``). Upstream subclasses ``torchrl.envs.EnvBase``; torchrl is not a zoo dependency, so this port keeps
the same *call shape* in plain torch + tensordict:

* ``td = env.reset(instance_td)`` (or ``env.reset(batch_size=[B])`` to draw from the generator) returns the
  initial state with ``action_mask`` ``[B, N]``, ``i`` ``[B]``, ``done`` / ``terminated`` / ``truncated``
  ``[B, 1]``.
* ``env.step(td)`` reads ``td["action"]`` ``[B]`` and returns a shallow copy of ``td`` whose ``"next"`` entry is
  the next state (torchrl convention), so policy loops write ``td = env.step(td)["next"]``.
* ``env.get_reward(td, actions)`` returns the episode reward ``[B]`` (higher is better).

Differences from upstream, all at the interface level:

* No torchrl specs or batch-size spec syncing.
* ``done`` is absorbing: once an instance is done it stays done and its action mask only allows the depot
  (index 0), a move that adds no distance, prize or penalty. Upstream recomputed ``done`` from the current node
  every step, so in the orienteering env a finished instance could leave the depot again while the rest of the
  batch was still decoding.
* ``reset`` refuses a mid-episode state instead of silently keeping its tour.
* Added :meth:`check_solution`, :meth:`replay_actions`, :meth:`select_start_nodes` and :meth:`max_num_steps`.

Attributes:
    as_batch_nodes: Squeeze decoder node indices to ``[B]``.
    RoutingEnvBase: Abstract base environment.

Example:
    >>> env = get_env("tsp", num_loc=5)
    >>> td = env.reset(batch_size=[2])
    >>> td["action"] = td["action_mask"].float().argmax(-1)
    >>> td = env.step(td)["next"]
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, cast

import torch
from tensordict import TensorDict, TensorDictBase

from ...exceptions import EnvironmentError as RoutingEnvError
from .problem import BaseProblem, tours_are_elementary


def as_batch_nodes(index: torch.Tensor) -> torch.Tensor:
    """Squeeze decoder node indices to shape ``[B]`` for gather/scatter.

    Args:
        index: Node-index tensor of shape ``[]``, ``[B]`` or ``[B, 1]``.

    Returns:
        Long tensor ``[B]``.
    """
    if index.dim() > 1:
        index = index.squeeze(-1)
    if index.dim() == 0:
        index = index.unsqueeze(0)
    return index.long()


def _as_size(batch_size: int | torch.Size | list[int] | tuple[int, ...] | None) -> torch.Size:
    """Normalise a batch size argument to ``torch.Size``.

    Args:
        batch_size: ``None``, an int or a shape.

    Returns:
        The batch size (empty when ``None``).
    """
    if batch_size is None:
        return torch.Size([])
    if isinstance(batch_size, int):
        return torch.Size([batch_size])
    return torch.Size(batch_size)


class RoutingEnvBase(ABC):
    """Base environment of the combinatorial optimisation problems.

    Batches are one-dimensional (``td.batch_size == [B]``). Node 0 is the depot.

    Attributes:
        name: Unique environment name (also the registry key).
        node_dim: Number of raw node features (used by some embeddings).
        problem: Static evaluator class of the problem.
        generator: Instance generator used when ``reset`` gets no TensorDict.
        generator_params: Parameters the generator was built from.
        device: Device of the episode tensors.
        batch_size: Batch size of the last reset.
    """

    name: str = "base"
    node_dim: int = 2
    problem: type[BaseProblem] = BaseProblem

    def __init__(
        self,
        generator: Any | None = None,
        generator_params: dict[str, Any] | None = None,
        device: str | torch.device = "cpu",
        batch_size: int | torch.Size | list[int] | tuple[int, ...] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialise the base environment.

        Args:
            generator: Instance generator (a :class:`~src.envs.routing.generators.Generator`).
            generator_params: Parameters of the generator (kept for reference).
            device: Device to place tensors on.
            batch_size: Default batch size used by ``reset()`` without a TensorDict.
            kwargs: Extra keyword arguments (kept in ``self._kwargs``).
        """
        self.device = torch.device(device)
        self.generator = generator
        self.generator_params = dict(generator_params or {})
        self.batch_size = _as_size(batch_size)
        self._kwargs = kwargs

    @property
    def dim(self) -> int:
        """Alias of :attr:`node_dim`.

        Returns:
            Node feature dimension.
        """
        return self.node_dim

    def __repr__(self) -> str:
        """String representation.

        Returns:
            Class name, environment name and device.
        """
        return f"{self.__class__.__name__}(name={self.name}, device={self.device})"

    # ------------------------------------------------------------------ public API

    def set_seed(self, seed: int) -> int:
        """Seed the instance generator's private RNGs.

        Args:
            seed: Seed value.

        Returns:
            The seed.
        """
        if self.generator is not None and hasattr(self.generator, "manual_seed"):
            self.generator.manual_seed(seed)
        return seed

    def to(self, device: str | torch.device) -> RoutingEnvBase:
        """Move the environment (and its generator) to ``device`` in place.

        Args:
            device: Target device.

        Returns:
            ``self``.
        """
        self.device = torch.device(device)
        if self.generator is not None and hasattr(self.generator, "to"):
            self.generator = self.generator.to(self.device)
        return self

    def reset(
        self,
        td: TensorDictBase | None = None,
        batch_size: int | torch.Size | list[int] | tuple[int, ...] | None = None,
        **kwargs: Any,
    ) -> TensorDict:
        """Build the initial episode state.

        Args:
            td: Instance TensorDict (generator output), or ``None`` to draw from the generator. Passing an
                already reset initial state is allowed (it is re-initialised); a mid-episode state is not.
            batch_size: Batch size to draw when ``td`` is None (defaults to the env batch size, else 1).
            kwargs: ``tensordict=`` / ``td=`` aliases of ``td``.

        Returns:
            The initial state ``[B]``.
        """
        if td is None:
            td = kwargs.pop("tensordict", None)
            if td is None:
                td = kwargs.pop("td", None)
        return self._reset(td, batch_size=batch_size)

    def step(self, td: TensorDictBase) -> TensorDict:
        """Apply ``td["action"]`` and return ``td`` with the next state under ``"next"``.

        Args:
            td: Current state with ``action`` ``[B]`` (or ``[B, 1]``).

        Returns:
            A shallow copy of ``td`` holding ``"next"`` (the next state, with ``reward`` ``[B, 1]`` and
            ``done`` ``[B, 1]``).
        """
        td_next = self._step(td)
        out = cast(TensorDict, td.copy())
        out.set("next", td_next)
        return out

    def get_reward(self, td: TensorDictBase, actions: torch.Tensor | None = None) -> torch.Tensor:
        """Episode reward of the state reached (higher is better).

        Args:
            td: Final (or current) state.
            actions: Optional action sequence ``[B, L]``.

        Returns:
            Reward ``[B]``.
        """
        return self._get_reward(td, actions)

    def get_action_mask(self, td: TensorDictBase) -> torch.Tensor:
        """Feasible actions of a state (True = feasible), honouring absorbing ``done``.

        Args:
            td: Episode state.

        Returns:
            Bool mask ``[B, N]``.
        """
        mask = self._get_action_mask(td)
        done = td.get("done", None)
        if done is not None:
            mask = self._absorb(mask, cast(torch.Tensor, done).reshape(-1).bool())
        return mask

    def get_num_starts(self, td: TensorDictBase) -> int:
        """Number of distinct multi-start nodes (the customers).

        Args:
            td: Reset state.

        Returns:
            Number of customers.
        """
        return int(cast(torch.Tensor, td["locs"]).size(-2) - 1)

    def select_start_nodes(self, td: TensorDictBase, num_starts: int) -> torch.Tensor:
        """First actions for multi-start decoding, one per start, in ``repeat_interleave`` order.

        Start ``s`` of instance ``b`` is the ``(s mod k_b)``-th feasible customer of ``b`` (``k_b`` feasible
        customers in the initial mask), or the depot when no customer is feasible. Adapted from the multi-start
        node selection of WSmart-Route ``logic/src/pipeline/learning/core/pomo.py`` (which cycles over customers)
        with the initial mask applied so a forced start is always feasible.

        Args:
            td: Reset state ``[B]``.
            num_starts: Starts per instance.

        Returns:
            Long tensor ``[B * num_starts]``.
        """
        mask = cast(torch.Tensor, td["action_mask"])
        feasible = mask[:, 1:]
        count = feasible.sum(dim=-1)
        order = feasible.float().argsort(dim=-1, descending=True, stable=True)
        starts = torch.arange(num_starts, device=mask.device).unsqueeze(0)
        pick = starts % count.clamp(min=1).unsqueeze(-1)
        nodes = order.gather(1, pick) + 1
        nodes = torch.where(count.unsqueeze(-1) > 0, nodes, torch.zeros_like(nodes))
        return nodes.reshape(-1)

    def max_num_steps(self, td: TensorDictBase) -> int:
        """Upper bound on the decoding steps of one episode (a guard for policy loops).

        Args:
            td: Reset state.

        Returns:
            ``2 * num_nodes + 1`` (every customer plus a depot return after each, and slack).
        """
        return 2 * int(cast(torch.Tensor, td["locs"]).size(-2)) + 1

    def replay_actions(self, td: TensorDictBase, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor]:
        """Replay an action sequence from the initial state.

        Args:
            td: Instance or reset initial state ``[B]``.
            actions: Node sequence ``[B, L]``.

        Returns:
            The final state and a bool tensor ``[B]``: whether every action was feasible when taken.
        """
        state = self.reset(td)
        num_nodes = cast(torch.Tensor, state["action_mask"]).size(-1)
        actions = actions.long()
        feasible = torch.ones(state.batch_size[0], dtype=torch.bool, device=state.device)
        for t in range(actions.size(1)):
            action = actions[:, t]
            in_range = (action >= 0) & (action < num_nodes)
            safe = action.clamp(0, num_nodes - 1)
            allowed = cast(torch.Tensor, state["action_mask"]).gather(1, safe.unsqueeze(-1)).squeeze(-1)
            feasible = feasible & in_range & allowed
            state["action"] = safe
            state = cast(TensorDict, self.step(state)["next"])
        return state, feasible

    def check_solution(self, td: TensorDictBase, actions: torch.Tensor) -> torch.Tensor:
        """Whether ``actions`` is a complete feasible solution of each instance.

        A solution is valid when every action was allowed by the action mask when it was taken, the episode
        is done at the end, and the problem-specific static checks of :meth:`_check_solution` hold (each
        customer visited at most once, plus capacity, length budget or prize requirement). Trailing depot
        padding after the end is allowed.

        Args:
            td: Instance or reset initial state ``[B]``.
            actions: Node sequence ``[B, L]``.

        Returns:
            Bool tensor ``[B]``.
        """
        initial = self.reset(td)
        final, feasible = self.replay_actions(initial, actions)
        done = cast(torch.Tensor, final["done"]).reshape(-1).bool()
        return feasible & done & self._check_solution(initial, actions.long())

    def evaluate(self, td: TensorDictBase, actions: torch.Tensor) -> dict[str, torch.Tensor]:
        """Problem-level evaluation of finished solutions (cost: lower is better).

        Args:
            td: Instance or reset initial state ``[B]``.
            actions: Node sequence ``[B, L]``.

        Returns:
            The problem's ``evaluate_tour`` outputs (``cost``, ``reward``, ``length``, ...), with ``valid``
            replaced by :meth:`check_solution`.
        """
        initial = self.reset(td)
        out = dict(self.problem.evaluate_tour(initial, actions.long()))
        out["valid"] = self.check_solution(initial, actions)
        return out

    def render(self, td: TensorDictBase, **kwargs: Any) -> Any:
        """Render a state (not implemented for the routing problems).

        Args:
            td: State.
            kwargs: Rendering options.

        Raises:
            NotImplementedError: Always.
        """
        raise NotImplementedError(f"Rendering not implemented for {self.name}")

    # ------------------------------------------------------------------ transition machinery

    @staticmethod
    def _absorb(mask: torch.Tensor, done: torch.Tensor) -> torch.Tensor:
        """Restrict finished instances to the depot.

        Args:
            mask: Action mask ``[B, N]``.
            done: Done flags ``[B]``.

        Returns:
            The mask with done rows depot-only.
        """
        if not bool(done.any()):
            return mask
        mask = mask.clone()
        mask[done] = False
        mask[done, 0] = True
        return mask

    def _reset(
        self,
        td: TensorDictBase | None = None,
        batch_size: int | torch.Size | list[int] | tuple[int, ...] | None = None,
    ) -> TensorDict:
        """Initialise the episode state from an instance.

        Args:
            td: Instance TensorDict or None.
            batch_size: Batch size to draw when ``td`` is None.

        Returns:
            Initial state.

        Raises:
            RoutingEnvError: If there is neither a TensorDict nor a generator, or ``td`` is mid-episode.
        """
        if td is None:
            if self.generator is None:
                raise RoutingEnvError("Either provide a TensorDict or set a generator for the environment")
            size = _as_size(batch_size) if batch_size is not None else self.batch_size
            if len(size) == 0:
                size = torch.Size([1])
            td = self.generator(list(size))
        else:
            step = td.get("i", None)
            if step is not None and bool((cast(torch.Tensor, step) > 0).any()):
                raise RoutingEnvError(
                    "reset() received a mid-episode state; pass the generator output or the initial state"
                )
            td = td.clone()
            for key in ("next", "action", "reward"):
                if key in td:
                    del td[key]
        assert td is not None
        td = td.to(self.device)
        self.batch_size = td.batch_size
        td = self._reset_instance(td)
        batch = td.batch_size
        td["action_mask"] = self._get_action_mask(td)
        td["i"] = torch.zeros(batch, dtype=torch.long, device=self.device)
        td["done"] = torch.zeros((*batch, 1), dtype=torch.bool, device=self.device)
        td["terminated"] = torch.zeros((*batch, 1), dtype=torch.bool, device=self.device)
        td["truncated"] = torch.zeros((*batch, 1), dtype=torch.bool, device=self.device)
        return cast(TensorDict, td)

    def _step(self, tensordict: TensorDictBase) -> TensorDict:
        """Compute the next state of ``tensordict``.

        Args:
            tensordict: Current state with ``action``.

        Returns:
            Next state with ``reward`` and ``done`` ``[B, 1]``.
        """
        td_next = tensordict.copy()
        for key in ("next", "reward", "done"):
            if key in td_next:
                del td_next[key]
        prev_done = cast(torch.Tensor | None, tensordict.get("done", None))

        td_next = self._step_instance(td_next)
        batch = td_next.batch_size
        td_next["i"] = cast(torch.Tensor, tensordict["i"]) + 1
        td_next["action_mask"] = self._get_action_mask(td_next)
        done = self._check_done(td_next).reshape(batch)
        if prev_done is not None:
            done = done | prev_done.reshape(batch).bool()
        td_next["action_mask"] = self._absorb(cast(torch.Tensor, td_next["action_mask"]), done)

        td_next["done"] = done.unsqueeze(-1)
        td_next["terminated"] = done.unsqueeze(-1).clone()
        td_next["truncated"] = torch.zeros_like(td_next["done"])

        reward = self._get_reward(td_next, cast(torch.Tensor | None, tensordict.get("action", None)))
        td_next["reward"] = reward.reshape((*batch, 1))
        return cast(TensorDict, td_next)

    def _step_instance(self, tensordict: TensorDictBase) -> TensorDictBase:
        """Generic node-visiting transition: distance, visited flags, current node and tour.

        Args:
            tensordict: State copy with ``action``.

        Returns:
            The updated state.
        """
        action = as_batch_nodes(cast(torch.Tensor, tensordict["action"]))
        current = as_batch_nodes(cast(torch.Tensor, tensordict.get("current_node", torch.zeros_like(action))))
        locs = cast(torch.Tensor, tensordict["locs"])
        current_loc = locs.gather(1, current[:, None, None].expand(-1, -1, 2)).squeeze(1)
        next_loc = locs.gather(1, action[:, None, None].expand(-1, -1, 2)).squeeze(1)
        dm = cast(torch.Tensor | None, tensordict.get("dm", None))
        if dm is not None:
            distance = dm[torch.arange(locs.size(0), device=locs.device), current, action]
        else:
            distance = torch.norm(next_loc - current_loc, dim=-1)
        tensordict["tour_length"] = (
            cast(torch.Tensor, tensordict.get("tour_length", torch.zeros_like(distance))) + distance
        )
        tensordict["visited"] = cast(torch.Tensor, tensordict["visited"]).scatter(1, action.unsqueeze(-1), True)
        tensordict["current_node"] = action.unsqueeze(-1)
        if "tour" not in tensordict:
            tensordict["tour"] = action.unsqueeze(-1)
        else:
            tensordict["tour"] = torch.cat([cast(torch.Tensor, tensordict["tour"]), action.unsqueeze(-1)], dim=-1)
        return tensordict

    def _check_done(self, tensordict: TensorDictBase) -> torch.Tensor:
        """Default termination: back at the depot after at least one step.

        Args:
            tensordict: Next state.

        Returns:
            Bool tensor ``[B]``.
        """
        current = as_batch_nodes(cast(torch.Tensor, tensordict["current_node"]))
        step = cast(torch.Tensor, tensordict["i"]).reshape(-1)
        return (current == 0) & (step > 0)

    def _check_solution(self, td: TensorDictBase, actions: torch.Tensor) -> torch.Tensor:
        """Problem-specific static validity of a solution (default: no customer visited twice).

        Args:
            td: Reset initial state.
            actions: Node sequence ``[B, L]``.

        Returns:
            Bool tensor ``[B]``.
        """
        return tours_are_elementary(actions)

    @abstractmethod
    def _reset_instance(self, tensordict: TensorDictBase) -> TensorDictBase:
        """Problem-specific initialisation of the episode fields.

        Args:
            tensordict: Instance copy on the env device.

        Returns:
            The initialised state.
        """

    @abstractmethod
    def _get_reward(self, tensordict: TensorDictBase, actions: torch.Tensor | None = None) -> torch.Tensor:
        """Reward of a state.

        Args:
            tensordict: State.
            actions: Optional actions (one step ``[B]`` or a sequence ``[B, L]``).

        Returns:
            Reward ``[B]``.
        """

    @abstractmethod
    def _get_action_mask(self, tensordict: TensorDictBase) -> torch.Tensor:
        """Feasible actions of a state (True = feasible).

        Args:
            tensordict: State.

        Returns:
            Bool mask ``[B, N]``.
        """


__all__ = ["RoutingEnvBase", "as_batch_nodes"]
