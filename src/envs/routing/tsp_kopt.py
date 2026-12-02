"""TSP improvement environment (k-opt local search over a complete tour).

Adapted from WSmart-Route ``logic/src/envs/tsp_kopt.py``. The state holds a complete tour ``solution``
``[B, N+1]`` (node 0 is the depot, the tour starts there) and every step edits it. The environment executes the
2-opt move of an action ``[B, 2]``: the two entries are node ids (default) or tour positions (when
``td["action_is_position"]`` is True), and the sub-path between them is reversed. Models whose moves are not
2-opt pairs (N2S request reinsertion, NeuOpt basis-move sequences) execute their own move and hand the new tour
to :meth:`TSPkoptEnv.commit_solution`, as upstream they wrote ``td["solution"]`` directly.

Instance keys: ``locs`` ``[B, N, 2]`` (customers only, as upstream; the depot is **not** prepended at reset)
and ``depot`` ``[B, 2]``. State keys after reset: ``solution`` ``[B, N+1]``, ``action_mask`` ``[B, N+1]`` (all
True), ``i``, ``done``, plus ``max_steps`` when the instance carries it (``done`` becomes True at
``i >= max_steps``; without it an episode never ends on its own and the policy's step budget stops it).

Differences from upstream, at the interface level:

* The initial tour is drawn from the environment's private seeded generator (``solution_seed``). Upstream made a
  fresh ``torch.Generator`` (default seed) on every call, so every reset of the same batch size drew the same
  tours. Training resets here draw new tours; evaluation (:func:`src.pipeline.nco.ppo.evaluate_improvement_policy`)
  attaches tours from a freshly seeded generator via :meth:`TSPkoptEnv.with_initial_solutions`, so validation on
  fixed data starts from the same tours on every call, as upstream's did.
* ``reset`` keeps a ``solution`` already present in the instance (validated as a permutation). Upstream always
  replaced it; keeping it lets a trainer replay a rollout from the same starting tour (PPO re-evaluation) and lets
  callers start from their own tour.
* Errors raise :class:`src.exceptions.EnvironmentError` instead of ``ValueError``.
* Added :meth:`commit_solution`, :meth:`full_locs`, and :meth:`check_solution` / :meth:`evaluate` /
  :meth:`replay_actions` for tours and 2-opt move sequences (the base versions replay constructive node visits).

Attributes:
    TSPkoptGenerator: Same instances as the ``tsp`` generator.
    TSPkoptEnv: The improvement environment (reward = -tour length of ``solution``).
    tour_is_permutation: Whether each tour visits every node exactly once.

Example:
    >>> env = TSPkoptEnv(num_loc=10, seed=0)
    >>> td = env.reset(batch_size=[4])
    >>> td["action"] = torch.tensor([[1, 5]] * 4)
    >>> td = env.step(td)["next"]
    >>> env.check_solution(td, td["solution"]).all()
    tensor(True)
"""

from __future__ import annotations

from typing import Any, cast

import torch
from tensordict import TensorDict, TensorDictBase

from ...exceptions import EnvironmentError as RoutingEnvError
from .improvement import ImprovementEnvBase
from .registry import register_routing_env, register_routing_generator
from .tsp import TSP, TSPGenerator


@register_routing_generator("tsp_kopt")
class TSPkoptGenerator(TSPGenerator):
    """Generator of the k-opt TSP instances (identical to the ``tsp`` generator)."""


def tour_is_permutation(solution: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Whether each row of ``solution`` is a permutation of ``0..num_nodes-1``.

    Args:
        solution: Tours ``[B, L]``.
        num_nodes: Node count including the depot.

    Returns:
        Bool tensor ``[B]``.
    """
    if solution.dim() != 2 or solution.size(1) != num_nodes:
        return torch.zeros(solution.size(0) if solution.dim() > 0 else 1, dtype=torch.bool, device=solution.device)
    if solution.is_floating_point() or solution.is_complex() or solution.dtype == torch.bool:
        return torch.zeros(solution.size(0), dtype=torch.bool, device=solution.device)
    expected = torch.arange(num_nodes, device=solution.device).unsqueeze(0)
    return (solution.sort(dim=1).values == expected).all(dim=1)


@register_routing_env("tsp_kopt")
class TSPkoptEnv(ImprovementEnvBase):
    """TSP environment of the improvement (k-opt) methods.

    Attributes:
        solution_generator: Private generator of the random initial tours.
    """

    name: str = "tsp_kopt"
    node_dim: int = 2
    problem = TSP

    def __init__(
        self,
        generator: TSPGenerator | None = None,
        generator_params: dict[str, Any] | None = None,
        device: str | torch.device = "cpu",
        solution_seed: int = 0,
        **kwargs: Any,
    ) -> None:
        """Initialise the environment.

        Args:
            generator: Instance generator (built from ``generator_params`` / ``kwargs`` when None).
            generator_params: Generator parameters (``num_loc``, ``seed``, ...).
            device: Device of the episode tensors.
            solution_seed: Seed of the random initial tours.
            kwargs: Generator parameters when ``generator_params`` is None.
        """
        generator_params = generator_params or kwargs
        if generator is None:
            generator = TSPkoptGenerator(**generator_params, device=device)
        super().__init__(generator=generator, generator_params=generator_params, device=device, **kwargs)
        self.solution_seed = solution_seed
        self.solution_generator = torch.Generator(device=self.device).manual_seed(solution_seed)

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def full_locs(td: TensorDictBase) -> torch.Tensor:
        """Coordinates with the depot at index 0.

        Args:
            td: Instance or state (``depot`` ``[B, 2]``, customer-only ``locs`` ``[B, N, 2]``).

        Returns:
            ``[B, N+1, 2]``.
        """
        depot = cast(torch.Tensor, td["depot"])
        depot = depot.unsqueeze(1) if depot.dim() == 2 else depot
        return torch.cat([depot, cast(torch.Tensor, td["locs"])], dim=1)

    @staticmethod
    def num_nodes(td: TensorDictBase) -> int:
        """Node count including the depot.

        Args:
            td: Instance or state.

        Returns:
            ``N + 1``.
        """
        return int(cast(torch.Tensor, td["locs"]).size(-2)) + 1

    @staticmethod
    def tour_length(locs: torch.Tensor, solution: torch.Tensor) -> torch.Tensor:
        """Closed length of tours (upstream ``_get_reward`` formula).

        Args:
            locs: Coordinates with the depot ``[B, N+1, 2]``.
            solution: Tours ``[B, N+1]``.

        Returns:
            Lengths ``[B]``.
        """
        d = locs.gather(1, solution.long().unsqueeze(-1).expand(-1, -1, 2))
        return (d[:, 1:] - d[:, :-1]).norm(p=2, dim=-1).sum(1) + (d[:, -1] - d[:, 0]).norm(p=2, dim=-1)

    def get_num_starts(self, td: TensorDictBase) -> int:
        """Number of customers (``locs`` is customer-only here).

        Args:
            td: State.

        Returns:
            ``N``.
        """
        return int(cast(torch.Tensor, td["locs"]).size(-2))

    def max_num_steps(self, td: TensorDictBase) -> int:
        """Step budget of an episode: ``max_steps`` when the state carries it, else 10 (the policies' default).

        Args:
            td: State.

        Returns:
            Steps.
        """
        steps = td.get("max_steps", None)
        return int(cast(torch.Tensor, steps).reshape(-1)[0]) if steps is not None else 10

    # ------------------------------------------------------------------ reset

    def _reset_instance(self, tensordict: TensorDictBase) -> TensorDictBase:
        """Keep a valid given ``solution``, otherwise draw a random initial tour.

        Args:
            tensordict: Instance copy.

        Returns:
            The state with ``solution``.

        Raises:
            RoutingEnvError: If a given ``solution`` is not a permutation of the nodes.
        """
        given = tensordict.get("solution", None)
        if given is None:
            return super()._reset_instance(tensordict)
        solution = cast(torch.Tensor, given)
        if not bool(tour_is_permutation(solution, self.num_nodes(tensordict)).all()):
            raise RoutingEnvError("tsp_kopt: the given solution must be a permutation of all nodes [B, N+1]")
        tensordict["solution"] = solution.long()
        return tensordict

    def _get_initial_solution(self, td: TensorDict, generator: torch.Generator | None = None) -> torch.Tensor:
        """Random tour starting at the depot: ``[0, perm(1..N)]``.

        Args:
            td: Instance.
            generator: Random generator (default: :attr:`solution_generator`).

        Returns:
            Tours ``[B, N+1]``.
        """
        if generator is None:
            generator = self.solution_generator
        bs = td.batch_size[0]
        num_customers = self.num_nodes(td) - 1
        tour = torch.stack(
            [torch.randperm(num_customers, generator=generator, device=generator.device) + 1 for _ in range(bs)]
        ).to(self.device)
        depot = torch.zeros(bs, 1, dtype=torch.long, device=self.device)
        return torch.cat([depot, tour], dim=1)

    def with_initial_solutions(self, td: TensorDictBase, generator: torch.Generator) -> TensorDictBase:
        """Copy of ``td`` carrying random initial tours drawn from ``generator`` (``reset`` keeps them).

        Evaluation uses this with a freshly seeded generator, so that every call on the same data starts from
        the same tours (as upstream's fixed-seed generator did) while training resets keep drawing new ones.

        Args:
            td: Instances without ``solution``.
            generator: Random generator of the tours.

        Returns:
            A shallow copy of ``td`` with ``solution`` ``[B, N+1]``.
        """
        out = td.clone(recurse=False)
        out["solution"] = self._get_initial_solution(cast(TensorDict, td), generator=generator).to(td.device)
        return out

    # ------------------------------------------------------------------ transition

    def _get_action_mask(self, tensordict: TensorDictBase) -> torch.Tensor:
        """Every node is a valid move endpoint.

        Args:
            tensordict: State.

        Returns:
            All-True mask ``[B, N+1]``.
        """
        return torch.ones(*tensordict.batch_size, self.num_nodes(tensordict), dtype=torch.bool, device=self.device)

    def _step_instance(self, tensordict: TensorDictBase) -> TensorDictBase:
        """Apply the 2-opt move ``action`` ``[B, 2]`` to ``solution``.

        The two entries are node ids (resolved to their positions in the current tour) or, with
        ``action_is_position``, tour positions; the slice ``[min + 1, max]`` of the tour is reversed.

        Args:
            tensordict: State copy with ``action``.

        Returns:
            The state with the new ``solution``.

        Raises:
            RoutingEnvError: For a malformed action, unknown node ids or out-of-range positions.
        """
        action = cast(torch.Tensor, tensordict["action"])
        solution = cast(torch.Tensor, tensordict["solution"])
        if action.ndim != 2 or action.shape != (solution.size(0), 2):
            raise RoutingEnvError(
                "TSPkoptEnv supports exactly two action columns; basis sequences require a separate executor"
            )
        if action.is_floating_point() or action.is_complex() or action.dtype == torch.bool:
            raise RoutingEnvError("2-opt actions must contain integer node IDs or positions")
        is_pos_val = tensordict.get("action_is_position", None)
        if isinstance(is_pos_val, torch.Tensor):
            modes = is_pos_val.reshape(-1)
            if modes.numel() not in (1, solution.size(0)):
                raise RoutingEnvError("action_is_position must be scalar or contain one flag per instance")
            mode_list = [bool(m) for m in modes.expand(solution.size(0)).tolist()]
        else:
            mode_list = [bool(is_pos_val)] * solution.size(0)

        new_solution = solution.clone()
        for b in range(solution.size(0)):
            sol_b = solution[b]
            val_i, val_j = int(action[b, 0]), int(action[b, 1])
            if mode_list[b]:
                if not (0 <= val_i < sol_b.numel() and 0 <= val_j < sol_b.numel()):
                    raise RoutingEnvError("2-opt action positions are outside the tour")
                idx_i, idx_j = min(val_i, val_j), max(val_i, val_j)
            else:
                pos_i_match = (sol_b == val_i).nonzero(as_tuple=True)[0]
                pos_j_match = (sol_b == val_j).nonzero(as_tuple=True)[0]
                if len(pos_i_match) == 0 or len(pos_j_match) == 0:
                    raise RoutingEnvError("2-opt action node IDs must be present in the tour")
                pos_i, pos_j = int(pos_i_match[0]), int(pos_j_match[0])
                idx_i, idx_j = min(pos_i, pos_j), max(pos_i, pos_j)
            if idx_i < idx_j:
                new_solution[b, idx_i + 1 : idx_j + 1] = solution[b, idx_i + 1 : idx_j + 1].flip(0)
        tensordict["solution"] = new_solution
        return tensordict

    def commit_solution(
        self, td: TensorDictBase, solution: torch.Tensor, action: torch.Tensor | None = None
    ) -> TensorDict:
        """Next state after a move executed outside the environment (N2S / NeuOpt executors).

        Same bookkeeping as :meth:`step` (``i + 1``, absorbing ``done``, ``reward`` ``[B, 1]``), with the new tour
        supplied by the caller instead of a 2-opt action.

        Args:
            td: Current state.
            solution: New tours ``[B, N+1]``.
            action: Move that produced them (stored under ``action``).

        Returns:
            The next state (``td`` is not modified).
        """
        nxt = td.copy()
        for key in ("next", "reward", "done"):
            if key in nxt:
                del nxt[key]
        batch = nxt.batch_size
        nxt["solution"] = solution
        if action is not None:
            nxt["action"] = action
        nxt["i"] = cast(torch.Tensor, td["i"]) + 1
        done = self._check_done(nxt).reshape(batch)
        prev_done = td.get("done", None)
        if prev_done is not None:
            done = done | cast(torch.Tensor, prev_done).reshape(batch).bool()
        nxt["action_mask"] = self._absorb(self._get_action_mask(nxt), done)
        nxt["done"] = done.unsqueeze(-1)
        nxt["terminated"] = done.unsqueeze(-1).clone()
        nxt["truncated"] = torch.zeros_like(cast(torch.Tensor, nxt["done"]))
        nxt["reward"] = self._get_reward(nxt).reshape((*batch, 1))
        return cast(TensorDict, nxt)

    def _get_reward(self, tensordict: TensorDictBase, actions: torch.Tensor | None = None) -> torch.Tensor:
        """Negative closed length of the current tour.

        Args:
            tensordict: State.
            actions: Unused.

        Returns:
            Reward ``[B]``.
        """
        return -self.tour_length(self.full_locs(tensordict), cast(torch.Tensor, tensordict["solution"]))

    def _get_initial_reward(self, td: TensorDictBase) -> torch.Tensor:
        """Reward of the initial tour.

        Args:
            td: Reset state.

        Returns:
            Reward ``[B]``.
        """
        return self._get_reward(td)

    def _check_done(self, tensordict: TensorDictBase) -> torch.Tensor:
        """Done once ``i >= max_steps`` when the state carries ``max_steps``; never otherwise.

        Args:
            tensordict: Next state.

        Returns:
            Bool tensor ``[B]``.
        """
        if "max_steps" in tensordict:
            steps = cast(torch.Tensor, tensordict["max_steps"]).reshape(-1)
            return cast(torch.Tensor, tensordict["i"]).reshape(-1) >= steps
        return torch.zeros(tensordict.batch_size, dtype=torch.bool, device=self.device)

    # ------------------------------------------------------------------ checks

    def replay_actions(self, td: TensorDictBase, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor]:
        """Replay 2-opt moves ``[B, T, 2]`` (node ids) from the reset state.

        Args:
            td: Instance or reset state (its ``solution`` is the starting tour when present).
            actions: Moves ``[B, T, 2]``.

        Returns:
            The final state and ``[B]`` flags: every move named nodes of the instance.
        """
        state = self.reset(td)
        n = self.num_nodes(state)
        actions = actions.long()
        feasible = ((actions >= 0) & (actions < n)).reshape(actions.size(0), -1).all(dim=1)
        safe = actions.clamp(0, n - 1)
        for t in range(safe.size(1)):
            state["action"] = safe[:, t]
            state = cast(TensorDict, self.step(state)["next"])
        return state, feasible

    def check_solution(self, td: TensorDictBase, actions: torch.Tensor) -> torch.Tensor:
        """Validity of complete tours ``[B, N+1]``, or of 2-opt move sequences ``[B, T, 2]``.

        Args:
            td: Instance or state.
            actions: Final tours ``[B, N+1]`` (each must visit every node once), or moves ``[B, T, 2]`` replayed
                from the reset state.

        Returns:
            Bool tensor ``[B]``.
        """
        n = self.num_nodes(td)
        if actions.dim() == 3:
            final, feasible = self.replay_actions(td, actions)
            return feasible & tour_is_permutation(cast(torch.Tensor, final["solution"]), n)
        return tour_is_permutation(actions, n)

    def evaluate(self, td: TensorDictBase, actions: torch.Tensor) -> dict[str, torch.Tensor]:
        """Cost of complete tours ``[B, N+1]`` (or of the tours reached by 2-opt moves ``[B, T, 2]``).

        Args:
            td: Instance or state.
            actions: Final tours or moves (see :meth:`check_solution`).

        Returns:
            ``cost`` (= length), ``reward`` (= -length), ``length``, ``valid`` ``[B]``.
        """
        solution = actions
        if actions.dim() == 3:
            final, _ = self.replay_actions(td, actions)
            solution = cast(torch.Tensor, final["solution"])
        valid = self.check_solution(td, actions)
        n = self.num_nodes(td)
        safe = solution.long().clamp(0, n - 1)
        length = self.tour_length(self.full_locs(td), safe)
        return {"cost": length, "reward": -length, "length": length, "valid": valid}


__all__ = ["TSPkoptEnv", "TSPkoptGenerator", "tour_is_permutation"]
