"""Hybrid two-stage policy: a learned choice of initial solver, then learned scheduling of local-search operators.

Adapted from WSmart-Route ``logic/src/models/core/hybrid_attention_model/hybrid_two_step_policy.py``. The instance is
encoded once by an attention encoder; then

1. **initialisation**: a router MLP on the mean node embedding picks one initial solver per instance (argmax when
   greedy, sampled otherwise) and that solver builds a closed tour ``[0, c_1, ..., c_n, 0]``;
2. **refinement**: for ``refine_steps`` steps, :class:`ImprovementStepDecoder` scores the operators, one is picked
   per instance (argmax / sampled) and applied to that instance's tour.

``log_likelihood`` is the sum of the log-probabilities of the *sampled operator choices* (zero under greedy
selection), so REINFORCE trains the operator scheduler and the encoder; the router's choice carries no
log-probability, as upstream. The reward is the environment reward of the final tour.

**Reduced port.** This is the policy's framework, not the full upstream model: with the default arguments the
router has a single output (``"random"``), so stage 1 is not a learned choice, only 3 of upstream's 22 operators are
available, and only TSP is supported. The full model needs a follow-up port of WSmart-Route
``logic/src/policies/vectorized/routing`` (the HGS / ALNS / neural-ACO tour solvers, the remaining operators and the
removed-node buffer); pass those as ``init_solvers`` / ``operators`` once ported.

Differences from upstream:

* Upstream's initial solvers (vectorised HGS, ALNS and a neural ACO policy) and 19 of its 22 operators are not
  ported (thousands of lines of classical metaheuristics outside this unit). The policy takes them as arguments:
  ``init_solvers`` maps a name to ``solver(td, env, dist, generator) -> tours [B, N + 1]`` and ``operators`` is a
  sequence of ``operator(tours, dist, **options) -> tours``. Defaults: the ``"random"`` solver (upstream's random
  permutation helper, which seeded its HGS and ALNS) and the ported 2-opt, relocate and swap operators.
  :func:`constructive_init_solver` wraps any constructive policy as a solver (the role of upstream's ACO branch).
* The router has one output per given solver (upstream: three).
* Upstream wrapped each operator call in ``try/except Exception`` and kept the old tour on any error; here errors
  propagate. The removed-node buffer of upstream's destroy operators is not kept (no destroy operator is ported).
* Tours are closed depot-to-depot sequences; the returned ``actions`` drop the leading depot so they replay in the
  routing environment. Only TSP is supported (the operators move single-tour nodes freely).

Attributes:
    random_init_solver: Random closed tours.
    constructive_init_solver: Wrap a constructive policy as an initial solver.
    actions_to_tours: Closed tours from routing actions.
    HybridTwoStagePolicy: The policy, registered as ``"nco_hybrid_two_stage"``.

Example:
    >>> policy = HybridTwoStagePolicy("tsp", embed_dim=16, hidden_dim=32, n_encode_layers=1, n_heads=2)
    >>> out = policy(env.reset(instances), env, strategy="sampling")
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping, Sequence
from typing import Any, cast

import torch
from tensordict import TensorDictBase
from torch import nn

from ....exceptions import ConfigurationError
from ....exceptions import EnvironmentError as DecodeError
from ...registry import register_model
from ..common.autoregressive import ConstructivePolicy
from ..subnets.embeddings import get_init_embedding
from ..subnets.encoders.common import MultiHeadAttentionEncoder
from .improvement_step_decoder import ImprovementStepDecoder
from .operators import DEFAULT_OPERATORS

InitSolver = Callable[[TensorDictBase, Any, torch.Tensor, torch.Generator], torch.Tensor]
Operator = Callable[..., torch.Tensor]

SUPPORTED_ENVS = ("tsp",)


def random_init_solver(
    td: TensorDictBase, env: Any, dist: torch.Tensor, generator: torch.Generator | None = None
) -> torch.Tensor:
    """Random closed tours ``[0, perm(1..n), 0]``.

    Args:
        td: Reset state ``[B]`` with ``locs`` ``[B, N + 1, 2]``.
        env: Unused.
        dist: Unused.
        generator: Torch generator.

    Returns:
        ``[B, N + 2]`` long.
    """
    locs = cast(torch.Tensor, td["locs"])
    batch, num_nodes = locs.shape[0], locs.shape[1]
    # Draw on the generator's own device (a CPU generator cannot fill a CUDA tensor), then move.
    draw_device = generator.device if generator is not None else locs.device
    keys = torch.rand(batch, num_nodes - 1, generator=generator, device=draw_device).to(locs.device)
    perm = keys.argsort(dim=-1) + 1
    depot = torch.zeros(batch, 1, dtype=torch.long, device=locs.device)
    return torch.cat([depot, perm, depot], dim=1)


def actions_to_tours(actions: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Closed tours from routing actions: the customers in visiting order between two depots.

    Args:
        actions: ``[B, L]`` visiting every customer once (depot entries and padding are dropped).
        num_nodes: Nodes including the depot.

    Returns:
        ``[B, num_nodes + 1]`` long.

    Raises:
        DecodeError: If some row does not visit exactly ``num_nodes - 1`` customers.
    """
    actions = actions.long()
    customers = actions != 0
    if bool((customers.sum(dim=1) != num_nodes - 1).any()):
        raise DecodeError("initial solver actions must visit every customer exactly once")
    order = (~customers).to(torch.int8).argsort(dim=1, stable=True)[:, : num_nodes - 1]
    visited = actions.gather(1, order)
    depot = torch.zeros(actions.size(0), 1, dtype=torch.long, device=actions.device)
    return torch.cat([depot, visited, depot], dim=1)


def constructive_init_solver(policy: nn.Module, strategy: str = "greedy") -> InitSolver:
    """Use a constructive policy as an initial solver (upstream used a neural ACO policy this way).

    Args:
        policy: Policy following the policy contract.
        strategy: Its decoding strategy.

    Returns:
        A solver ``(td, env, dist, generator) -> tours``.
    """

    def solve(
        td: TensorDictBase, env: Any, dist: torch.Tensor, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        out = policy(env.reset(td), env, strategy=strategy)
        return actions_to_tours(cast(torch.Tensor, out["actions"]), cast(torch.Tensor, td["locs"]).size(1))

    return solve


@register_model("nco_hybrid_two_stage")
class HybridTwoStagePolicy(ConstructivePolicy):
    """Learned initial-solver choice followed by learned local-search operator scheduling (TSP).

    Attributes:
        refine_steps: Operator applications per instance.
        init_embedding: Problem init embedding.
        init_router: Initial-solver classifier.
        init_solvers: Solvers by name (router output ``i`` is ``list(init_solvers)[i]``).
        operators: Local-search operators.
        improvement_decoder: Operator scheduler.
        operator_iterations: ``max_iterations`` passed to operators that accept it (upstream: 5).
    """

    def __init__(
        self,
        env_name: str = "tsp",
        embed_dim: int = 128,
        hidden_dim: int = 128,
        n_encode_layers: int = 3,
        n_heads: int = 8,
        refine_steps: int = 10,
        seed: int = 42,
        init_solvers: Mapping[str, InitSolver] | None = None,
        operators: Sequence[Operator] | None = None,
        operator_iterations: int = 5,
        **kwargs: Any,
    ) -> None:
        """Build the policy.

        Args:
            env_name: Problem name (``"tsp"``).
            embed_dim: Model dimension.
            hidden_dim: Encoder feed-forward width and MLP hidden dimension.
            n_encode_layers: Encoder layers.
            n_heads: Attention heads.
            refine_steps: Refinement steps.
            seed: Seed of the selection generator.
            init_solvers: Initial solvers by name (default ``{"random": random_init_solver}``).
            operators: Local-search operators (default: 2-opt, relocate, swap).
            operator_iterations: ``max_iterations`` given to operators that take it.
            kwargs: Passed to :class:`MultiHeadAttentionEncoder` (``dropout_rate``, ``norm_config``, ...).

        Raises:
            ConfigurationError: For an unsupported problem or empty solver/operator lists.
        """
        if env_name not in SUPPORTED_ENVS:
            raise ConfigurationError(f"HybridTwoStagePolicy supports {SUPPORTED_ENVS}, not {env_name!r}")
        solvers = dict(init_solvers) if init_solvers is not None else {"random": random_init_solver}
        ops = list(operators) if operators is not None else list(DEFAULT_OPERATORS)
        if not solvers or not ops:
            raise ConfigurationError("HybridTwoStagePolicy needs at least one initial solver and one operator")
        encoder = MultiHeadAttentionEncoder(
            n_heads=n_heads, embed_dim=embed_dim, n_layers=n_encode_layers, feed_forward_hidden=hidden_dim, **kwargs
        )
        super().__init__(encoder=encoder, decoder=None, env_name=env_name, embed_dim=embed_dim, seed=seed)
        self.refine_steps = refine_steps
        self.operator_iterations = operator_iterations
        self.init_embedding = get_init_embedding(env_name, embed_dim)
        self.init_solvers = solvers
        self.init_router = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, len(solvers))
        )
        self.operators = ops
        self.improvement_decoder = ImprovementStepDecoder(
            embed_dim=embed_dim, n_operators=len(ops), hidden_dim=hidden_dim
        )

    def _choose(self, logits: torch.Tensor, strategy: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Pick one option per row.

        Args:
            logits: ``[B, K]``.
            strategy: ``"greedy"`` (argmax, zero log-probability) or sampling.

        Returns:
            ``(choice [B], log_prob [B])``.
        """
        if strategy.endswith("greedy"):
            return logits.argmax(dim=-1), torch.zeros(logits.size(0), device=logits.device)
        probs = torch.softmax(logits, dim=-1)
        choice = torch.multinomial(probs.detach(), 1, generator=self.generator).squeeze(-1)
        log_p = torch.log(probs.gather(1, choice.unsqueeze(-1)) + 1e-10).squeeze(-1)
        return choice, log_p

    def _initialize_tours(
        self, td: TensorDictBase, strategy: str, embeddings: torch.Tensor, env: Any, dist: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Stage 1: choose a solver per instance and build the initial tours.

        Args:
            td: Reset state ``[B]``.
            strategy: Selection strategy.
            embeddings: Node embeddings ``[B, N + 1, E]``.
            env: Environment.
            dist: Distance matrices ``[B, N + 1, N + 1]``.

        Returns:
            ``(tours [B, N + 2], choice [B])``.
        """
        choice, _ = self._choose(self.init_router(embeddings.mean(dim=1)), strategy)
        batch, num_nodes = embeddings.size(0), embeddings.size(1)
        tours = torch.zeros(batch, num_nodes + 1, dtype=torch.long, device=embeddings.device)
        for idx, solver in enumerate(self.init_solvers.values()):
            rows = choice == idx
            if not bool(rows.any()):
                continue
            sub_tours = solver(cast(TensorDictBase, td[rows]), env, dist[rows], self.generator)
            if tuple(sub_tours.shape) != (int(rows.sum()), num_nodes + 1):
                raise DecodeError(
                    f"initial solver returned tours {tuple(sub_tours.shape)}, expected [*, {num_nodes + 1}]"
                )
            tours[rows] = sub_tours.long()
        return tours, choice

    def _operator_options(self, operator_fn: Operator, length: int) -> dict[str, Any]:
        """Keyword arguments an operator accepts (as upstream: ``max_iterations``, ``n_remove``) plus the generator.

        Args:
            operator_fn: Operator.
            length: Tour length.

        Returns:
            Options.
        """
        params = inspect.signature(operator_fn).parameters
        options: dict[str, Any] = {}
        if "max_iterations" in params:
            options["max_iterations"] = self.operator_iterations
        if "n_remove" in params:
            options["n_remove"] = int(length * 0.1) + 1
        if "generator" in params:
            options["generator"] = self.generator
        return options

    def _apply_operator_step(
        self, td: TensorDictBase, embeddings: torch.Tensor, tours: torch.Tensor, dist: torch.Tensor, strategy: str
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Stage 2 step: choose an operator per instance and apply it.

        Args:
            td: Reset state ``[B]``.
            embeddings: Node embeddings.
            tours: Current tours ``[B, L]``.
            dist: Distance matrices.
            strategy: Selection strategy.

        Returns:
            ``(tours, log_prob [B])``.

        Raises:
            DecodeError: If an operator changes the tour shape.
        """
        op_logits, _ = self.improvement_decoder(td, embeddings)
        op_idx, log_p = self._choose(op_logits, strategy)
        next_tours = tours.clone()
        for idx, operator_fn in enumerate(self.operators):
            rows = op_idx == idx
            if not bool(rows.any()):
                continue
            sub = tours[rows]
            new_sub = operator_fn(sub, dist[rows], **self._operator_options(operator_fn, sub.size(1)))
            if new_sub.shape != sub.shape:
                raise DecodeError(f"operator {getattr(operator_fn, '__name__', operator_fn)} changed the tour shape")
            next_tours[rows] = new_sub
        return next_tours, log_p

    def forward(
        self,
        td: TensorDictBase,
        env: Any = None,
        strategy: str = "greedy",
        num_starts: int = 1,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Encode, build initial tours, refine them.

        Args:
            td: Reset state ``[B]``.
            env: Routing environment.
            strategy: ``"greedy"`` or ``"sampling"`` for both stages.
            num_starts: Unused (one solution per instance).
            kwargs: Unused.

        Returns:
            ``reward`` ``[B]``, ``actions`` ``[B, N + 1]`` (closed tour without the leading depot),
            ``log_likelihood`` ``[B]``, ``init_choice`` ``[B]`` and ``tours`` ``[B, N + 2]``.

        Raises:
            ConfigurationError: Without an environment or encoder.
        """
        if env is None:
            raise ConfigurationError("HybridTwoStagePolicy.forward needs an environment")
        if self.encoder is None:
            raise ConfigurationError("HybridTwoStagePolicy has no encoder")
        embeddings = self.encoder(self.init_embedding(td))
        locs = cast(torch.Tensor, td["locs"])
        dist = torch.cdist(locs, locs)
        tours, init_choice = self._initialize_tours(td, strategy, embeddings, env, dist)
        log_likelihood = torch.zeros(td.batch_size[0], device=locs.device)
        for _ in range(self.refine_steps):
            tours, step_log_p = self._apply_operator_step(td, embeddings, tours, dist, strategy)
            log_likelihood = log_likelihood + step_log_p
        actions = tours[:, 1:]
        reward = cast(torch.Tensor, env.evaluate(td, actions)["reward"])
        return {
            "reward": reward,
            "actions": actions,
            "log_likelihood": log_likelihood,
            "init_choice": init_choice,
            "tours": tours,
        }


__all__ = [
    "HybridTwoStagePolicy",
    "actions_to_tours",
    "constructive_init_solver",
    "random_init_solver",
]
