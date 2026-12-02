"""GLOP policy: a non-autoregressive global partition, then a local solver per route.

From "GLOP: Learning Global Partition and Local Construction for Solving Large-scale Routing Problems in
Real-time" (2023, arXiv:2312.08224). Adapted from WSmart-Route ``logic/src/models/core/glop/policy.py`` and
``model.py``. The two stages are upstream's:

1. **Global partition.** A heatmap policy decodes ``n_samples`` solutions per instance on the problem's own
   environment (``multistart_sampling`` in training, ``multistart_greedy`` otherwise), so the routes respect the
   constraints (CVRP capacities).
2. **Local construction.** Every route becomes a subproblem (see :mod:`.adapters`), solved by ``subprob_solver``
   (upstream's greedy nearest-neighbour, or any callable ``coords [n, 2] -> order [n]``) without gradients; the
   reward is the environment reward of the improved solution, detached.

Repairs (upstream could not run: it passed no encoder, so the partition stage returned no actions):

* The partition model is :class:`~src.models.nco.nargnn.NARGNNPolicy` (NAR-GNN encoder + heatmap decoder), the
  NAR encoder of upstream's NAR factory; GLOP therefore takes the NAR-GNN constructor options.
* The adapters group customers by route and write each route back in place (see :mod:`.adapters`).
* Rows stay in the zoo multistart order (``b * S + s``) throughout, so no transposes are needed; ``select_best``
  picks the best sample per instance *after* local construction; the reward comes from replaying the final
  actions in the environment (the zoo ``get_reward`` reads the final state).
* A non-multistart strategy with ``num_starts == 1`` decodes one partition per instance (the policy contract's
  ``B`` rows, used by ``REINFORCE.validate``); ``multistart_*`` uses ``num_starts`` or ``n_samples``.

Training: upstream's ``GLOP`` loss is REINFORCE with the per-instance mean over the ``n_samples`` as baseline,
i.e. ``REINFORCE(env, policy, baseline="pomo", num_starts=policy.n_samples)``.

Attributes:
    GLOPPolicy: Registered as ``"nco_glop"`` (``tsp``, ``cvrp``).

Example:
    >>> policy = GLOPPolicy(env_name="cvrp", n_samples=4, embed_dim=16, num_layers_graph_encoder=2)
    >>> out = policy(env.reset(instances), env, strategy="multistart_sampling")
    >>> out["actions"].shape[0]  # B * 4
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

import torch
from tensordict import TensorDict, TensorDictBase

from ....exceptions import ConfigurationError
from ...registry import register_model
from ..common.decoding import batchify
from ..nargnn.policy import NARGNNPolicy
from .adapters import get_adapter

SubProblemSolverType = Callable[[torch.Tensor], torch.Tensor]

#: Environments with a route adapter.
SUPPORTED_ENVS = ("tsp", "cvrp")


def greedy_tsp_solver(coords: torch.Tensor) -> torch.Tensor:
    """Nearest-neighbour tour from local node 0 (upstream's local solver).

    Args:
        coords: ``[n, 2]``.

    Returns:
        Visiting order ``[n]`` starting with 0.
    """
    n = coords.size(0)
    if n <= 1:
        return torch.arange(n, device=coords.device)
    visited = torch.zeros(n, dtype=torch.bool, device=coords.device)
    tour = [0]
    visited[0] = True
    for _ in range(n - 1):
        current = tour[-1]
        dists = torch.cdist(coords[current : current + 1], coords).squeeze(0)
        dists[visited] = float("inf")
        nearest = int(dists.argmin().item())
        tour.append(nearest)
        visited[nearest] = True
    return torch.tensor(tour, device=coords.device)


@register_model("nco_glop")
class GLOPPolicy(NARGNNPolicy):
    """NAR-GNN partition + per-route local solver.

    Attributes:
        n_samples: Partitions per instance.
        temperature: Softmax temperature of the partition decoding.
        subprob_solver: ``"greedy"`` / ``"nearest"`` or a callable.
        subprob_batch_size: Subproblems per adapter batch.
        adapter_class: Route adapter of the environment.
    """

    def __init__(
        self,
        env_name: str = "cvrp",
        n_samples: int = 10,
        temperature: float = 1.0,
        embed_dim: int = 64,
        subprob_solver: SubProblemSolverType | str = "greedy",
        subprob_batch_size: int = 2000,
        train_strategy: str = "multistart_sampling",
        val_strategy: str = "multistart_greedy",
        test_strategy: str = "multistart_greedy",
        **encoder_kwargs: Any,
    ) -> None:
        """Initialise the policy (upstream defaults).

        Args:
            env_name: ``"cvrp"`` or ``"tsp"``.
            n_samples: Partitions per instance.
            temperature: Partition softmax temperature.
            embed_dim: NAR-GNN size.
            subprob_solver: Local solver.
            subprob_batch_size: Subproblems per adapter batch.
            train_strategy: Default training strategy.
            val_strategy: Default validation strategy.
            test_strategy: Default test strategy.
            encoder_kwargs: :class:`NARGNNPolicy` options (``num_layers_graph_encoder``, ``k_sparse``, ``seed``...).

        Raises:
            ConfigurationError: For an unsupported environment or solver name.
        """
        if env_name not in SUPPORTED_ENVS:
            raise ConfigurationError(f"GLOP supports {SUPPORTED_ENVS}, not {env_name!r}")
        super().__init__(
            env_name=env_name,
            embed_dim=embed_dim,
            train_strategy=train_strategy,
            val_strategy=val_strategy,
            test_strategy=test_strategy,
            **encoder_kwargs,
        )
        self.n_samples = n_samples
        self.temperature = temperature
        self.subprob_solver = subprob_solver
        self.subprob_batch_size = subprob_batch_size
        self.adapter_class = get_adapter(env_name)
        self._get_solver()

    def _get_solver(self) -> SubProblemSolverType:
        """The local solver.

        Returns:
            Callable ``coords -> order``.

        Raises:
            ConfigurationError: For an unknown solver name.
        """
        if isinstance(self.subprob_solver, str):
            if self.subprob_solver in ("greedy", "nearest"):
                return greedy_tsp_solver
            raise ConfigurationError(f"Unknown local solver: {self.subprob_solver!r} (use 'greedy' or a callable)")
        return self.subprob_solver

    @torch.no_grad()
    def local_policy(self, td_rows: TensorDictBase, partition_actions: torch.Tensor) -> torch.Tensor:
        """Solve every route of every partition row and write it back.

        Args:
            td_rows: Instances, one row per partition row.
            partition_actions: ``[R, L]``.

        Returns:
            Final actions ``[R, L]``.
        """
        adapter = self.adapter_class(td_rows, partition_actions, subprob_batch_size=self.subprob_batch_size)
        solver = self._get_solver()
        for mapping in adapter.get_batched_subprobs():
            adapter.update_actions(mapping, solver(mapping.subprob_coordinates))
        return adapter.get_actions().to(partition_actions.device)

    def forward(
        self,
        td: TensorDictBase,
        env: Any = None,
        strategy: str | None = None,
        num_starts: int = 1,
        phase: str = "test",
        select_best: bool = False,
        calc_reward: bool = True,
        return_actions: bool = True,
        **decoding_kwargs: Any,
    ) -> dict[str, Any]:
        """Partition, then local construction.

        Args:
            td: Reset state ``[B]``.
            env: Environment (default ``get_env(env_name)``).
            strategy: Partition strategy (default: the ``phase`` strategy).
            num_starts: Partitions per instance (``multistart_*``: default :attr:`n_samples`).
            phase: Selects the default strategy.
            select_best: Keep the best partition of each instance (after local construction).
            calc_reward: Compute the reward of the final actions.
            return_actions: Return the final actions (the partition actions are always in ``partition_actions``).
            decoding_kwargs: Strategy options (``temperature`` defaults to :attr:`temperature`).

        Returns:
            ``reward [B']`` (detached), ``actions [B', L]``, ``log_likelihood [B']`` (of the partition),
            ``partition_actions``, ``partition_reward``, ``heatmap``.
        """
        if env is None:
            from ....envs.routing import get_env

            env = get_env(cast(str, self.env_name))
        strategy = self.resolve_strategy(strategy, phase)
        multistart = strategy.startswith("multistart") or num_starts > 1
        samples = (int(num_starts) if num_starts > 1 else int(self.n_samples)) if multistart else 1
        base = strategy.removeprefix("multistart_")
        strategy = f"multistart_{base}" if samples > 1 else base
        decoding_kwargs.setdefault("temperature", self.temperature)
        par_out = super().forward(td, env, strategy=strategy, num_starts=samples, select_best=False, **decoding_kwargs)
        partition_actions = cast(torch.Tensor, par_out["actions"])
        td_rows = batchify(td, samples) if samples > 1 else td
        final_actions = self.local_policy(td_rows, partition_actions)

        out: dict[str, Any] = {
            "log_likelihood": par_out["log_likelihood"],
            "partition_actions": partition_actions,
            "partition_reward": par_out["reward"],
            "heatmap": par_out["heatmap"],
            "actions": final_actions,
        }
        if calc_reward:
            final_state, _ = env.replay_actions(cast(TensorDict, td_rows), final_actions)
            out["reward"] = env.get_reward(final_state, final_actions).detach()
        if select_best and samples > 1 and "reward" in out:
            batch = td.batch_size[0]
            best = cast(torch.Tensor, out["reward"]).view(batch, samples).argmax(dim=1)
            flat = torch.arange(batch, device=best.device) * samples + best
            for key in ("reward", "actions", "log_likelihood", "partition_actions", "partition_reward"):
                out[key] = out[key][flat]
        if not return_actions:
            out.pop("actions")
        return out


__all__ = ["SUPPORTED_ENVS", "GLOPPolicy", "greedy_tsp_solver"]
