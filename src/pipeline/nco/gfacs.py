"""GFACS training: GFlowNet trajectory balance (TB) over ant-colony samples, with local-search guidance.

From "Ant Colony Sampling with GFlowNets for Combinatorial Optimization" (2024, arXiv:2403.07041). Adapted from
WSmart-Route ``logic/src/models/core/gfacs/model.py``. The loss is upstream's:

* ``A = R - mean_ants(R)`` (and ``A_ls`` for the 2-opt refined ants); the guided advantage is
  ``(1 - alpha) * A + alpha * A_ls`` with local search, ``A`` without;
* ``TB = mean((log p_F(tau) + log Z - log p_B(tau) - beta * A_guided.detach()) ** 2)``, plus the same term for the
  local-search trajectories (``log p_F`` of the original ant, ``A_ls``) when ``train_with_local_search``;
* ``alpha = alpha_min + (alpha_max - alpha_min) * min(epoch / (max_epochs - alpha_flat_epochs), 1)`` and
  ``beta = beta_min + (beta_max - beta_min) * min(log(epoch + 1) / log(max_epochs - beta_flat_epochs), 1)``.

Changes (interface level):

* Plain torch on top of :class:`~src.pipeline.nco.reinforce.REINFORCE` (optimizer, clipping, ``fit``, epochs)
  instead of a Lightning module; the schedules read :attr:`GFACS.epoch` and :attr:`GFACS.max_epochs` (set by
  :meth:`GFACS.fit`; without it ``alpha_min`` / ``beta_min`` are used, as upstream without a trainer). A schedule
  whose denominator is not positive (``max_epochs <= flat_epochs``, or ``<= flat_epochs + 1`` for the log) stays at
  its minimum instead of dividing by zero.
* The uniform backward policy ``log p_B``: TSP uses ``log(1 / (2 N))`` with ``N`` the tour length. Upstream read
  ``actions.size(1)``, which on its ``[B, n_ants, N]`` tensors was the number of ants; the value is a constant that
  ``log Z`` absorbs, so only ``log Z`` differs. CVRP counts routes and multi-node routes on the tour with a depot
  prepended and two depot steps appended (the padding the counting formula expects) using ``torch.lgamma``
  instead of ``scipy.special.gammaln``. OP / PCTSP use ``log(1 / 2)``; ``ptp`` (waste collection) is not ported.

Attributes:
    GFACS: Algorithm registered as ``"gfacs"``.
    log_pb_uniform: Uniform backward log-probability of tours.

Example:
    >>> algo = GFACS(env, GFACSPolicy(n_ants=8), optimizer_kwargs={"lr": 1e-4})
    >>> algo.fit(epochs=2, train_size=64, batch_size=16)
"""

from __future__ import annotations

import math
from typing import Any, cast

import torch
from tensordict import TensorDictBase

from ...exceptions import ConfigurationError
from .registry import register_nco_algorithm
from .reinforce import REINFORCE


def log_pb_uniform(env_name: str, actions: torch.Tensor) -> torch.Tensor:
    """Log-probability of a tour under the uniform backward policy.

    Args:
        env_name: ``"tsp"``, ``"cvrp"``, ``"op"`` or ``"pctsp"``.
        actions: Environment actions ``[..., L]``.

    Returns:
        A scalar tensor (tsp, op, pctsp) or ``[...]`` (cvrp).

    Raises:
        ConfigurationError: For another environment.
    """
    if env_name == "tsp":
        return torch.tensor(math.log(1.0 / (2 * actions.size(-1))), device=actions.device)
    if env_name == "cvrp":
        lead = actions.new_zeros(*actions.shape[:-1], 1)
        tail = actions.new_zeros(*actions.shape[:-1], 2)
        a1 = torch.cat([lead, actions.long(), tail], dim=-1)
        n_nodes = (a1 != 0).sum(dim=-1)
        n_routes = ((a1[..., 1:] - a1[..., :-1]) != 0).sum(dim=-1) - n_nodes
        n_multinode_routes = ((a1[..., 2:] - a1[..., :-2]) != 0).sum(dim=-1) - n_nodes
        return -torch.lgamma(n_routes.float() + 1) - n_multinode_routes.float() * math.log(2)
    if env_name in ("op", "pctsp"):
        return torch.tensor(math.log(1.0 / 2), device=actions.device)
    raise ConfigurationError(f"Unknown environment for the GFACS backward policy: {env_name!r}")


@register_nco_algorithm("gfacs")
class GFACS(REINFORCE):
    """Trajectory-balance training of a :class:`~src.models.nco.gfacs.GFACSPolicy`.

    Attributes:
        train_with_local_search: Add the local-search TB term and guide the advantage with it.
        alpha_min, alpha_max, alpha_flat_epochs: Local-search guidance schedule.
        beta_min, beta_max, beta_flat_epochs: Reward-temperature schedule.
        max_epochs: Planned epochs (drives the schedules; None keeps them at their minimum).
    """

    def __init__(
        self,
        env: Any,
        policy: torch.nn.Module,
        baseline: str = "none",
        train_with_local_search: bool = True,
        alpha_min: float = 0.5,
        alpha_max: float = 1.0,
        alpha_flat_epochs: int = 5,
        beta_min: float = 1.0,
        beta_max: float = 1.0,
        beta_flat_epochs: int = 5,
        max_epochs: int | None = None,
        **kwargs: Any,
    ) -> None:
        """Build the algorithm (upstream defaults).

        Args:
            env: Routing environment.
            policy: GFACS policy (needs ``logZ`` and ``return_all`` support).
            baseline: Baseline name (unused by the TB loss; ``"none"`` as upstream's ``"no"``).
            train_with_local_search: Use the 2-opt refined ants.
            alpha_min: Initial local-search weight.
            alpha_max: Final local-search weight.
            alpha_flat_epochs: Final epochs at ``alpha_max``.
            beta_min: Initial reward temperature.
            beta_max: Final reward temperature.
            beta_flat_epochs: Final epochs at ``beta_max``.
            max_epochs: Planned epochs (``fit`` sets it when None).
            kwargs: :class:`REINFORCE` options (``optimizer_kwargs``, ``max_grad_norm``, ``seed``, ...).
        """
        super().__init__(env, policy, baseline=baseline, **kwargs)
        self.train_with_local_search = train_with_local_search
        self.alpha_min = alpha_min
        self.alpha_max = alpha_max
        self.alpha_flat_epochs = alpha_flat_epochs
        self.beta_min = beta_min
        self.beta_max = beta_max
        self.beta_flat_epochs = beta_flat_epochs
        self.max_epochs = max_epochs

    @property
    def alpha(self) -> float:
        """Scheduled local-search weight.

        Returns:
            ``alpha``.
        """
        if self.max_epochs is None:
            return self.alpha_min
        denom = self.max_epochs - self.alpha_flat_epochs
        if denom <= 0:
            return self.alpha_min
        return self.alpha_min + (self.alpha_max - self.alpha_min) * min(self.epoch / denom, 1.0)

    @property
    def beta(self) -> float:
        """Scheduled reward temperature.

        Returns:
            ``beta``.
        """
        if self.max_epochs is None:
            return self.beta_min
        denom = self.max_epochs - self.beta_flat_epochs
        if denom <= 1:
            return self.beta_min
        return self.beta_min + (self.beta_max - self.beta_min) * min(math.log(self.epoch + 1) / math.log(denom), 1.0)

    def rollout(self, td: TensorDictBase, phase: str = "train") -> dict[str, Any]:
        """Every ant in training; the policy's contract output otherwise.

        Args:
            td: Reset state ``[B]``.
            phase: ``"train"``, ``"val"`` or ``"test"``.

        Returns:
            Policy output (``[B, n_ants]`` tensors in training).
        """
        if phase != "train":
            return super().rollout(td, phase)
        out = dict(self.policy(td, self.env, return_all=True))
        out["num_starts"] = 1
        return out

    def calculate_log_pb_uniform(self, actions: torch.Tensor) -> torch.Tensor:
        """Uniform backward log-probability for :attr:`env`.

        Args:
            actions: ``[B, n_ants, L]``.

        Returns:
            Scalar or ``[B, n_ants]``.
        """
        return log_pb_uniform(str(self.env.name), actions)

    @staticmethod
    def _per_ant(log_z: Any, n_ants: int) -> torch.Tensor:
        """Broadcast ``log Z`` (a scalar, as upstream, or one value per instance) over the ants.

        Args:
            log_z: Scalar, ``[B]`` or ``[B, 1]``.
            n_ants: Ants per instance.

        Returns:
            ``[1, A]`` or ``[B, A]`` (upstream's ``logZ.repeat(1, n_ants)``).
        """
        value = cast(torch.Tensor, log_z)
        if value.dim() == 0:
            return value.reshape(1, 1).expand(1, n_ants)
        return value.reshape(-1, 1).expand(-1, n_ants)

    def calculate_loss(
        self,
        td: TensorDictBase,
        out: dict[str, Any],
        env: Any = None,
        baseline_val: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Trajectory-balance loss.

        Args:
            td: Reset state (unused).
            out: Output of :meth:`rollout` with ``reward``, ``log_likelihood``, ``actions``, ``logZ`` (``[B, A]``
                shaped) and the ``ls_*`` entries when training with local search.
            env: Unused.
            baseline_val: Unused.

        Returns:
            ``(loss, metrics)``.

        Raises:
            ConfigurationError: If the output lacks the per-ant or local-search entries.
        """
        reward = cast(torch.Tensor, out["reward"])
        if reward.dim() != 2:
            raise ConfigurationError("GFACS needs every ant: call the policy with return_all=True")
        n_ants = reward.size(1)
        alpha, beta = self.alpha, self.beta
        advantage = reward - reward.mean(dim=1, keepdim=True)
        if self.train_with_local_search:
            if "ls_reward" not in out:
                raise ConfigurationError("train_with_local_search needs a policy with use_local_search=True")
            ls_reward = cast(torch.Tensor, out["ls_reward"])
            ls_advantage = ls_reward - ls_reward.mean(dim=1, keepdim=True)
            weighted_advantage = advantage * (1 - alpha) + ls_advantage * alpha
        else:
            weighted_advantage = advantage
            ls_advantage = torch.zeros_like(advantage)

        forward_flow = cast(torch.Tensor, out["log_likelihood"]) + self._per_ant(out["logZ"], n_ants)
        backward_flow = (
            self.calculate_log_pb_uniform(cast(torch.Tensor, out["actions"])) + weighted_advantage.detach() * beta
        )
        tb_loss = torch.pow(forward_flow - backward_flow, 2).mean()
        loss = tb_loss
        metrics: dict[str, torch.Tensor] = {"tb_loss": tb_loss.detach()}
        if self.train_with_local_search:
            ls_log_z = self._per_ant(out.get("ls_logZ", out["logZ"]), n_ants)
            ls_forward_flow = cast(torch.Tensor, out["ls_log_likelihood"]) + ls_log_z
            ls_backward_flow = (
                self.calculate_log_pb_uniform(cast(torch.Tensor, out["ls_actions"])) + ls_advantage.detach() * beta
            )
            ls_tb_loss = torch.pow(ls_forward_flow - ls_backward_flow, 2).mean()
            loss = loss + ls_tb_loss
            metrics["ls_tb_loss"] = ls_tb_loss.detach()
            metrics["ls_reward"] = cast(torch.Tensor, out["ls_reward"]).mean().detach()
        metrics.update(
            {
                "policy_loss": loss.detach(),
                "reward": reward.mean().detach(),
                "best_reward": reward.max(dim=1).values.mean().detach(),
                "log_likelihood": cast(torch.Tensor, out["log_likelihood"]).mean().detach(),
                "logZ": cast(torch.Tensor, out["logZ"]).detach().mean(),
                "alpha": torch.tensor(alpha),
                "beta": torch.tensor(beta),
            }
        )
        return loss, metrics

    def fit(self, epochs: int, train_size: int, batch_size: int, **kwargs: Any) -> list[dict[str, float]]:
        """Train; sets :attr:`max_epochs` to ``epoch + epochs`` when it is None (drives the schedules).

        Args:
            epochs: Epochs.
            train_size: Instances per epoch.
            batch_size: Mini-batch size.
            kwargs: :meth:`REINFORCE.fit` options.

        Returns:
            Per-epoch metrics.
        """
        if self.max_epochs is None:
            self.max_epochs = self.epoch + epochs
        return super().fit(epochs, train_size, batch_size, **kwargs)


__all__ = ["GFACS", "log_pb_uniform"]
