"""Sym-NCO: POMO-style training with problem and solution symmetricity losses and an invariance loss.

Adapted from WSmart-Route ``logic/src/pipeline/learning/core/symnco.py`` and the losses of
``logic/src/utils/tasks/losses.py``. Algorithm from "Sym-NCO: Leveraging Symmetricity for Neural Combinatorial
Optimization" (2022, arXiv:2205.13209). Each training instance is augmented into ``A`` symmetric copies
(:class:`~src.pipeline.nco.augmentation.StateAugmentation`), each copy is decoded from ``S`` starts by sampling, and
with rewards and log-likelihoods shaped ``[B, A, S]``::

    loss_ps  = -mean((R - mean_A R).detach() * log p)      # problem symmetricity (over augmentations)
    loss_ss  = -mean((R - mean_S R).detach() * log p)      # solution symmetricity (over starts)
    loss_inv = -mean_b mean_{a>0} cos(proj[b, 0], proj[b, a])  # invariance of the projected embeddings
    loss = loss_ps + beta * loss_ss + alpha * loss_inv - entropy_weight * mean(entropy)

``proj`` is the policy's ``proj_embeddings`` (:class:`~src.models.nco.attention_model.SymNCOPolicy`); a policy
without it gets ``loss_inv = 0``. Validation (:meth:`SymNCO.validate`) decodes every augmented copy greedily from
every start and keeps the best, as upstream's validation step.

Differences from upstream (interface level): the starts are distinct (the zoo policy forces
``env.select_start_nodes`` when ``num_starts > 1``; upstream sampled them freely; on pdp only the pickups are
feasible first nodes, so they repeat), the augmentation ordering fix of
:mod:`src.pipeline.nco.augmentation` applies (upstream's dihedral augmentation mixed instances, which made the
``[B, A, S]`` reshape wrong), and the training metrics are returned by :meth:`SymNCO.calculate_loss` instead of
being logged.

Attributes:
    problem_symmetricity_loss, solution_symmetricity_loss, invariance_loss: The losses.
    SymNCO: The algorithm (registered as ``"symnco"``).

Example:
    >>> algo = SymNCO(env, SymNCOPolicy("tsp"), num_augment=8, num_starts=10)
    >>> metrics = algo.train_step(env.generator(batch_size=[32]))
"""

from __future__ import annotations

from typing import Any, cast

import torch
import torch.nn.functional as F
from tensordict import TensorDictBase

from .data import TensorDictDataset
from .pomo import POMO, augmented_evaluate
from .registry import register_nco_algorithm


def problem_symmetricity_loss(reward: torch.Tensor, log_likelihood: torch.Tensor, dim: int = 1) -> torch.Tensor:
    """REINFORCE loss with the mean over the augmentations as the baseline.

    Args:
        reward: Rewards (e.g. ``[B, A, S]``).
        log_likelihood: Log-likelihoods (same shape).
        dim: Augmentation dimension.

    Returns:
        Scalar loss (0 with fewer than two augmentations).
    """
    if reward.shape[dim] < 2:
        return torch.tensor(0.0, device=reward.device)
    advantage = reward - reward.mean(dim=dim, keepdim=True)
    return (-(advantage.detach() * log_likelihood)).mean()


def solution_symmetricity_loss(reward: torch.Tensor, log_likelihood: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """REINFORCE loss with the mean over the starts as the baseline.

    Args:
        reward: Rewards (e.g. ``[B, A, S]``).
        log_likelihood: Log-likelihoods (same shape).
        dim: Start dimension.

    Returns:
        Scalar loss (0 with fewer than two starts).
    """
    if reward.shape[dim] < 2:
        return torch.tensor(0.0, device=reward.device)
    advantage = reward - reward.mean(dim=dim, keepdim=True)
    return (-(advantage.detach() * log_likelihood)).mean()


def invariance_loss(proj_embed: torch.Tensor, num_augment: int) -> torch.Tensor:
    """Negative mean cosine similarity between copy 0 and the other copies of each instance.

    Args:
        proj_embed: Projected embeddings ``[B * A, N, E]`` or ``[B * A, E]`` (interleaved copies).
        num_augment: Copies per instance ``A``.

    Returns:
        Scalar loss (0 with a single copy).
    """
    if num_augment < 2:
        return torch.zeros((), device=proj_embed.device)
    if proj_embed.dim() == 3:
        proj_embed = proj_embed.reshape(proj_embed.shape[0], -1)
    bs = proj_embed.shape[0] // num_augment
    pe = proj_embed.view(bs, num_augment, -1)
    ref = pe[:, 0]
    similarity = torch.zeros(bs, device=proj_embed.device, dtype=proj_embed.dtype)
    for i in range(1, num_augment):
        similarity = similarity + F.cosine_similarity(ref, pe[:, i], dim=-1)
    return -(similarity / (num_augment - 1)).mean()


@register_nco_algorithm("symnco")
class SymNCO(POMO):
    """Sym-NCO training.

    Attributes:
        alpha: Weight of the invariance loss.
        beta: Weight of the solution symmetricity loss.
    """

    def __init__(self, env: Any, policy: torch.nn.Module, alpha: float = 0.2, beta: float = 1.0, **kwargs: Any) -> None:
        """Build the algorithm.

        Args:
            env: Routing environment.
            policy: Policy (a :class:`~src.models.nco.attention_model.SymNCOPolicy` for the invariance loss).
            alpha: Invariance loss weight (upstream default 0.2).
            beta: Solution symmetricity loss weight (upstream default 1.0).
            kwargs: :class:`POMO` arguments (``num_augment``, ``augment_fn``, ``num_starts``, ...).
        """
        super().__init__(env, policy, **kwargs)
        self.alpha = alpha
        self.beta = beta

    def rollout(self, td: TensorDictBase, phase: str = "train") -> dict[str, Any]:
        """Augment, then decode every copy from ``S`` starts (sampling in training).

        Args:
            td: Reset state ``[B]``.
            phase: ``"train"``, ``"val"`` or ``"test"``.

        Returns:
            Policy output on ``B * A * S`` rows plus ``reward_all`` / ``log_likelihood_all`` ``[B, A, S]``,
            ``num_augment`` and ``num_starts``; ``reward`` is the best of each instance ``[B]``.
        """
        bs = td.batch_size[0]
        num_starts = self._resolve_starts(td)
        num_augment = self.num_augment if self.augmentation is not None else 1
        td_in = self.augmentation(td) if self.augmentation is not None else td
        if phase == "train":
            strategy = self.train_strategy if self.train_strategy.startswith("multistart") else "multistart_sampling"
        else:
            strategy = "multistart_greedy"
        out = dict(self.policy(td_in, self.env, strategy=strategy, num_starts=num_starts))
        reward = cast(torch.Tensor, out["reward"]).view(bs, num_augment, num_starts)
        out["reward_all"] = reward
        out["log_likelihood_all"] = cast(torch.Tensor, out["log_likelihood"]).view(bs, num_augment, num_starts)
        out["reward"] = reward.reshape(bs, -1).max(dim=-1).values
        out["num_augment"] = num_augment
        out["num_starts"] = num_starts
        return out

    def calculate_loss(
        self,
        td: TensorDictBase,
        out: dict[str, Any],
        env: Any = None,
        baseline_val: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Sym-NCO loss.

        Args:
            td: Reset state (unused).
            out: Output of :meth:`rollout`.
            env: Unused.
            baseline_val: Unused.

        Returns:
            ``(loss, metrics)`` with ``loss_ps``, ``loss_ss``, ``loss_inv``, ``reward`` (best per instance),
            ``log_likelihood`` and ``entropy`` when weighted.
        """
        reward = cast(torch.Tensor, out["reward_all"])
        log_likelihood = cast(torch.Tensor, out["log_likelihood_all"])
        loss_ps = problem_symmetricity_loss(reward, log_likelihood, dim=1)
        loss_ss = solution_symmetricity_loss(reward, log_likelihood, dim=-1)
        if "proj_embeddings" in out:
            loss_inv = invariance_loss(cast(torch.Tensor, out["proj_embeddings"]), int(out["num_augment"]))
        else:
            loss_inv = torch.zeros((), device=reward.device)
        loss = loss_ps + self.beta * loss_ss + self.alpha * loss_inv
        metrics: dict[str, torch.Tensor] = {
            "loss_ps": loss_ps.detach(),
            "loss_ss": loss_ss.detach(),
            "loss_inv": loss_inv.detach(),
            "reward": cast(torch.Tensor, out["reward"]).mean().detach(),
            "log_likelihood": log_likelihood.mean().detach(),
        }
        if self.entropy_weight > 0 and "entropy" in out:
            entropy = cast(torch.Tensor, out["entropy"]).mean()
            loss = loss - self.entropy_weight * entropy
            metrics["entropy"] = entropy.detach()
        return loss, metrics

    def validate(self, data: TensorDictBase | TensorDictDataset, **kwargs: Any) -> dict[str, Any]:
        """Best over augmentations and starts with greedy multistart decoding (upstream's validation step).

        Args:
            data: Instances.
            kwargs: ``num_starts``, ``batch_size`` (other :func:`evaluate_policy` options are ignored).

        Returns:
            See :func:`~src.pipeline.nco.pomo.augmented_evaluate`.
        """
        return augmented_evaluate(
            self.policy,
            self.env,
            data,
            self.augmentation,
            num_starts=kwargs.get("num_starts", self.num_starts),
            batch_size=int(kwargs.get("batch_size", 256)),
        )


__all__ = ["SymNCO", "invariance_loss", "problem_symmetricity_loss", "solution_symmetricity_loss"]
