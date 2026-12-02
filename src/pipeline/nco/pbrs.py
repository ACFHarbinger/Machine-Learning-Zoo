"""Potential-based reward shaping (PBRS) for constructive NCO training.

Adapted from WSmart-Route ``logic/src/pipeline/learning/common/pbrs_wrapper.py`` and the PBRS hook of
``logic/src/pipeline/learning/common/base/steps.py`` (``StepMixin.shared_step``). Theory: "Policy Invariance
Under Reward Transformations: Theory and Application to Reward Shaping" (ICML 1999).

The shaped reward is ``R_total = R_base + w * F`` with ``F(s, a, s') = gamma * Phi(s') - Phi(s)``. A constructive
policy builds a whole solution in one call, so from the trainer's point of view an episode is a single step:
``s`` is the reset state and ``s'`` the final state of the rollout::

    shaper.record_initial(td)                      # Phi(s_0), right after env.reset
    shaped, F = shaper.apply(out["reward"], out["td"])

Shaping is applied in training only; validation and test rewards stay unshaped.

Interface changes:

* The upstream potential was defined for its waste-collection problem only (collected waste / available waste),
  which is not ported. The port registers the same "collected fraction" potential for the prize-collecting
  problems of :mod:`src.envs.routing`: ``op`` (collected prize / total prize) and ``pctsp`` (collected prize /
  total prize). An env without a registered potential gets the zero potential (shaping disabled), with a warning,
  as upstream.
* Upstream enabled shaping through an ``_pbrs`` attribute read by the Lightning step. Here :class:`PBRSMixin` adds
  it to any :class:`~src.pipeline.nco.reinforce.REINFORCE`-style trainer (``class T(PBRSMixin, REINFORCE)``, then
  ``trainer.enable_pbrs(shaper)``); the reported ``reward`` stays the base reward and ``reward_base`` /
  ``reward_shaping`` are added to the metrics, as upstream logged them.
* With multistart rollouts ``Phi(s_0)`` (``[B]``) is repeated over the starts (rows ``b * S + s``).

Attributes:
    PBRSShaper: Episode-level shaper.
    PBRSMixin: Trainer mixin that shapes the training reward.
    register_potential: Register a potential function for an env name.
    get_potential_fn: Potential function of an env name.
    collected_prize_potential: ``Phi`` of the prize-collecting problems.

Example:
    >>> class ShapedREINFORCE(PBRSMixin, REINFORCE): ...
    >>> algo = ShapedREINFORCE(env, policy, baseline="exponential")
    >>> algo.enable_pbrs(PBRSShaper(gamma=1.0, env_name="op"))
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any, cast

import torch
from tensordict import TensorDictBase

logger = logging.getLogger(__name__)

PotentialFn = Callable[[TensorDictBase], torch.Tensor]


def _fraction(collected: torch.Tensor | None, available: torch.Tensor | None, td: TensorDictBase) -> torch.Tensor:
    """``collected / sum(available)`` clamped to ``[0, 1]``, or zeros when a key is missing.

    Args:
        collected: Collected amount ``[B]`` (or ``[B, 1]``).
        available: Per-node amounts ``[B, N]``.
        td: State (batch size and device of the zero fallback).

    Returns:
        ``[B]`` potentials.
    """
    if collected is None or available is None:
        return torch.zeros(td.batch_size, device=td.device)
    total = available.sum(dim=-1).clamp(min=1e-8)
    return (collected.reshape(total.shape) / total).clamp(0.0, 1.0)


def collected_prize_potential(td: TensorDictBase) -> torch.Tensor:
    """``Phi(s)`` = collected prize / total prize, in ``[0, 1]`` (0 at reset).

    State-only and non-negative, like the upstream collected-waste potential. Reads ``current_total_prize`` /
    ``prize`` (OP) or ``cur_total_prize`` / ``real_prize`` (PCTSP).

    Args:
        td: State.

    Returns:
        ``[B]`` potentials (zeros when the keys are missing).
    """
    keys = set(td.keys())
    if "current_total_prize" in keys:
        return _fraction(cast(torch.Tensor, td["current_total_prize"]), cast(torch.Tensor, td.get("prize", None)), td)
    if "cur_total_prize" in keys:
        return _fraction(cast(torch.Tensor, td["cur_total_prize"]), cast(torch.Tensor, td.get("real_prize", None)), td)
    return torch.zeros(td.batch_size, device=td.device)


def _zero_potential(td: TensorDictBase) -> torch.Tensor:
    """Zero potential (shaping disabled) for envs without a registered potential.

    Args:
        td: State.

    Returns:
        ``[B]`` zeros.
    """
    return torch.zeros(td.batch_size, device=td.device)


_POTENTIAL_REGISTRY: dict[str, PotentialFn] = {
    "op": collected_prize_potential,
    "pctsp": collected_prize_potential,
}


def register_potential(env_name: str, fn: PotentialFn) -> None:
    """Register (or replace) the potential function of an env.

    Args:
        env_name: Env name.
        fn: ``td -> [B]`` potential.
    """
    _POTENTIAL_REGISTRY[env_name] = fn


def get_potential_fn(env_name: str) -> PotentialFn:
    """Potential function registered for ``env_name`` (zero potential, with a warning, when none is).

    Args:
        env_name: Env name.

    Returns:
        ``td -> [B]`` potential.
    """
    fn = _POTENTIAL_REGISTRY.get(env_name)
    if fn is None:
        logger.warning("PBRS: no potential function registered for env %r; shaping is disabled", env_name)
        return _zero_potential
    return fn


class PBRSShaper:
    """Episode-level potential-based reward shaper, ``F = gamma * Phi(s_final) - Phi(s_0)``.

    Attributes:
        gamma: Discount factor (1.0 for undiscounted constructive episodes).
        env_name: Env name used to select the potential.
        shaping_weight: Scale of ``F`` before it is added to the base reward.
    """

    def __init__(
        self,
        gamma: float,
        env_name: str,
        shaping_weight: float = 1.0,
        potential_fn: PotentialFn | None = None,
    ) -> None:
        """Build the shaper.

        Args:
            gamma: Discount factor.
            env_name: Env name (selects the registered potential).
            shaping_weight: Scale of ``F``.
            potential_fn: Custom potential overriding the registered one.
        """
        self.gamma = gamma
        self.env_name = env_name
        self.shaping_weight = shaping_weight
        self._potential_fn: PotentialFn = potential_fn if potential_fn is not None else get_potential_fn(env_name)
        self._phi_0: torch.Tensor | None = None

    def record_initial(self, td: TensorDictBase) -> None:
        """Record ``Phi(s_0)`` right after ``env.reset``.

        Args:
            td: Reset state.
        """
        self._phi_0 = self._potential_fn(td).detach().clone()

    def apply(self, base_reward: torch.Tensor, final_td: TensorDictBase) -> tuple[torch.Tensor, torch.Tensor]:
        """Shape a batch of rewards.

        Args:
            base_reward: Env rewards ``[B']`` or ``[B', 1]`` (``B' = B * S`` for multistart rollouts).
            final_td: Final state of the rollout.

        Returns:
            ``(shaped_reward, shaping)`` of ``base_reward``'s shape; ``shaping`` is ``w * F``. Before
            :meth:`record_initial` the reward is returned unchanged with zero shaping (and a warning).
        """
        if self._phi_0 is None:
            logger.warning("PBRSShaper.apply() called before record_initial(); shaping disabled for this batch")
            return base_reward, torch.zeros_like(base_reward)
        phi_final = self._potential_fn(final_td).detach()
        phi_0 = self._phi_0.to(phi_final.device)
        if phi_0.numel() != phi_final.numel() and phi_0.numel() > 0 and phi_final.numel() % phi_0.numel() == 0:
            phi_0 = phi_0.repeat_interleave(phi_final.numel() // phi_0.numel())
        if base_reward.dim() > phi_final.dim():
            phi_final = phi_final.unsqueeze(-1)
            phi_0 = phi_0.unsqueeze(-1)
        shaping = self.shaping_weight * (self.gamma * phi_final - phi_0)
        return base_reward + shaping, shaping

    def reset(self) -> None:
        """Forget the recorded initial potential."""
        self._phi_0 = None

    def __repr__(self) -> str:
        """Readable description.

        Returns:
            Representation.
        """
        name = getattr(self._potential_fn, "__name__", type(self._potential_fn).__name__)
        return f"PBRSShaper(env={self.env_name}, gamma={self.gamma}, weight={self.shaping_weight}, phi_fn={name})"


class PBRSMixin:
    """Adds potential-based reward shaping to the training rollouts of a REINFORCE-style trainer.

    Put it before the trainer class: ``class ShapedREINFORCE(PBRSMixin, REINFORCE)``. Shaping is off until
    :meth:`enable_pbrs` is called.
    """

    pbrs: PBRSShaper | None = None

    def enable_pbrs(self, shaper: PBRSShaper | None) -> None:
        """Turn shaping on with ``shaper`` (None turns it off).

        Args:
            shaper: The shaper.
        """
        self.pbrs = shaper

    def rollout(self, td: TensorDictBase, phase: str = "train") -> dict[str, Any]:
        """Parent rollout; in training, the reward is replaced by the shaped reward.

        Args:
            td: Reset state ``[B]``.
            phase: ``"train"``, ``"val"`` or ``"test"``.

        Returns:
            Policy output; with shaping, ``reward`` is shaped and ``reward_base`` / ``reward_shaping`` are added.
        """
        shaper = self.pbrs
        if shaper is not None and phase == "train":
            shaper.record_initial(td)
        out = cast(dict[str, Any], super().rollout(td, phase))  # type: ignore[misc]
        if shaper is not None and phase == "train":
            final = out.get("td")
            final_td = td if final is None else cast(TensorDictBase, final)
            base_reward = cast(torch.Tensor, out["reward"]).detach().clone()
            shaped, shaping = shaper.apply(cast(torch.Tensor, out["reward"]), final_td)
            out["reward_base"] = base_reward
            out["reward_shaping"] = shaping
            out["reward"] = shaped
        return out

    def calculate_loss(
        self, td: TensorDictBase, out: dict[str, Any], env: Any = None, baseline_val: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Parent loss (on the shaped reward); the reported ``reward`` is the base reward.

        Args:
            td: Reset state.
            out: Output of :meth:`rollout`.
            env: Environment.
            baseline_val: Precomputed baseline values.

        Returns:
            ``(loss, metrics)`` plus ``reward_base`` and ``reward_shaping`` when shaping is on.
        """
        loss, metrics = super().calculate_loss(td, out, env, baseline_val)  # type: ignore[misc]
        if "reward_base" in out:
            metrics["reward"] = cast(torch.Tensor, out["reward_base"]).mean()
            metrics["reward_base"] = metrics["reward"]
            metrics["reward_shaping"] = cast(torch.Tensor, out["reward_shaping"]).mean()
        return loss, metrics


__all__ = [
    "PBRSMixin",
    "PBRSShaper",
    "PotentialFn",
    "collected_prize_potential",
    "get_potential_fn",
    "register_potential",
]
