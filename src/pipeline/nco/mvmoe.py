"""MVMoE training wrappers: REINFORCE (attention-model setting) and POMO with a mixture-of-experts policy.

Adapted from WSmart-Route ``logic/src/pipeline/learning/core/mvmoe_am.py`` and ``mvmoe_pomo.py`` ("MVMoE: Multi-Task
Vehicle Routing Solver with Mixture-of-Experts", 2024, arXiv:2405.01029). Both are thin wrappers: when no policy is
given they build one from ``moe_kwargs`` (default :data:`~src.models.nco.moe.DEFAULT_MOE_KWARGS`) and train it with

* :class:`MVMoE_AM` (``"mvmoe_am"``): REINFORCE with a rollout baseline ("Attention, Learn to Solve Routing
  Problems!", 2019, arXiv:1803.08475), attention-model sizes (``hidden_dim`` 512, 3 layers, batch norm);
* :class:`MVMoE_POMO` (``"mvmoe_pomo"``): POMO ("POMO: Policy Optimization with Multiple Optima for Reinforcement
  Learning", 2020, arXiv:2010.16011): sampled multistart rollouts, one per start node, with the mean reward over an
  instance's starts as the shared baseline; MVMoE sizes (6 encoder layers, instance norm).

Differences from upstream:

* Upstream passed ``moe_kwargs`` to the plain attention-model policy, which ignored it, so its MVMoE models had no
  experts. Here the policy is :class:`~src.models.nco.moe.MoEPolicy`, which builds the encoder and decoder MoEs from
  ``moe_kwargs``.
* POMO: upstream's POMO set the baseline to ``none`` and computed the shared baseline inside its loss; here the
  foundation's ``pomo`` baseline does the same computation (advantage = reward - mean over starts). Upstream built a
  dihedral augmentation module but never applied it in training; ``num_augment`` / ``augment_fn`` /
  ``first_aug_identity`` are stored for API compatibility and are likewise unused. The waste-specific start
  selection (most-filled bins, mandatory nodes) is not ported; starts come from ``env.select_start_nodes``.
* The upstream default environment name ``"ptp"`` (a waste-collection problem) is replaced by a required ``env``.

Attributes:
    MVMoE_AM: REINFORCE + rollout baseline + MoE policy.
    MVMoE_POMO: POMO + MoE policy.

Example:
    >>> algo = MVMoE_POMO(env, policy_kwargs={"embed_dim": 64, "n_heads": 4})
    >>> algo.train_step(env.generator(batch_size=[32]))
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from typing import Any

from torch import nn

from ...exceptions import ConfigurationError
from ...models.nco.moe import DEFAULT_MOE_KWARGS, MoEPolicy
from .registry import register_nco_algorithm
from .reinforce import REINFORCE


def build_mvmoe_policy(
    env: Any, moe_kwargs: dict[str, Any] | None, defaults: dict[str, Any], policy_kwargs: dict[str, Any] | None
) -> MoEPolicy:
    """MoE policy for ``env`` with ``defaults`` overridden by ``policy_kwargs``.

    Args:
        env: Routing environment (its ``name`` selects the embeddings).
        moe_kwargs: MoE configuration (default :data:`DEFAULT_MOE_KWARGS`).
        defaults: Constructor defaults of the setting.
        policy_kwargs: Overrides.

    Returns:
        The policy.
    """
    kwargs = {**defaults, **(policy_kwargs or {})}
    moe = copy.deepcopy(moe_kwargs if moe_kwargs is not None else DEFAULT_MOE_KWARGS)
    return MoEPolicy(env_name=str(env.name), moe_kwargs=moe, **kwargs)


@register_nco_algorithm("mvmoe_am")
class MVMoE_AM(REINFORCE):
    """REINFORCE with a rollout baseline on an MoE attention-model policy.

    Attributes:
        moe_kwargs: MoE configuration used to build the default policy.
    """

    def __init__(
        self,
        env: Any,
        policy: nn.Module | None = None,
        moe_kwargs: dict[str, Any] | None = None,
        baseline: str = "rollout",
        policy_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Build the algorithm.

        Args:
            env: Routing environment.
            policy: Policy (default: :class:`MoEPolicy` built from ``moe_kwargs``).
            moe_kwargs: MoE configuration of the default policy.
            baseline: Baseline name (upstream default ``"rollout"``).
            policy_kwargs: Overrides of the default policy's constructor arguments.
            kwargs: Passed to :class:`REINFORCE`.
        """
        self.moe_kwargs = copy.deepcopy(moe_kwargs if moe_kwargs is not None else DEFAULT_MOE_KWARGS)
        if policy is None:
            policy = build_mvmoe_policy(env, self.moe_kwargs, {"hidden_dim": 512}, policy_kwargs)
        super().__init__(env, policy, baseline=baseline, **kwargs)


@register_nco_algorithm("mvmoe_pomo")
class MVMoE_POMO(REINFORCE):
    """POMO (multistart sampling, shared mean baseline) on an MoE attention-model policy.

    Attributes:
        moe_kwargs: MoE configuration used to build the default policy.
        num_augment: Stored, unused in training (as upstream).
        augment_fn: Stored, unused in training (as upstream).
        first_aug_identity: Stored, unused in training (as upstream).
    """

    def __init__(
        self,
        env: Any,
        policy: nn.Module | None = None,
        moe_kwargs: dict[str, Any] | None = None,
        num_augment: int = 8,
        augment_fn: str | Callable[..., Any] = "dihedral8",
        first_aug_identity: bool = True,
        num_starts: int | None = None,
        num_encoder_layers: int = 6,
        normalization: str = "instance",
        policy_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Build the algorithm.

        Args:
            env: Routing environment.
            policy: Policy (default: :class:`MoEPolicy` built from ``moe_kwargs``).
            moe_kwargs: MoE configuration of the default policy.
            num_augment: Stored for API compatibility.
            augment_fn: Stored for API compatibility.
            first_aug_identity: Stored for API compatibility.
            num_starts: Starts per instance (default: every customer).
            num_encoder_layers: Encoder layers of the default policy (MVMoE: 6).
            normalization: Encoder normalization of the default policy (MVMoE: instance).
            policy_kwargs: Overrides of the default policy's constructor arguments.
            kwargs: Passed to :class:`REINFORCE`. The baseline is always ``"pomo"``.

        Raises:
            ConfigurationError: If ``kwargs`` names a baseline other than ``"pomo"``.
        """
        baseline = kwargs.get("baseline")
        if baseline is not None and baseline != "pomo":
            raise ConfigurationError(f"MVMoE_POMO always uses the 'pomo' baseline, got baseline={baseline!r}")
        self.moe_kwargs = copy.deepcopy(moe_kwargs if moe_kwargs is not None else DEFAULT_MOE_KWARGS)
        self.num_augment = num_augment
        self.augment_fn = augment_fn
        self.first_aug_identity = first_aug_identity
        if policy is None:
            defaults = {"hidden_dim": 512, "n_encode_layers": num_encoder_layers, "normalization": normalization}
            policy = build_mvmoe_policy(env, self.moe_kwargs, defaults, policy_kwargs)
        kwargs["baseline"] = "pomo"
        super().__init__(env, policy, num_starts=num_starts, **kwargs)


__all__ = ["MVMoE_AM", "MVMoE_POMO", "build_mvmoe_policy"]
