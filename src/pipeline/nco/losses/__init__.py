"""Loss functions of imitation learning and policy distillation.

Adapted from WSmart-Route ``logic/src/pipeline/learning/core/losses``. Change: an unknown ``reduction`` raises
:class:`~src.exceptions.ConfigurationError` (upstream ``ValueError``).

Attributes:
    nll_loss: Negative log-likelihood (behaviour cloning).
    weighted_nll_loss: Per-sample weighted negative log-likelihood.
    kl_divergence_loss: ``KL(target || policy)``.
    reverse_kl_divergence_loss: ``KL(policy || target)``.
    js_divergence_loss: Jensen-Shannon divergence.
    IMITATION_LOSSES: Name -> loss function.

Example:
    >>> from src.pipeline.nco.losses import nll_loss
    >>> loss = nll_loss(policy(td, env, actions=expert_actions)["log_likelihood"])
"""

from __future__ import annotations

from collections.abc import Callable

from torch import Tensor

from .js_divergence_loss import js_divergence_loss
from .kl_divergence_loss import kl_divergence_loss, reverse_kl_divergence_loss
from .nll_loss import nll_loss
from .weighted_nll_loss import weighted_nll_loss

#: Loss name -> function, as mapped by the imitation trainers.
IMITATION_LOSSES: dict[str, Callable[..., Tensor]] = {
    "nll": nll_loss,
    "weighted_nll": weighted_nll_loss,
    "kl": kl_divergence_loss,
    "reverse_kl": reverse_kl_divergence_loss,
    "js": js_divergence_loss,
}

__all__ = [
    "IMITATION_LOSSES",
    "js_divergence_loss",
    "kl_divergence_loss",
    "nll_loss",
    "reverse_kl_divergence_loss",
    "weighted_nll_loss",
]
