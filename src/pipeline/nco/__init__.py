"""Reinforcement-learning training of the NCO policies (plain torch; Lightning optional).

Adapted from WSmart-Route ``logic/src/pipeline/learning`` (``common`` and ``core/reinforce.py``). Every module
of this package is imported by :func:`load_all`; algorithm modules register with
:func:`~src.pipeline.nco.registry.register_nco_algorithm`, so adding an algorithm (POMO, PPO, ...) means adding a
file.

Attributes:
    REINFORCE: REINFORCE with a baseline.
    Baseline, get_baseline: Baselines (``none``, ``exponential``, ``mean``, ``pomo``, ``rollout``, ``critic``,
        ``shared``; :class:`WarmupBaseline` wraps one).
    RewardScaler, BatchRewardScaler: Advantage scaling.
    evaluate_policy, optimality_gap: Evaluation.
    load_all, get_algorithm, list_algorithms: Algorithm discovery.
    GFACS, A2C, ImitationLearning, AdaptiveImitation, ClippedSurrogateTrainer, DRGRPO, GSPO, SAPO, GDPO:
        Further trainers (also reachable through :func:`get_algorithm`).
    PBRSShaper, PBRSMixin: Potential-based reward shaping.

Example:
    >>> from src.pipeline.nco import REINFORCE
    >>> algo = REINFORCE(env, policy, baseline="rollout")
    >>> algo.fit(epochs=1, train_size=1024, batch_size=64)
"""

from __future__ import annotations

import importlib
import logging
import pkgutil
from typing import Any

from ...exceptions import ConfigurationError
from .a2c import A2C
from .adaptive_imitation import AdaptiveImitation
from .baselines import (
    Baseline,
    CriticBaseline,
    ExponentialBaseline,
    MeanBaseline,
    NoBaseline,
    POMOBaseline,
    RolloutBaseline,
    SharedBaseline,
    WarmupBaseline,
    get_baseline,
)
from .clipped_surrogate import ClippedSurrogateTrainer
from .data import BaselineDataset, TensorDictDataset, iterate_batches
from .dr_grpo import DRGRPO
from .epoch import compute_validation_metrics, prepare_epoch, regenerate_dataset
from .evaluate import EVAL_STRATEGIES, evaluate_policy, optimality_gap
from .gdpo import GDPO
from .gfacs import GFACS, log_pb_uniform
from .gspo import GSPO
from .imitation import ImitationLearning
from .optim import build_lr_scheduler, build_optimizer
from .pbrs import PBRSMixin, PBRSShaper
from .registry import NCO_ALGORITHM_REGISTRY, NCO_BASELINE_REGISTRY, register_nco_algorithm, register_nco_baseline
from .reinforce import REINFORCE, align_baseline
from .reward_scaler import BatchRewardScaler, RewardScaler
from .sapo import SAPO

logger = logging.getLogger(__name__)

_FAILED: dict[str, str] = {}
_LOADED = False


def load_all() -> dict[str, str]:
    """Import every module of :mod:`src.pipeline.nco` so their registrations run.

    Returns:
        Module name -> import error, for modules that failed (e.g. ``lightning_module`` without Lightning).
    """
    global _LOADED
    if not _LOADED:
        for info in pkgutil.iter_modules(__path__):
            try:
                importlib.import_module(f"{__name__}.{info.name}")
            except ImportError as exc:
                _FAILED[info.name] = f"{type(exc).__name__}: {exc}"
                logger.warning("src.pipeline.nco: module %r not loaded (%s)", info.name, _FAILED[info.name])
        _LOADED = True
    return dict(_FAILED)


def list_algorithms() -> list[str]:
    """Registered algorithm names.

    Returns:
        Sorted names.
    """
    load_all()
    return NCO_ALGORITHM_REGISTRY.list_available()


def get_algorithm(name: str, **kwargs: Any) -> Any:
    """Build the algorithm registered as ``name``.

    Args:
        name: Algorithm name (e.g. ``"reinforce"``).
        kwargs: Constructor arguments (``env``, ``policy``, ``baseline``, ...).

    Returns:
        The algorithm.

    Raises:
        ConfigurationError: For an unknown name.
    """
    load_all()
    key = name.lower()
    if key not in NCO_ALGORITHM_REGISTRY.list_available():
        raise ConfigurationError(f"Unknown NCO algorithm {name!r}. Available: {list_algorithms()}")
    return NCO_ALGORITHM_REGISTRY.get(key)(**kwargs)


__all__ = [
    "A2C",
    "DRGRPO",
    "EVAL_STRATEGIES",
    "GDPO",
    "GFACS",
    "GSPO",
    "NCO_ALGORITHM_REGISTRY",
    "NCO_BASELINE_REGISTRY",
    "REINFORCE",
    "SAPO",
    "AdaptiveImitation",
    "Baseline",
    "BaselineDataset",
    "BatchRewardScaler",
    "ClippedSurrogateTrainer",
    "CriticBaseline",
    "ExponentialBaseline",
    "ImitationLearning",
    "MeanBaseline",
    "NoBaseline",
    "PBRSMixin",
    "PBRSShaper",
    "POMOBaseline",
    "RewardScaler",
    "RolloutBaseline",
    "SharedBaseline",
    "TensorDictDataset",
    "WarmupBaseline",
    "align_baseline",
    "build_lr_scheduler",
    "build_optimizer",
    "compute_validation_metrics",
    "evaluate_policy",
    "get_algorithm",
    "get_baseline",
    "iterate_batches",
    "list_algorithms",
    "load_all",
    "log_pb_uniform",
    "optimality_gap",
    "prepare_epoch",
    "regenerate_dataset",
    "register_nco_algorithm",
    "register_nco_baseline",
]
