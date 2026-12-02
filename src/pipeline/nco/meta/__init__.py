"""Meta-learning for the NCO pipeline: reward-weight strategies, bi-level meta-RL and hierarchical RL.

Adapted from WSmart-Route ``logic/src/pipeline/learning/meta`` (``hrl_irp`` is not ported: it is tied to the
multi-period inventory-routing problem). Importing this package registers the NCO algorithms ``"meta_rl"`` and
``"hrl"`` (it is imported by :func:`src.pipeline.nco.load_all`).

Attributes:
    WeightAdjustmentStrategy: Strategy interface.
    WeightContextualBandit, CostWeightManager, RewardWeightOptimizer, HyperNetworkStrategy, MORLWeightOptimizer:
        The strategies.
    ParetoFront, ParetoSolution: Multi-objective helpers.
    META_STRATEGY_REGISTRY, get_meta_strategy: Strategy registry.
    MetaRLTrainer: Bi-level trainer (``"meta_rl"``).
    HRLTrainer: Manager-worker PPO trainer (``"hrl"``).

Example:
    >>> from src.pipeline.nco.meta import get_meta_strategy
    >>> strategy = get_meta_strategy("bandit", initial_weights={"collection": 10.0, "cost": 1.0})
"""

from __future__ import annotations

from .contextual_bandits import WeightContextualBandit
from .hrl import HRLTrainer
from .hypernet_strategy import HyperNetworkStrategy
from .module import DEFAULT_INITIAL_WEIGHTS, DEFAULT_WEIGHT_ATTRIBUTES, MetaRLTrainer
from .multi_objective import MORLWeightOptimizer, ParetoFront, ParetoSolution, calculate_objectives
from .registry import META_STRATEGY_REGISTRY, get_meta_strategy
from .td_learning import CostWeightManager
from .weight_optimizer import RewardWeightOptimizer
from .weight_strategy import WeightAdjustmentStrategy

__all__ = [
    "DEFAULT_INITIAL_WEIGHTS",
    "DEFAULT_WEIGHT_ATTRIBUTES",
    "META_STRATEGY_REGISTRY",
    "CostWeightManager",
    "HRLTrainer",
    "HyperNetworkStrategy",
    "MORLWeightOptimizer",
    "MetaRLTrainer",
    "ParetoFront",
    "ParetoSolution",
    "RewardWeightOptimizer",
    "WeightAdjustmentStrategy",
    "WeightContextualBandit",
    "calculate_objectives",
    "get_meta_strategy",
]
