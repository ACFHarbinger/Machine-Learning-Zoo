"""Registry of the reward-weight adjustment strategies.

Adapted from WSmart-Route ``logic/src/pipeline/learning/meta/registry.py`` (same names). An unknown name raises
:class:`~src.exceptions.ConfigurationError` (upstream ``ValueError``).

Attributes:
    META_STRATEGY_REGISTRY: Name -> strategy class (``rnn``, ``rwa``, ``bandit``, ``morl``, ``tdl``, ``hypernet``).
    get_meta_strategy: Build a strategy by name.

Example:
    >>> strategy = get_meta_strategy("tdl", seed=0)
"""

from __future__ import annotations

from typing import Any

from ....exceptions import ConfigurationError
from .contextual_bandits import WeightContextualBandit
from .hypernet_strategy import HyperNetworkStrategy
from .multi_objective import MORLWeightOptimizer
from .td_learning import CostWeightManager
from .weight_optimizer import RewardWeightOptimizer
from .weight_strategy import WeightAdjustmentStrategy

META_STRATEGY_REGISTRY: dict[str, type[WeightAdjustmentStrategy]] = {
    "rnn": RewardWeightOptimizer,
    "rwa": RewardWeightOptimizer,
    "bandit": WeightContextualBandit,
    "morl": MORLWeightOptimizer,
    "tdl": CostWeightManager,
    "hypernet": HyperNetworkStrategy,
}


def get_meta_strategy(name: str, **kwargs: Any) -> WeightAdjustmentStrategy:
    """Build the strategy registered as ``name`` (case-insensitive).

    Args:
        name: Strategy name.
        kwargs: Constructor arguments (every strategy ignores the arguments it does not use).

    Returns:
        The strategy.

    Raises:
        ConfigurationError: For an unknown name.
    """
    strategy_cls = META_STRATEGY_REGISTRY.get(name.lower())
    if strategy_cls is None:
        raise ConfigurationError(f"Unknown meta strategy {name!r}. Available: {sorted(META_STRATEGY_REGISTRY)}")
    return strategy_cls(**kwargs)


__all__ = ["META_STRATEGY_REGISTRY", "get_meta_strategy"]
