"""Contextual bandit over a fixed set of reward-weight configurations.

Adapted from WSmart-Route ``logic/src/pipeline/learning/meta/contextual_bandits.py``. Each arm is one weight
configuration: the initial weights, plus configurations drawn uniformly from ``weight_ranges`` (seeded). The arm is
chosen by UCB (on the per-context sliding-window mean reward), Thompson sampling (Beta posteriors fed with the
reward mapped to ``[0, 1]`` by ``(reward + 10) / 20``, upstream's placeholder normalisation) or epsilon-greedy.

Differences from upstream: the waste-specific compatibility helpers ``_get_context_features`` (fill levels and
overflows of a dataset), ``set_max_feature_values`` (a no-op) and the ``dataset`` argument of
``get_current_weights`` are not ported. Selected arm indices are plain ``int``. A bandit without initial weights
and without ranges raises :class:`~src.exceptions.ConfigurationError` (upstream held a ``None`` arm).

Attributes:
    WeightContextualBandit: The bandit strategy (registered as ``"bandit"``).

Example:
    >>> bandit = WeightContextualBandit(initial_weights={"a": 1.0}, weight_ranges={"a": (0.0, 2.0)}, seed=0)
    >>> weights = bandit.propose_weights({"level": 1})
    >>> bandit.feedback(reward=1.0, metrics={})
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from typing import Any

import numpy as np

from ....exceptions import ConfigurationError
from .weight_strategy import WeightAdjustmentStrategy

ContextKey = tuple[tuple[str, Any], ...]


class WeightContextualBandit(WeightAdjustmentStrategy):
    """Contextual bandit selecting among weight configurations.

    Attributes:
        seed: Seed of :attr:`rng` and :attr:`np_rng`.
        rng: Python RNG (config generation, UCB tie start, epsilon-greedy).
        np_rng: NumPy RNG (Thompson sampling).
        num_days: Horizon (informational, as upstream).
        weight_ranges: Weight name -> ``(low, high)`` sampling range.
        weight_configs: The arms.
        num_configs: Number of arms.
        context_features: Context feature names (informational).
        features_aggregation: Feature aggregation (informational).
        exploration_strategy: ``"ucb"``, ``"thompson_sampling"`` or anything else for epsilon-greedy.
        exploration_factor: UCB factor or epsilon.
        alpha, beta: Beta posterior parameters per arm.
        trials: Pulls per arm.
        total_trials: Total pulls.
        rewards: Unused reward store (kept from upstream).
        window_size: Sliding window of the per-context rewards.
        current_config_idx: Index of the current arm.
        current_config: The current arm.
        contexts: Contexts seen.
        context_rewards: Context key -> arm -> recent rewards.
        history: Selection history (upstream filled it from the waste-specific dataset path, not ported).
    """

    def __init__(
        self,
        num_days: int = 10,
        initial_weights: dict[str, float] | None = None,
        context_features: list[str] | None = None,
        features_aggregation: str = "avg",
        exploration_strategy: str = "ucb",
        exploration_factor: float = 0.5,
        num_weight_configs: int = 10,
        weight_ranges: dict[str, tuple[float, float]] | None = None,
        window_size: int = 20,
        seed: int = 42,
        **kwargs: Any,
    ) -> None:
        """Build the arms.

        Args:
            num_days: Horizon (informational).
            initial_weights: First arm.
            context_features: Context feature names (informational).
            features_aggregation: ``"avg"`` or ``"sum"`` (informational).
            exploration_strategy: ``"ucb"``, ``"thompson_sampling"`` or ``"epsilon_greedy"``.
            exploration_factor: UCB factor or epsilon.
            num_weight_configs: Number of arms when ``weight_ranges`` is given.
            weight_ranges: Weight name -> ``(low, high)``.
            window_size: Sliding window of the per-context rewards.
            seed: Seed.
            kwargs: Ignored (shared strategy arguments such as ``lr`` or ``device``).

        Raises:
            ConfigurationError: Without initial weights and without ranges.
        """
        self.seed = seed
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)

        self.num_days = num_days
        self.weight_ranges = weight_ranges
        self.weight_configs = self._generate_weight_configs(initial_weights, num_weight_configs)
        self.num_configs = len(self.weight_configs)

        self.context_features = context_features or []
        self.features_aggregation = features_aggregation
        self.exploration_strategy = exploration_strategy
        self.exploration_factor = exploration_factor

        self.alpha = np.ones(self.num_configs)
        self.beta = np.ones(self.num_configs)
        self.trials = np.zeros(self.num_configs)
        self.total_trials = 0

        self.rewards: dict[Any, list[float]] = defaultdict(list)
        self.window_size = window_size

        self.current_config_idx = 0
        self.current_config = self.weight_configs[0]

        self.contexts: list[dict[str, Any]] = []
        self.context_rewards: dict[ContextKey, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
        self.history: list[dict[str, Any]] = []

    def update(self, reward: float, metrics: Any, context: dict[str, Any] | None = None) -> dict[str, list[float]]:
        """Record a context (optional) and the feedback.

        Args:
            reward: Observed reward.
            metrics: Observed metrics.
            context: Context of the pull.

        Returns:
            ``{"trials": pulls per arm}``.
        """
        if context:
            self.contexts.append(context)
        self.feedback(reward, metrics)
        return {"trials": self.trials.tolist()}

    def propose_weights(self, context: dict[str, Any] | None = None) -> dict[str, float]:
        """Select an arm for ``context`` (without a context the current arm is kept).

        Args:
            context: Context features (hashable values).

        Returns:
            The selected weight configuration.
        """
        if context is None:
            return self.current_config
        context_key = self._context_to_key(context)
        self.contexts.append(context)
        if self.exploration_strategy == "ucb":
            selected_idx = self._select_ucb(context_key)
        elif self.exploration_strategy == "thompson_sampling":
            selected_idx = self._select_thompson_sampling(context_key)
        else:
            selected_idx = self._select_epsilon_greedy(context_key)
        self.current_config_idx = selected_idx
        self.current_config = self.weight_configs[selected_idx]
        return self.current_config

    def feedback(self, reward: float, metrics: Any, time_index: int | None = None, step: int | None = None) -> None:
        """Update the statistics of the current arm.

        Args:
            reward: Observed reward.
            metrics: Unused.
            time_index: Unused.
            step: Unused.
        """
        context = self.contexts[-1] if self.contexts else None
        context_key = self._context_to_key(context) if context else None
        if context_key:
            window = self.context_rewards[context_key][self.current_config_idx]
            window.append(reward)
            if len(window) > self.window_size:
                window.pop(0)

        self.trials[self.current_config_idx] += 1
        self.total_trials += 1

        norm_reward = max(0.0, min(1.0, (reward + 10) / 20))
        self.alpha[self.current_config_idx] += norm_reward
        self.beta[self.current_config_idx] += 1 - norm_reward

    def get_current_weights(self) -> dict[str, float]:
        """The current arm.

        Returns:
            Weight name -> value.
        """
        return self.current_config

    def _generate_weight_configs(
        self, initial_weights: dict[str, float] | None, num_configs: int
    ) -> list[dict[str, float]]:
        """The initial weights plus uniform draws from :attr:`weight_ranges` up to ``num_configs`` arms.

        Args:
            initial_weights: First arm.
            num_configs: Target number of arms.

        Returns:
            The arms.

        Raises:
            ConfigurationError: When there is no arm.
        """
        configs: list[dict[str, float]] = []
        if initial_weights:
            configs.append(dict(initial_weights))
        if self.weight_ranges:
            components = list(self.weight_ranges.keys())
            while len(configs) < num_configs:
                configs.append(
                    {c: self.rng.uniform(self.weight_ranges[c][0], self.weight_ranges[c][1]) for c in components}
                )
        if not configs:
            raise ConfigurationError("WeightContextualBandit needs initial_weights or weight_ranges")
        return configs

    @staticmethod
    def _context_to_key(context: dict[str, Any]) -> ContextKey:
        """Hashable key of a context.

        Args:
            context: Context features.

        Returns:
            Sorted ``(name, value)`` pairs.
        """
        return tuple(sorted(context.items()))

    def _select_ucb(self, context_key: ContextKey) -> int:
        """UCB: window mean reward + ``factor * sqrt(log(total + 1) / (pulls + 1))`` (random first pull).

        Args:
            context_key: Context key.

        Returns:
            Arm index.
        """
        if self.total_trials == 0:
            return self.rng.randint(0, self.num_configs - 1)
        scores = np.zeros(self.num_configs)
        for i in range(self.num_configs):
            r_list = self.context_rewards[context_key][i]
            mean_r = float(np.mean(r_list)) if r_list else 0.0
            conf = self.exploration_factor * math.sqrt(math.log(self.total_trials + 1) / (self.trials[i] + 1))
            scores[i] = mean_r + conf
        return int(np.argmax(scores))

    def _select_thompson_sampling(self, context_key: ContextKey) -> int:
        """Thompson sampling from the Beta posteriors (context-free, as upstream).

        Args:
            context_key: Unused.

        Returns:
            Arm index.
        """
        samples = [self.np_rng.beta(self.alpha[i], self.beta[i]) for i in range(self.num_configs)]
        return int(np.argmax(samples))

    def _select_epsilon_greedy(self, context_key: ContextKey) -> int:
        """Random arm with probability epsilon, else the best window mean (unseen arms score -1e6).

        Args:
            context_key: Context key.

        Returns:
            Arm index.
        """
        if self.rng.random() < self.exploration_factor:
            return self.rng.randint(0, self.num_configs - 1)
        scores = [
            float(np.mean(self.context_rewards[context_key][i])) if self.context_rewards[context_key][i] else -1e6
            for i in range(self.num_configs)
        ]
        return int(np.argmax(scores))


__all__ = ["WeightContextualBandit"]
