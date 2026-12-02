"""Reward-weight adjustment with tabular temporal-difference learning over discretised weight configurations.

Adapted from WSmart-Route ``logic/src/pipeline/learning/meta/td_learning.py``. The state is the weight
configuration discretised into ``n_bins`` per weight. :meth:`CostWeightManager.propose_weights` either perturbs one
random weight by ``+-10 %`` of its range (probability ``epsilon``) or moves to the neighbour (``+-5 %`` of one
weight's range) with the highest value estimate; :meth:`CostWeightManager.feedback` applies
``V(s) <- V(s) + lr * (reward - V(s))`` to the proposed state and decays ``epsilon`` by 0.995.

Vocabulary changes of the default weights (values and bounds unchanged): ``w_waste`` -> ``w_collected``,
``w_overflows`` -> ``w_violations`` (``w_lost`` and ``w_length`` keep their names). Not ported: the
``update_weights`` compatibility shim (a sign rule keyed on the substring ``"waste"``, labelled a test hack
upstream).

Attributes:
    DEFAULT_WEIGHTS: Default weights.
    DEFAULT_BOUNDS: Default bounds.
    CostWeightManager: The TD strategy (registered as ``"tdl"``).

Example:
    >>> manager = CostWeightManager(seed=0)
    >>> weights = manager.propose_weights()
    >>> manager.feedback(reward=1.0, metrics=None)
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from typing import Any

from .weight_strategy import WeightAdjustmentStrategy

DEFAULT_WEIGHTS: dict[str, float] = {"w_lost": 1.0, "w_collected": 1.0, "w_length": 0.05, "w_violations": 5.0}
DEFAULT_BOUNDS: dict[str, tuple[float, float]] = {
    "w_lost": (0.0, 10.0),
    "w_collected": (0.0, 10.0),
    "w_length": (0.0, 1.0),
    "w_violations": (0.0, 20.0),
}


class CostWeightManager(WeightAdjustmentStrategy):
    """Tabular TD(0) weight manager.

    Attributes:
        lr: Value step size.
        learning_rate: Same as :attr:`lr` (upstream kept both).
        gamma: Discount factor (stored; the update is the one-step ``reward - V`` rule, as upstream).
        epsilon: Exploration probability (decays by 0.995 per feedback).
        n_bins: Bins per weight.
        expected_reward: Exponential moving average of the rewards (0.9 / 0.1).
        weights: Current weights.
        weight_bounds: Weight name -> ``(low, high)``.
        values: Discretised state -> value.
        last_state: State of the last proposal.
        last_val: Unused (kept from upstream).
        history: Feedback log.
        seed: Seed of :attr:`rng`.
        rng: Python RNG.
    """

    def __init__(
        self,
        initial_weights: dict[str, float] | None = None,
        learning_rate: float = 0.1,
        gamma: float = 0.9,
        epsilon: float = 0.1,
        n_bins: int = 20,
        weight_bounds: dict[str, tuple[float, float]] | None = None,
        seed: int = 42,
        weight_ranges: Sequence[float] | None = None,
        **kwargs: Any,
    ) -> None:
        """Build the manager.

        Args:
            initial_weights: Initial weights (default :data:`DEFAULT_WEIGHTS`).
            learning_rate: Value step size.
            gamma: Discount factor.
            epsilon: Exploration probability.
            n_bins: Bins per weight.
            weight_bounds: Weight name -> ``(low, high)`` (default :data:`DEFAULT_BOUNDS`; missing weights get
                ``(0, 10)``).
            seed: Seed.
            weight_ranges: ``[low, high]`` applied to every weight (overrides ``weight_bounds``; upstream's list
                form of ``weight_ranges``).
            kwargs: Ignored (shared strategy arguments such as ``lr`` or ``device``).
        """
        self.lr = learning_rate
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.epsilon = epsilon
        self.n_bins = n_bins
        self.expected_reward: float | None = None

        if initial_weights and isinstance(initial_weights, Mapping):
            self.weights: dict[str, float] = dict(initial_weights)
        else:
            self.weights = dict(DEFAULT_WEIGHTS)

        if weight_ranges is not None and not isinstance(weight_ranges, Mapping):
            low, high = float(weight_ranges[0]), float(weight_ranges[1])
            self.weight_bounds: dict[str, tuple[float, float]] = {k: (low, high) for k in self.weights}
        else:
            self.weight_bounds = dict(weight_bounds) if weight_bounds else dict(DEFAULT_BOUNDS)
        for key in self.weights:
            if key not in self.weight_bounds:
                self.weight_bounds[key] = (0.0, 10.0)

        self.values: dict[tuple[int, ...], float] = {}
        self.last_state: tuple[int, ...] | None = None
        self.last_val = 0.0
        self.history: list[dict[str, Any]] = []
        self.seed = seed
        self.rng = random.Random(seed)

    def get_current_weights(self) -> dict[str, float]:
        """Copy of the current weights.

        Returns:
            Weight name -> value.
        """
        return self.weights.copy()

    def propose_weights(self, context: dict[str, Any] | None = None) -> dict[str, float]:
        """Explore (random +-10 % move) or move to the best-valued neighbour (+-5 % of one weight).

        Args:
            context: Unused.

        Returns:
            The new weights.
        """
        if self.rng.random() < self.epsilon:
            action_key = self.rng.choice(list(self.weights.keys()))
            low, high = self.weight_bounds[action_key]
            self._apply_change(action_key, self.rng.choice([-0.1, 0.1]) * (high - low))
        else:
            best_neighbor = self.weights.copy()
            best_val = -float("inf")
            found_better = False
            for key in self.weights:
                low, high = self.weight_bounds[key]
                step = (high - low) * 0.05
                for sign in (-1, 1):
                    test_weights = self.weights.copy()
                    test_weights[key] = max(low, min(high, test_weights[key] + sign * step))
                    v_est = self.values.get(self._discretize(test_weights), 0.0)
                    if v_est > best_val:
                        best_val = v_est
                        best_neighbor = test_weights
                        found_better = True
            if found_better:
                self.weights = best_neighbor
        self.last_state = self._discretize(self.weights)
        return self.weights

    def feedback(self, reward: float, metrics: Any, time_index: int | None = None, step: int | None = None) -> None:
        """TD(0) update of the last proposed state.

        Args:
            reward: Observed reward.
            metrics: Unused.
            time_index: Unused.
            step: Unused.
        """
        if self.expected_reward is None:
            self.expected_reward = reward
        else:
            self.expected_reward = 0.9 * self.expected_reward + 0.1 * reward
        if self.last_state is None:
            return
        current_val = self.values.get(self.last_state, 0.0)
        new_val = current_val + self.lr * (reward - current_val)
        self.values[self.last_state] = new_val
        self.history.append(
            {"state": self.last_state, "reward": reward, "value": new_val, "weights": self.weights.copy()}
        )
        self.epsilon *= 0.995

    def _discretize(self, weights: Mapping[str, float]) -> tuple[int, ...]:
        """Bin index of every weight (keys sorted).

        Args:
            weights: Weights.

        Returns:
            The discretised state.
        """
        indices = []
        for key in sorted(weights.keys()):
            low, high = self.weight_bounds[key]
            norm = max(0.0, min(1.0, (weights[key] - low) / (high - low + 1e-8)))
            indices.append(int(norm * self.n_bins))
        return tuple(indices)

    def _apply_change(self, key: str, delta: float) -> None:
        """Add ``delta`` to a weight, clipped to its bounds.

        Args:
            key: Weight name.
            delta: Change.
        """
        low, high = self.weight_bounds[key]
        self.weights[key] = max(low, min(high, self.weights[key] + delta))

    def state_dict(self) -> dict[str, Any]:
        """Checkpoint state.

        Returns:
            ``values``, ``weights`` and ``epsilon``.
        """
        return {"values": self.values, "weights": self.weights, "epsilon": self.epsilon}

    def load_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        """Restore :meth:`state_dict`.

        Args:
            state_dict: Checkpoint state.
        """
        self.values = state_dict["values"]
        self.weights = state_dict["weights"]
        self.epsilon = state_dict.get("epsilon", self.epsilon)


__all__ = ["DEFAULT_BOUNDS", "DEFAULT_WEIGHTS", "CostWeightManager"]
