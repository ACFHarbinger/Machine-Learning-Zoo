"""Bi-level meta-RL: a weight strategy tunes the environment's reward weights while an inner algorithm trains.

Adapted from WSmart-Route ``logic/src/pipeline/learning/meta/module.py`` (``MetaRLModule``, a Lightning module).
Every :meth:`MetaRLTrainer.train_step` runs one inner step of the wrapped algorithm (e.g.
:class:`~src.pipeline.nco.REINFORCE`), feeds the batch's mean reward and metrics to the strategy, asks it for new
weights and writes them onto the environment (duck typing: an attribute is set only if the env has it).

Differences from upstream:

* Plain torch, registered as the NCO algorithm ``"meta_rl"`` (upstream: a ``pl.LightningModule`` with manual
  optimisation); the inner algorithm keeps its own optimiser.
* Upstream read ``agent.last_out``; the zoo's REINFORCE has no such attribute, so the trainer records the inner
  rollout's output and reads the final state: ``collection`` is the collected prize or demand
  (``current_total_prize``, ``cur_total_prize`` or ``collected``) and ``cost`` the route length (``tour_length``),
  both batch means. The strategy receives the mapping ``{"collection", "cost", "collected", "length"}`` (both
  vocabularies, so every strategy finds its keys) instead of upstream's list ``[collection, cost]`` (which the RNN
  and MORL strategies could not consume).
* The weight -> env attribute mapping is the argument ``weight_attributes`` (default upstream's
  ``collection -> collection_reward``, ``cost -> cost_weight`` translated to the zoo vocabulary:
  ``collection -> revenue``, ``cost -> cost_weight``). Of the shipped envs only the base profit objective of
  :class:`~src.envs.routing.routing.RoutingEnv` reads ``revenue`` / ``cost_weight``; TSP, CVRP, OP and PCTSP define
  their own rewards, so on them the weights are set but do not change the reward.
* ``initial_weights`` is an argument (upstream fixed ``{"collection": 10.0, "cost": 1.0}``, kept as the default).
  The unused ``problem`` argument is dropped.

Attributes:
    MetaRLTrainer: The bi-level trainer (registered as ``"meta_rl"``).

Example:
    >>> algo = REINFORCE(env, policy, baseline="exponential")
    >>> meta = MetaRLTrainer(algo, strategy="tdl")
    >>> metrics = meta.train_step(env.generator(batch_size=[8]))
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

import torch
from tensordict import TensorDictBase

from ....models.nco.weight_adjustment_rnn import WeightAdjustmentRNN
from ..registry import register_nco_algorithm
from .registry import get_meta_strategy

DEFAULT_INITIAL_WEIGHTS: dict[str, float] = {"collection": 10.0, "cost": 1.0}
DEFAULT_WEIGHT_ATTRIBUTES: dict[str, str] = {"collection": "revenue", "cost": "cost_weight"}
_COLLECTION_KEYS = ("current_total_prize", "cur_total_prize", "collected")


def _batch_mean(td: TensorDictBase | None, keys: tuple[str, ...]) -> float:
    """Mean of the first of ``keys`` present in ``td`` (0 when none is).

    Args:
        td: Final state or None.
        keys: Candidate keys.

    Returns:
        The mean.
    """
    if td is None:
        return 0.0
    for key in keys:
        if key in td:
            return float(cast(torch.Tensor, td[key]).float().mean())
    return 0.0


@register_nco_algorithm("meta_rl")
class MetaRLTrainer:
    """Inner algorithm + outer weight strategy.

    Attributes:
        agent: Inner algorithm (``train_step(batch) -> metrics`` with ``reward``, ``rollout``, ``env``).
        env: The agent's environment.
        meta_strategy: The weight strategy.
        initial_weights: Initial weights.
        weight_attributes: Weight name -> env attribute.
        last_out: Output of the last inner rollout.
    """

    def __init__(
        self,
        agent: Any,
        strategy: str = "rnn",
        meta_lr: float = 1e-3,
        history_length: int = 10,
        hidden_size: int = 64,
        initial_weights: dict[str, float] | None = None,
        weight_attributes: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> None:
        """Build the strategy and hook the agent's rollout.

        Args:
            agent: Inner algorithm.
            strategy: Strategy name (``rnn``, ``rwa``, ``bandit``, ``morl``, ``tdl``, ``hypernet``).
            meta_lr: Strategy learning rate.
            history_length: History length of the RNN strategy.
            hidden_size: Hidden size of the RNN strategy.
            initial_weights: Initial weights (default :data:`DEFAULT_INITIAL_WEIGHTS`).
            weight_attributes: Weight name -> env attribute (default :data:`DEFAULT_WEIGHT_ATTRIBUTES`).
            kwargs: Extra strategy arguments (``seed``, ``weight_ranges``, ...).
        """
        self.agent = agent
        self.env = agent.env
        self.initial_weights = dict(initial_weights) if initial_weights is not None else dict(DEFAULT_INITIAL_WEIGHTS)
        self.weight_attributes = (
            dict(weight_attributes) if weight_attributes is not None else dict(DEFAULT_WEIGHT_ATTRIBUTES)
        )
        device = getattr(agent, "device", "cpu")
        strategy_kwargs: dict[str, Any] = {
            "model_class": WeightAdjustmentRNN,
            "initial_weights": self.initial_weights,
            "history_length": history_length,
            "hidden_size": hidden_size,
            "lr": meta_lr,
            "device": str(device),
            "meta_optimizer": "adam",
            **kwargs,
        }
        self.meta_strategy = get_meta_strategy(strategy, **strategy_kwargs)
        self.last_out: dict[str, Any] | None = None
        self._inner_rollout: Callable[..., dict[str, Any]] = agent.rollout
        agent.rollout = self._recording_rollout

    def _recording_rollout(self, td: TensorDictBase, phase: str = "train") -> dict[str, Any]:
        """The agent's rollout, keeping its output in :attr:`last_out`.

        Args:
            td: Reset state.
            phase: Phase.

        Returns:
            The rollout output.
        """
        out = self._inner_rollout(td, phase)
        if phase == "train":
            self.last_out = out
        return out

    def train_step(self, batch: TensorDictBase) -> dict[str, float]:
        """Inner step, strategy feedback and proposal, env update.

        Args:
            batch: Instances.

        Returns:
            The inner metrics plus ``meta/reward``, ``meta/collection``, ``meta/cost`` and ``meta/weight_<name>``.
        """
        metrics = dict(self.agent.train_step(batch))
        reward = float(metrics["reward"])
        final = cast(TensorDictBase | None, self.last_out.get("td") if self.last_out is not None else None)
        collection = _batch_mean(final, _COLLECTION_KEYS)
        cost = _batch_mean(final, ("tour_length",))
        self.meta_strategy.feedback(
            reward, {"collection": collection, "cost": cost, "collected": collection, "length": cost}
        )
        metrics["meta/reward"] = reward
        metrics["meta/collection"] = collection
        metrics["meta/cost"] = cost
        for name, value in self.meta_strategy.propose_weights().items():
            attr = self.weight_attributes.get(name)
            if attr is not None and hasattr(self.env, attr):
                setattr(self.env, attr, float(value))
            metrics[f"meta/weight_{name}"] = float(value)
        return metrics

    def validate(self, data: Any, **kwargs: Any) -> dict[str, Any]:
        """The inner algorithm's validation.

        Args:
            data: Instances.
            kwargs: Validation options.

        Returns:
            Evaluation results.
        """
        return cast(dict[str, Any], self.agent.validate(data, **kwargs))


__all__ = ["DEFAULT_INITIAL_WEIGHTS", "DEFAULT_WEIGHT_ATTRIBUTES", "MetaRLTrainer"]
