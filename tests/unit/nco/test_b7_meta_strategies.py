"""Tests of the generic meta strategies (bandit, TD, MORL + Pareto helpers), their registry and MetaRLTrainer."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
import torch
from src.envs.routing import get_env
from src.exceptions import ConfigurationError
from src.pipeline.nco import REINFORCE, get_algorithm
from src.pipeline.nco.meta import (
    META_STRATEGY_REGISTRY,
    CostWeightManager,
    HyperNetworkStrategy,
    MetaRLTrainer,
    MORLWeightOptimizer,
    ParetoFront,
    ParetoSolution,
    RewardWeightOptimizer,
    WeightAdjustmentStrategy,
    WeightContextualBandit,
    calculate_objectives,
    get_meta_strategy,
)

from .tiny_models import tiny_policy

WEIGHTS = {"collection": 10.0, "cost": 1.0}
RANGES = {"collection": (5.0, 15.0), "cost": (0.5, 2.0)}


@pytest.fixture(autouse=True, scope="module")
def _single_torch_thread() -> Iterator[None]:
    """Run this module's tiny models on one intra-op thread."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


class TestRegistry:
    """Strategy lookup by name."""

    @pytest.mark.parametrize(
        ("name", "cls"),
        [
            ("rnn", RewardWeightOptimizer),
            ("rwa", RewardWeightOptimizer),
            ("bandit", WeightContextualBandit),
            ("morl", MORLWeightOptimizer),
            ("tdl", CostWeightManager),
            ("hypernet", HyperNetworkStrategy),
        ],
    )
    def test_lookup_with_the_shared_kwargs(self, name: str, cls: type) -> None:
        # MetaRLTrainer passes the same kwargs to every strategy; each must accept them.
        shared: dict[str, Any] = {"initial_weights": dict(WEIGHTS), "hidden_size": 8, "lr": 1e-3, "device": "cpu"}
        strategy = get_meta_strategy(name.upper(), **shared)
        assert isinstance(strategy, cls) and isinstance(strategy, WeightAdjustmentStrategy)
        assert META_STRATEGY_REGISTRY[name] is cls
        assert set(strategy.get_current_weights()) == set(WEIGHTS)

    def test_unknown(self) -> None:
        with pytest.raises(ConfigurationError):
            get_meta_strategy("no_such_strategy")


class TestContextualBandit:
    """UCB, Thompson sampling and epsilon-greedy arm selection."""

    def test_arms(self) -> None:
        bandit = WeightContextualBandit(initial_weights=WEIGHTS, weight_ranges=RANGES, num_weight_configs=6, seed=0)
        assert bandit.num_configs == 6 and bandit.weight_configs[0] == WEIGHTS
        for config in bandit.weight_configs[1:]:
            assert all(RANGES[k][0] <= v <= RANGES[k][1] for k, v in config.items())
        with pytest.raises(ConfigurationError):
            WeightContextualBandit()

    def test_without_context_the_arm_is_kept(self) -> None:
        bandit = WeightContextualBandit(initial_weights=WEIGHTS, weight_ranges=RANGES, seed=0)
        assert bandit.propose_weights() is bandit.weight_configs[0]

    @pytest.mark.parametrize("strategy", ["ucb", "thompson_sampling", "epsilon_greedy"])
    def test_learns_the_best_arm(self, strategy: str) -> None:
        bandit = WeightContextualBandit(
            initial_weights=WEIGHTS,
            weight_ranges=RANGES,
            num_weight_configs=4,
            exploration_strategy=strategy,
            exploration_factor=0.1,
            seed=0,
        )
        context = {"level": 1}
        picks = []
        for _ in range(200):
            bandit.propose_weights(context)
            picks.append(bandit.current_config_idx)
            bandit.feedback(reward=5.0 if bandit.current_config_idx == 2 else -5.0, metrics={})
        assert all(isinstance(i, int) for i in picks)
        assert picks[-50:].count(2) >= 40
        assert bandit.total_trials == 200 and bandit.trials.sum() == 200

    def test_sliding_window_and_update(self) -> None:
        bandit = WeightContextualBandit(initial_weights=WEIGHTS, window_size=3, seed=0)
        for r in range(5):
            out = bandit.update(float(r), {}, context={"c": 0})
        assert bandit.context_rewards[(("c", 0),)][0] == [2.0, 3.0, 4.0]
        assert out["trials"] == [5.0]

    def test_seeded_determinism(self) -> None:
        runs = []
        for _ in range(2):
            bandit = WeightContextualBandit(
                initial_weights=WEIGHTS, weight_ranges=RANGES, exploration_strategy="thompson_sampling", seed=3
            )
            seq = []
            for t in range(20):
                seq.append(bandit.propose_weights({"t": t % 2}))
                bandit.feedback(float(t % 3), {})
            runs.append(seq)
        assert runs[0] == runs[1]


class TestTDWeightManager:
    """Tabular TD(0) weight manager."""

    def test_default_vocabulary(self) -> None:
        manager = CostWeightManager(seed=0)
        assert set(manager.get_current_weights()) == {"w_lost", "w_collected", "w_length", "w_violations"}

    def test_weights_stay_in_bounds_and_values_learn(self) -> None:
        manager = CostWeightManager(initial_weights=dict(WEIGHTS), weight_ranges=[0.0, 20.0], epsilon=0.3, seed=0)
        manager.feedback(1.0, None)  # before any proposal: only the reward average moves
        assert manager.values == {} and manager.expected_reward == 1.0
        for _ in range(30):
            weights = manager.propose_weights()
            manager.feedback(reward=-abs(weights["collection"] - 12.0), metrics=None)
        assert all(0.0 <= v <= 20.0 for v in manager.get_current_weights().values())
        assert len(manager.history) == 30 and manager.values
        assert manager.epsilon == pytest.approx(0.3 * 0.995**30)

    def test_greedy_moves_to_the_best_valued_neighbour(self) -> None:
        manager = CostWeightManager(initial_weights={"a": 5.0}, weight_bounds={"a": (0.0, 10.0)}, epsilon=0.0)
        manager.values[manager._discretize({"a": 5.5})] = 1.0
        assert manager.propose_weights()["a"] == pytest.approx(5.5)

    def test_state_dict_round_trip(self) -> None:
        manager = CostWeightManager(seed=0)
        manager.propose_weights()
        manager.feedback(1.0, None)
        other = CostWeightManager(seed=1)
        other.load_state_dict(manager.state_dict())
        assert other.values == manager.values and other.get_current_weights() == manager.get_current_weights()

    def test_seeded_determinism(self) -> None:
        runs = []
        for _ in range(2):
            manager = CostWeightManager(epsilon=0.5, seed=7)
            seq = []
            for t in range(15):
                seq.append(dict(manager.propose_weights()))
                manager.feedback(float(t % 4), None)
            runs.append(seq)
        assert runs[0] == runs[1]


class TestMultiObjective:
    """Pareto helpers and the MORL optimiser."""

    def test_dominance(self) -> None:
        a = ParetoSolution({}, {"efficiency": 2.0, "violation_rate": 0.1}, 1.0)
        b = ParetoSolution({}, {"efficiency": 1.0, "violation_rate": 0.2}, 0.0)
        c = ParetoSolution({}, {"efficiency": 3.0, "violation_rate": 0.5}, 0.0)
        assert a.dominates(b) and not b.dominates(a)
        assert not a.dominates(c) and not c.dominates(a)
        assert not a.dominates(a)

    def test_front_keeps_only_non_dominated_and_is_bounded(self) -> None:
        front = ParetoFront(max_size=2)
        weak = ParetoSolution({}, {"efficiency": 1.0, "violation_rate": 0.5}, 0.0)
        assert front.add_solution(weak)
        assert front.add_solution(ParetoSolution({}, {"efficiency": 2.0, "violation_rate": 0.4}, 0.0))
        assert weak not in front.solutions
        assert not front.add_solution(ParetoSolution({}, {"efficiency": 0.5, "violation_rate": 0.9}, 0.0))
        front.add_solution(ParetoSolution({}, {"efficiency": 3.0, "violation_rate": 0.8}, 0.0))
        front.add_solution(ParetoSolution({}, {"efficiency": 0.1, "violation_rate": 0.0}, 0.0))
        assert len(front.solutions) == 2

    def test_objectives(self) -> None:
        objectives = calculate_objectives({"collected": 6.0, "length": 3.0, "violations": 2, "num_nodes": 10})
        assert objectives == pytest.approx({"efficiency": 2.0, "violation_rate": 0.2})
        assert calculate_objectives({"collection": 4.0, "cost": 2.0})["efficiency"] == pytest.approx(2.0)
        assert calculate_objectives({"collected": 1.0, "length": 0.0})["efficiency"] == 0.0

    def test_feedback_and_exploration(self) -> None:
        opt = MORLWeightOptimizer(dict(WEIGHTS), exploration_factor=1.0, adaptation_rate=0.1, seed=0)
        for t in range(5):
            weights = opt.update_weights({"collected": 1.0 + t, "length": 2.0}, reward=float(t))
        assert len(opt.performance_history) == 5 and len(opt.pareto_front.solutions) == 1
        assert opt.pareto_front.solutions[0].objectives["efficiency"] == pytest.approx(2.5)
        # 5 perturbations by a factor in [0.95, 1.05] each
        assert all(0.95**5 <= weights[k] / WEIGHTS[k] <= 1.05**5 for k in WEIGHTS)
        assert weights != WEIGHTS

    def test_seeded_determinism(self) -> None:
        runs = [MORLWeightOptimizer(dict(WEIGHTS), exploration_factor=0.5, seed=9) for _ in range(2)]
        seqs = [[dict(opt.propose_weights()) for _ in range(10)] for opt in runs]
        assert seqs[0] == seqs[1]


class TestMetaRLTrainer:
    """Bi-level training: REINFORCE inside, a weight strategy outside."""

    def _trainer(self, strategy: str, seed: int = 0, **kwargs: Any) -> tuple[MetaRLTrainer, Any]:
        env = get_env("cvrp", num_loc=6, seed=seed)
        algo = REINFORCE(env, tiny_policy("cvrp", seed=seed), baseline="exponential", seed=seed)
        return get_algorithm("meta_rl", agent=algo, strategy=strategy, seed=seed, **kwargs), env

    @pytest.mark.parametrize("strategy", ["rnn", "bandit", "morl", "tdl", "hypernet"])
    def test_steps_are_finite_and_write_the_env_weights(self, strategy: str) -> None:
        trainer, env = self._trainer(strategy, history_length=2, hidden_size=8)
        assert isinstance(trainer, MetaRLTrainer)
        for _ in range(3):
            metrics = trainer.train_step(env.generator(batch_size=[4]))
            assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values()), metrics
        assert metrics["meta/cost"] > 0 and metrics["meta/collection"] > 0
        assert env.revenue == pytest.approx(metrics["meta/weight_collection"])
        assert env.cost_weight == pytest.approx(metrics["meta/weight_cost"])

    def test_custom_weight_attributes(self) -> None:
        trainer, env = self._trainer("tdl", initial_weights={"w": 1.0}, weight_attributes={"w": "cost_weight"})
        before_revenue = env.revenue
        metrics = trainer.train_step(env.generator(batch_size=[4]))
        assert env.cost_weight == pytest.approx(metrics["meta/weight_w"]) and env.revenue == before_revenue

    def test_validation_is_delegated(self) -> None:
        trainer, env = self._trainer("tdl")
        result = trainer.validate(env.generator(batch_size=[4]))
        assert bool(result["valid"].all())

    def test_seeded_determinism(self) -> None:
        runs = []
        for _ in range(2):
            trainer, env = self._trainer("tdl", seed=2)
            runs.append([trainer.train_step(env.generator(batch_size=[4])) for _ in range(2)])
        assert runs[0] == runs[1]
