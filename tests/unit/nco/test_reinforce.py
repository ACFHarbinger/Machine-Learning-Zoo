"""Tests of NCO training (src.pipeline.nco): REINFORCE, baselines, reward scaling, evaluation."""

from __future__ import annotations

import itertools
from collections.abc import Iterator
from typing import Any, cast

import pytest
import torch
from src.envs.routing import get_env
from src.exceptions import ConfigurationError
from src.pipeline.nco import (
    EVAL_STRATEGIES,
    REINFORCE,
    BaselineDataset,
    BatchRewardScaler,
    POMOBaseline,
    RewardScaler,
    RolloutBaseline,
    TensorDictDataset,
    WarmupBaseline,
    align_baseline,
    compute_validation_metrics,
    evaluate_policy,
    get_algorithm,
    get_baseline,
    list_algorithms,
    load_all,
    optimality_gap,
)
from tensordict import TensorDict

from .tiny_models import EMBED_DIM, heuristic_policy, tiny_policy

NUM_LOC = 5
BATCH = 6


@pytest.fixture(autouse=True, scope="module")
def _single_torch_thread() -> Iterator[None]:
    """Run this module's tiny models on one intra-op thread (oversubscription makes them >10x slower)."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


CRITIC_KWARGS = {"embed_dim": EMBED_DIM, "hidden_dim": EMBED_DIM, "n_layers": 1, "n_heads": 2}
BASELINE_KWARGS: dict[str, dict[str, Any]] = {
    "none": {},
    "exponential": {"beta": 0.8},
    "mean": {},
    "pomo": {},
    "rollout": {},
    "critic": CRITIC_KWARGS,
    "shared": {"hidden_dim": EMBED_DIM},
}


def _algo(env_name: str, baseline: str, seed: int = 0, **kwargs: Any) -> REINFORCE:
    env = get_env(env_name, num_loc=NUM_LOC, seed=seed)
    policy = tiny_policy(env_name, seed=seed)
    return REINFORCE(
        env,
        policy,
        baseline=baseline,
        baseline_kwargs=BASELINE_KWARGS.get(baseline, {}),
        optimizer_kwargs={"lr": 1e-3},
        seed=seed,
        **kwargs,
    )


def _snapshot(module: torch.nn.Module) -> list[torch.Tensor]:
    return [p.detach().clone() for p in module.parameters()]


def _changed(before: list[torch.Tensor], module: torch.nn.Module) -> bool:
    return any(not torch.equal(a, b) for a, b in zip(before, module.parameters(), strict=True))


class TestRegistry:
    def test_algorithms_and_baselines_are_discoverable(self) -> None:
        assert load_all() == {}
        assert "reinforce" in list_algorithms()
        env = get_env("tsp", num_loc=NUM_LOC, seed=0)
        algo = get_algorithm("reinforce", env=env, policy=tiny_policy("tsp"), baseline="none")
        assert isinstance(algo, REINFORCE)
        with pytest.raises(ConfigurationError):
            get_algorithm("no_such_algorithm")
        with pytest.raises(ConfigurationError):
            get_baseline("no_such_baseline")
        with pytest.raises(ConfigurationError):
            get_baseline("warmup")


@pytest.mark.parametrize("baseline", list(BASELINE_KWARGS))
def test_reinforce_three_steps_with_each_baseline(baseline: str) -> None:
    algo = _algo("cvrp", baseline)
    encoder = cast(torch.nn.Module, algo.policy.encoder)
    before = _snapshot(encoder)
    critic = getattr(algo.baseline, "critic", None)
    critic_before = _snapshot(critic) if critic is not None else None
    for _ in range(3):
        metrics = algo.train_step(algo.env.generator(batch_size=[BATCH]))
        assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values()), metrics
        assert metrics["grad_norm"] > 0
        grads = [p.grad for p in encoder.parameters() if p.grad is not None]
        assert grads and all(bool(torch.isfinite(g).all()) for g in grads)
        assert any(bool(g.abs().sum() > 0) for g in grads)
    assert _changed(before, encoder)
    if baseline in ("critic", "shared"):
        assert critic is not None and critic_before is not None
        assert "critic_loss" in metrics
        assert any(p.grad is not None and bool(p.grad.abs().sum() > 0) for p in critic.parameters())
        assert _changed(critic_before, critic)
        if baseline == "shared":
            # The critic's backbone is a copy, so the actor's encoder does not alias it.
            assert all(a is not b for a, b in zip(encoder.parameters(), critic.encoder.parameters(), strict=True))


@pytest.mark.parametrize("env_name", ["tsp", "op", "pctsp"])
def test_reinforce_runs_on_the_other_problems(env_name: str) -> None:
    algo = _algo(env_name, "exponential")
    for _ in range(3):
        metrics = algo.train_step(algo.env.generator(batch_size=[BATCH]))
        assert torch.isfinite(torch.tensor(metrics["loss"]))


class TestLoss:
    def test_pomo_uses_every_start_and_a_per_instance_mean(self) -> None:
        algo = _algo("tsp", "pomo")
        td = algo.env.reset(algo.env.generator(batch_size=[BATCH]))
        out = algo.rollout(td, "train")
        assert out["num_starts"] == NUM_LOC
        assert out["reward"].shape == (BATCH * NUM_LOC,)
        first = out["actions"][:, 0].view(BATCH, NUM_LOC)
        assert all(sorted(row.tolist()) == list(range(1, NUM_LOC + 1)) for row in first)
        loss, metrics = algo.calculate_loss(td, out)
        reward = out["reward"].view(BATCH, NUM_LOC)
        advantage = reward - reward.mean(dim=1, keepdim=True)
        expected = -(advantage.detach() * out["log_likelihood"].view(BATCH, NUM_LOC)).mean()
        assert torch.allclose(loss, expected)
        assert abs(float(metrics["advantage"])) < 1e-5

    def test_hand_computed_loss_with_entropy_and_normalisation(self) -> None:
        algo = _algo("tsp", "none", entropy_weight=0.1, normalize_advantage=True)
        reward = torch.tensor([1.0, 3.0])
        log_likelihood = torch.tensor([-1.0, -2.0], requires_grad=True)
        out = {"reward": reward, "log_likelihood": log_likelihood, "entropy": torch.tensor([0.5, 1.5])}
        loss, _ = algo.calculate_loss(cast(TensorDict, None), out, baseline_val=torch.tensor([[2.0], [2.0]]))
        weight = torch.tensor([-1.0, 1.0]) / torch.tensor([-1.0, 1.0]).std()
        expected = -(weight * log_likelihood).mean() - 0.1 * 1.0
        assert torch.allclose(loss, expected)

    def test_align_baseline(self) -> None:
        reward = torch.zeros(3, 2)
        assert align_baseline(torch.tensor([1.0, 2.0, 3.0]), reward)[:, 1].tolist() == [1.0, 2.0, 3.0]
        assert align_baseline(5.0, reward).shape == (3, 2)
        assert align_baseline(torch.ones(3, 1), torch.zeros(3)).shape == (3,)
        with pytest.raises(ConfigurationError):
            align_baseline(torch.ones(4), reward)

    def test_simple_baselines(self) -> None:
        reward = torch.tensor([[1.0, 3.0], [5.0, 7.0]])
        assert POMOBaseline().eval(None, reward).tolist() == [[2.0, 2.0], [6.0, 6.0]]
        assert get_baseline("mean").eval(None, reward).tolist() == [[3.0, 5.0], [3.0, 5.0]]
        assert get_baseline("none").eval(None, reward).abs().sum() == 0
        exp = get_baseline("exponential", beta=0.5)
        assert exp.eval(None, torch.tensor([2.0, 4.0])).tolist() == [3.0, 3.0]
        assert exp.eval(None, torch.tensor([5.0, 5.0])).tolist() == [4.0, 4.0]


class TestRollout:
    def test_wrapped_dataset_holds_the_frozen_greedy_rewards(self) -> None:
        algo = _algo("tsp", "rollout")
        data = TensorDictDataset(algo.env.generator(batch_size=[BATCH]))
        wrapped = algo.baseline.wrap_dataset(data, env=algo.env)
        assert isinstance(wrapped, BaselineDataset)
        greedy = algo.policy(algo.env.reset(data.data), algo.env, strategy="greedy")["reward"]
        assert torch.allclose(wrapped.baseline.view(-1), greedy, atol=1e-5)
        metrics = algo.train_step(wrapped[torch.arange(BATCH)])
        assert torch.isfinite(torch.tensor(metrics["loss"]))
        assert abs(metrics["baseline"] - float(greedy.mean())) < 1e-4

    def test_comparison_pool_is_private_and_reproducible(self) -> None:
        env = get_env("tsp", num_loc=NUM_LOC, seed=7)
        reference = get_env("tsp", num_loc=NUM_LOC, seed=7)
        baseline = RolloutBaseline(heuristic_policy("tsp"))
        baseline.configure_comparison(env, sample_size=8, seed=3)
        # Drawing the pool must not advance the training generator.
        assert torch.equal(env.generator(batch_size=[4])["locs"], reference.generator(batch_size=[4])["locs"])
        again = RolloutBaseline(heuristic_policy("tsp"))
        again.configure_comparison(reference, sample_size=8, seed=3)
        assert baseline.comparison_dataset is not None and again.comparison_dataset is not None
        assert torch.equal(baseline.comparison_dataset.data["locs"], again.comparison_dataset.data["locs"])
        with pytest.raises(ConfigurationError):
            RolloutBaseline().configure_comparison(env, sample_size=1)

    def test_promotion_only_when_significantly_better(self) -> None:
        env = get_env("tsp", num_loc=NUM_LOC, seed=0)
        nearest, farthest = heuristic_policy("tsp", True), heuristic_policy("tsp", False)
        baseline = RolloutBaseline(farthest)
        baseline.configure_comparison(env, sample_size=32, seed=1)
        pool = cast(TensorDictDataset, baseline.comparison_dataset).data
        baseline.epoch_callback(nearest, epoch=0)
        assert baseline.comparison_generation == 1
        assert baseline.last_comparison["candidate"] > baseline.last_comparison["baseline"]
        rewards = baseline.eval(env.reset(pool), torch.zeros(32), env)
        assert torch.allclose(rewards, nearest(env.reset(pool), env, strategy="greedy")["reward"])
        baseline.epoch_callback(farthest, epoch=1)  # worse candidate: no promotion
        assert baseline.comparison_generation == 1

    def test_fit_runs_epochs_with_rollout_and_warmup(self) -> None:
        algo = _algo("tsp", "rollout", bl_warmup_epochs=1)
        assert isinstance(algo.baseline, WarmupBaseline)
        val = algo.env.generator(batch_size=[4])
        history = algo.fit(epochs=2, train_size=8, batch_size=4, val_data=val, comparison_size=8)
        assert len(history) == 2 and algo.epoch == 2
        assert all(torch.isfinite(torch.tensor(list(h.values()))).all() for h in history)
        assert algo.baseline.alpha == 1.0


def test_training_improves_the_greedy_tour() -> None:
    env = get_env("tsp", num_loc=8, seed=0)
    policy = tiny_policy("tsp", seed=0)
    val = env.generator(batch_size=[128])
    before = evaluate_policy(policy, env, val)["mean_cost"]
    algo = REINFORCE(
        env, policy, baseline="exponential", baseline_kwargs={"beta": 0.8}, optimizer_kwargs={"lr": 3e-3}, seed=0
    )
    algo.fit(epochs=3, train_size=256, batch_size=32)
    after = evaluate_policy(policy, env, val)["mean_cost"]
    # Seeds 0-2 give 6.4/6.1/8.2 -> 3.5/3.7/3.7 (a random TSP8 tour is ~4.2); demand a 25% cut.
    assert after < 0.75 * before, (before, after)


def test_gradient_clipping_keeps_the_critic_out_of_the_policy_norm() -> None:
    steps = {}
    for weight in (0.0, 1000.0):
        algo = _algo("tsp", "critic", seed=3, critic_loss_weight=weight, max_grad_norm=0.01)
        assert algo.baseline_only_parameters()
        policy_ids = {id(p) for p in algo.policy.parameters()}
        assert all(id(p) not in policy_ids for p in algo.baseline_only_parameters())
        metrics = algo.train_step(algo.env.generator(batch_size=[BATCH]))
        critic_grads = [p.grad for p in algo.baseline_only_parameters() if p.grad is not None]
        assert float(torch.stack([g.norm() for g in critic_grads]).norm()) <= 0.01 + 1e-6
        steps[weight] = (metrics["grad_norm"], _snapshot(algo.policy))
    # The value loss does not reach the policy, so the policy step must not depend on its weight.
    assert steps[0.0][0] == pytest.approx(steps[1000.0][0])
    assert all(torch.allclose(a, b) for a, b in zip(steps[0.0][1], steps[1000.0][1], strict=True))


class TestDeterminism:
    def test_same_seed_same_training(self) -> None:
        runs = []
        for _ in range(2):
            algo = _algo("cvrp", "exponential", seed=5)
            losses = [algo.train_step(algo.env.generator(batch_size=[BATCH]))["loss"] for _ in range(3)]
            runs.append((losses, _snapshot(algo.policy)))
        assert runs[0][0] == runs[1][0]
        assert all(torch.equal(a, b) for a, b in zip(runs[0][1], runs[1][1], strict=True))

    def test_state_dict_round_trip(self) -> None:
        algo = _algo("tsp", "critic")
        algo.train_step(algo.env.generator(batch_size=[BATCH]))
        clone = _algo("tsp", "critic", seed=9)
        clone.load_state_dict(algo.state_dict())
        assert all(torch.equal(a, b) for a, b in zip(algo.parameters(), clone.parameters(), strict=True))


class TestRewardScaler:
    def test_welford_matches_the_population_statistics(self) -> None:
        gen = torch.Generator().manual_seed(0)
        batches = [torch.randn(n, generator=gen) * 3 + 1 for n in (5, 9, 2)]
        scaler = RewardScaler(scale="norm")
        for b in batches:
            scaler.update(b)
        allv = torch.cat(batches)
        assert abs(scaler.mean - float(allv.mean())) < 1e-5
        assert abs(scaler.variance - float(allv.var(correction=0))) < 1e-4
        scaled = scaler(allv, update=False)
        assert abs(float(scaled.mean())) < 1e-4
        state = scaler.state_dict()
        other = RewardScaler()
        other.load_state_dict(state)
        assert other.mean == scaler.mean

    def test_batch_scaler_and_algorithm_hook(self) -> None:
        assert BatchRewardScaler()(torch.full((4,), 2.0)).abs().sum() == 0
        out = BatchRewardScaler()(torch.tensor([1.0, 3.0]))
        assert out.tolist() == [-1.0, 1.0]
        algo = _algo("tsp", "exponential", advantage_scaler=RewardScaler("scale"))
        metrics = algo.train_step(algo.env.generator(batch_size=[BATCH]))
        assert torch.isfinite(torch.tensor(metrics["loss"]))
        with pytest.raises(ConfigurationError):
            RewardScaler(scale="bogus")  # type: ignore[arg-type]


def _brute_force_tsp(locs: torch.Tensor) -> torch.Tensor:
    """Optimal closed-tour length through all nodes of each instance (node 0 = depot)."""
    n = locs.size(1)
    best = torch.full((locs.size(0),), float("inf"))
    for perm in itertools.permutations(range(1, n)):
        order = torch.tensor([0, *perm, 0])
        path = locs[:, order]
        best = torch.minimum(best, (path[:, 1:] - path[:, :-1]).norm(dim=-1).sum(dim=-1))
    return best


class TestEvaluation:
    @pytest.mark.parametrize("strategy", EVAL_STRATEGIES)
    def test_strategies_return_valid_solutions(self, strategy: str) -> None:
        env = get_env("cvrp", num_loc=NUM_LOC, seed=0)
        data = env.generator(batch_size=[BATCH])
        res = evaluate_policy(tiny_policy("cvrp"), env, data, strategy=strategy, num_samples=3, batch_size=4)
        assert res["reward"].shape == (BATCH,) and bool(res["valid"].all())
        assert torch.allclose(res["cost"], -res["reward"])

    def test_gap_against_the_brute_force_optimum(self) -> None:
        env = get_env("tsp", num_loc=4, seed=0)
        data = env.generator(batch_size=[8])
        optimum = _brute_force_tsp(env.reset(data)["locs"])
        res = evaluate_policy(heuristic_policy("tsp"), env, data, strategy="multistart_greedy", reference_cost=optimum)
        assert bool(res["valid"].all())
        assert bool((res["gap"] >= -1e-5).all())
        best = evaluate_policy(heuristic_policy("tsp"), env, data, reference_cost=res["cost"])
        assert bool((best["gap"] >= -1e-5).all())  # best-of-starts never loses to the single greedy start
        assert optimality_gap(torch.tensor([2.0, 3.0]), torch.tensor([2.0, 2.0])).tolist() == [0.0, 0.5]
        assert optimality_gap(torch.tensor([-3.0]), torch.tensor([-4.0])).tolist() == [0.25]  # profit problems

    def test_pctsp_cost_is_the_problem_cost_not_the_training_reward(self) -> None:
        env = get_env("pctsp", num_loc=NUM_LOC, seed=0)
        data = env.generator(batch_size=[BATCH])
        res = evaluate_policy(tiny_policy("pctsp"), env, data, strategy="greedy")
        reference = env.evaluate(data, res["actions"])["cost"]
        assert torch.allclose(res["cost"], reference)
        # The training reward weighs penalties twice, so -reward is not the PCTSP cost.
        assert not torch.allclose(res["cost"], -res["reward"])
        gap = evaluate_policy(tiny_policy("pctsp"), env, data, reference_cost=reference)
        assert torch.allclose(gap["gap"], torch.zeros(BATCH), atol=1e-5)

    def test_validation_metrics(self) -> None:
        env = get_env("cvrp", num_loc=NUM_LOC, seed=0)
        data = env.generator(batch_size=[BATCH])
        out = tiny_policy("cvrp")(env.reset(data), env, strategy="greedy")
        metrics = compute_validation_metrics(out, data, env)
        assert metrics["val/valid"] == 1.0
        assert abs(metrics["val/reward"] + metrics["val/cost"]) < 1e-4


def test_lightning_wrapper_trains_two_epochs() -> None:
    pl = pytest.importorskip("pytorch_lightning")
    from src.pipeline.nco.lightning_module import NCOLightningModule

    algo = _algo("tsp", "exponential")
    before = _snapshot(algo.policy)
    module = NCOLightningModule(algo, train_size=8, batch_size=4)
    trainer = pl.Trainer(
        max_epochs=2,
        accelerator="cpu",
        reload_dataloaders_every_n_epochs=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.fit(module)
    assert _changed(before, algo.policy)
    assert trainer.current_epoch == 2
