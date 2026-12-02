"""Tests of PPO (src.pipeline.nco.ppo) with improvement and constructive policies."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
import torch
from src.envs.routing import get_env
from src.exceptions import ConfigurationError
from src.models.nco.dact import DACTPolicy
from src.pipeline.nco import NCO_ALGORITHM_REGISTRY, get_algorithm, list_algorithms
from src.pipeline.nco.ppo import PPO, evaluate_improvement_policy

from . import b5_helpers as h
from .tiny_models import tiny_policy


@pytest.fixture(autouse=True, scope="module")
def _single_torch_thread() -> Iterator[None]:
    """Run the tiny models on one intra-op thread."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _ppo(name: str = "dact", **kwargs: object) -> PPO:
    env, policy = h.make_env(), h.make_policy(name)
    kwargs.setdefault("critic_kwargs", {"hidden_dim": h.EMBED})
    return PPO(env, policy, **kwargs)  # type: ignore[arg-type]


def test_registered_and_built_by_name() -> None:
    assert "ppo" in list_algorithms()
    assert NCO_ALGORITHM_REGISTRY.get("ppo") is PPO
    algo = get_algorithm("ppo", env=h.make_env(), policy=h.make_policy("dact"), critic_kwargs={"hidden_dim": 8})
    assert (algo.ppo_epochs, algo.eps_clip, algo.value_loss_weight, algo.max_grad_norm) == (10, 0.2, 0.5, 0.5)
    assert algo.mini_batch_size == 0.25 and algo.entropy_weight == 0.0


@pytest.mark.parametrize("name", ["dact", "n2s", "neuopt"])
def test_first_update_sees_ratio_one(name: str) -> None:
    """With a frozen optimizer the re-scored moves have exactly the rollout's probability (ratio 1, KL 0)."""
    algo = _ppo(name, ppo_epochs=1, mini_batch_size=0.5, optimizer_kwargs={"lr": 0.0})
    metrics = algo.train_step(algo.env.generator(batch_size=[8]))
    assert metrics["ratio"] == pytest.approx(1.0, abs=1e-5)
    assert metrics["approx_kl"] == pytest.approx(0.0, abs=1e-5)
    assert metrics["clip_fraction"] == 0.0
    assert metrics["updates"] == 2.0


def test_mini_batches_and_epochs() -> None:
    algo = _ppo(ppo_epochs=3, mini_batch_size=3)
    assert algo._mini_batch_size(8) == 3
    assert algo.train_step(algo.env.generator(batch_size=[8]))["updates"] == 9.0  # 3 epochs x ceil(8 / 3)
    assert _ppo(mini_batch_size=0.25)._mini_batch_size(8) == 2
    assert _ppo(mini_batch_size=100)._mini_batch_size(8) == 8
    with pytest.raises(ConfigurationError):
        _ppo(ppo_epochs=0)
    with pytest.raises(ConfigurationError):
        _ppo(mini_batch_size=0)


def test_clipped_surrogate_and_advantages() -> None:
    algo = _ppo(eps_clip=0.2)
    ratio = torch.tensor([1.5, 0.5, 1.0])
    adv = torch.tensor([1.0, -1.0, 2.0])
    # min(r A, clip(r) A): 1.2, -0.8 (clipped), 2.0 -> loss = -(1.2 - 0.8 + 2.0) / 3
    assert float(algo.calculate_actor_loss(ratio, adv)) == pytest.approx(-0.8)
    a = algo.calculate_advantages(torch.tensor([1.0, 2.0, 3.0]), torch.tensor([0.0, 0.0, 0.0], requires_grad=True))
    assert float(a.mean()) == pytest.approx(0.0, abs=1e-6) and float(a.std()) == pytest.approx(1.0, abs=1e-5)
    assert not a.requires_grad
    torch.testing.assert_close(
        algo.calculate_ratio(torch.tensor([0.0]), torch.tensor([-1.0])), torch.tensor([1.0]).exp()
    )


def test_optimizer_covers_policy_and_critic_and_clipping_is_joint() -> None:
    algo = _ppo(max_grad_norm=0.5)
    opt_params = {id(p) for group in algo.optimizer.param_groups for p in group["params"]}
    assert {id(p) for p in algo.policy.parameters()} <= opt_params
    assert {id(p) for p in algo.critic.parameters()} <= opt_params
    for p in algo.parameters():
        p.grad = torch.ones_like(p)
    norm = algo.clip_gradients()
    assert float(norm) > 0.5
    total = torch.stack([p.grad.norm() for p in algo.parameters()]).norm()
    assert float(total) == pytest.approx(0.5, rel=1e-4)


def test_calculate_loss_is_not_available() -> None:
    with pytest.raises(ConfigurationError):
        _ppo().calculate_loss(None, {})  # type: ignore[arg-type]


def test_constructive_policy_with_teacher_forcing() -> None:
    env = get_env("tsp", num_loc=6, seed=0)
    # Full-batch update: the tiny policy uses batch normalisation, whose train-mode statistics differ on a
    # mini-batch, so only the full batch reproduces the rollout's log-likelihood exactly.
    algo = PPO(env, tiny_policy("tsp"), ppo_epochs=1, mini_batch_size=1.0, optimizer_kwargs={"lr": 0.0})
    metrics = algo.train_step(env.generator(batch_size=[8]))
    assert metrics["ratio"] == pytest.approx(1.0, abs=1e-5)
    algo = PPO(env, tiny_policy("tsp"), ppo_epochs=2, mini_batch_size=4, optimizer_kwargs={"lr": 1e-3})
    for _ in range(2):
        assert torch.isfinite(torch.tensor(algo.train_step(env.generator(batch_size=[8]))["loss"]))
    res = algo.validate(env.generator(batch_size=[4]))
    assert res["valid"].all()


def test_fit_validate_and_checkpoint_roundtrip() -> None:
    algo = _ppo("dact", ppo_epochs=1, mini_batch_size=0.5, optimizer_kwargs={"lr": 1e-3})
    val = algo.env.generator(batch_size=[4])
    history = algo.fit(epochs=2, train_size=8, batch_size=4, val_data=val)
    assert len(history) == 2 and all("val_reward" in row for row in history)
    state = algo.state_dict()
    other = _ppo("dact", ppo_epochs=1)
    other.load_state_dict(state)
    for a, b in zip(algo.critic.parameters(), other.critic.parameters()):
        assert torch.equal(a, b)
    assert other.epoch == 2


def test_evaluate_improvement_policy_reports_final_tour_cost() -> None:
    env, policy = h.make_env(), h.make_policy("neuopt")
    data = env.generator(batch_size=[5])
    res = evaluate_improvement_policy(policy, env, data, batch_size=2, max_steps=2, reference_cost=torch.ones(5))
    assert res["cost"].shape == (5,) and res["valid"].all()
    torch.testing.assert_close(res["reward"], -res["cost"])
    assert res["solution"].shape == (5, h.NUM_LOC + 1)
    torch.testing.assert_close(res["gap"], res["cost"] - 1.0)


def test_ppo_improves_a_constructive_policy() -> None:
    """A few PPO epochs shorten the greedy TSP8 tours of a tiny policy (learning, not just running)."""
    env = get_env("tsp", num_loc=8, seed=0)
    val = env.generator(batch_size=[64])
    algo = PPO(env, tiny_policy("tsp"), ppo_epochs=4, mini_batch_size=0.25, optimizer_kwargs={"lr": 3e-3}, seed=0)
    before = algo.validate(val)["mean_cost"]
    for _ in range(12):
        algo.train_step(env.generator(batch_size=[64]))
    after = algo.validate(val)["mean_cost"]
    assert after < 0.85 * before, (before, after)


def test_improvement_validation_starts_from_the_same_tours_on_every_call() -> None:
    """Evaluation re-seeds the initial tours per call (comparable epochs); training resets keep drawing new ones."""
    env, policy = h.make_env(), h.make_policy("dact")
    data = env.generator(batch_size=[6])
    first = evaluate_improvement_policy(policy, env, data, batch_size=4, max_steps=3)
    second = evaluate_improvement_policy(policy, env, data, batch_size=4, max_steps=3)
    assert torch.equal(first["solution"], second["solution"])
    torch.testing.assert_close(first["cost"], second["cost"])
    other_seed = evaluate_improvement_policy(policy, env, data, batch_size=4, max_steps=0, solution_seed=1)
    same_seed = evaluate_improvement_policy(policy, env, data, batch_size=4, max_steps=0)
    assert not torch.equal(other_seed["solution"], same_seed["solution"])
    # The tours come from a fresh generator seeded with solution_seed, and a given solution is kept.
    attached = env.with_initial_solutions(data, torch.Generator().manual_seed(1))
    assert "solution" not in data
    kept = evaluate_improvement_policy(policy, env, attached, batch_size=6, max_steps=0)
    assert torch.equal(kept["solution"], attached["solution"])
    # solution_seed=None uses the env's advancing generator: two calls start from different tours.
    a = evaluate_improvement_policy(policy, env, data, batch_size=6, max_steps=0, solution_seed=None)
    b = evaluate_improvement_policy(policy, env, data, batch_size=6, max_steps=0, solution_seed=None)
    assert not torch.equal(a["solution"], b["solution"])
    # Training resets still draw fresh tours.
    assert not torch.equal(env.reset(data)["solution"], env.reset(data)["solution"])


def test_fit_validation_is_comparable_across_epochs() -> None:
    """With lr=0 the policy does not change, so every epoch's validation reward is identical."""
    algo = _ppo("dact", ppo_epochs=1, mini_batch_size=0.5, optimizer_kwargs={"lr": 0.0})
    val = algo.env.generator(batch_size=[4])
    history = algo.fit(epochs=3, train_size=4, batch_size=4, val_data=val)
    assert len({row["val_reward"] for row in history}) == 1, history


def _all_two_opt_costs(env: object, base: object) -> torch.Tensor:
    """Closed tour length after every 2-opt move ``(i, j)`` of every instance: ``[K, N+1, N+1]``."""
    from src.envs.routing.tsp_kopt import TSPkoptEnv

    assert isinstance(env, TSPkoptEnv)
    k, n = base.batch_size[0], env.num_nodes(base)  # type: ignore[attr-defined]
    locs = env.full_locs(base)  # type: ignore[arg-type]
    costs = torch.empty(k, n, n)
    for i in range(n):
        for j in range(n):
            td = env.reset(base)  # type: ignore[arg-type]
            td["action"] = torch.tensor([[i, j]] * k)
            costs[:, i, j] = env.tour_length(locs, env.step(td)["next"]["solution"])
    return costs


def test_ppo_teaches_dact_instance_dependent_moves() -> None:
    """PPO learns DACT moves that beat both the start tours and the best input-independent move.

    Four fixed TSP10 instances with fixed start tours, 16 copies each, one 2-opt move per episode. Brute force gives
    the best single move per instance and the best move shared by all instances; a policy whose decoder ignores the
    encoder cannot beat the latter, and a flipped advantage sign cannot shorten the tours.
    """
    env = h.make_env(seed=1)
    torch.manual_seed(1)
    policy = DACTPolicy(embed_dim=32, num_layers=1, num_heads=4)
    algo = PPO(
        env, policy, ppo_epochs=4, mini_batch_size=0.5, optimizer_kwargs={"lr": 3e-3}, critic_kwargs={"hidden_dim": 32}
    )
    base = env.with_initial_solutions(env.generator(batch_size=[4]), torch.Generator().manual_seed(1))
    base["max_steps"] = torch.ones(4, dtype=torch.long)
    train = torch.cat([base] * 16)
    costs = _all_two_opt_costs(env, base)
    start = float(env.tour_length(env.full_locs(base), base["solution"]).mean())
    best_shared_move = float(costs.mean(0).min())
    best_moves = float(costs.flatten(1).min(1).values.mean())
    before = algo.validate(base)["mean_cost"]
    for _ in range(60):
        algo.train_step(train)
    after = algo.validate(base)["mean_cost"]
    assert best_moves <= after < best_shared_move < start, (best_moves, after, best_shared_move, start, before)
    assert after < before - 0.5, (before, after)
