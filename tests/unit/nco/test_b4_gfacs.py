"""Tests of GFACS (src.models.nco.gfacs policy and src.pipeline.nco.gfacs trajectory-balance training)."""

from __future__ import annotations

import math
from collections.abc import Iterator
from typing import Any

import pytest
import torch
from src.envs.routing import get_env
from src.exceptions import ConfigurationError
from src.models.nco import load_all, loaded_subpackages
from src.models.nco.common.policy_contract import check_policy_output
from src.models.nco.deepaco import ACODecoder
from src.models.nco.gfacs import GFACSComponentFactory, GFACSEncoder, GFACSPolicy
from src.models.registry import get_model
from src.pipeline.nco import evaluate_policy, get_algorithm
from src.pipeline.nco import load_all as load_algorithms
from src.pipeline.nco.gfacs import GFACS, log_pb_uniform
from tensordict import TensorDict

NUM_LOC = 9  # 10 nodes with the depot
BATCH = 4
EMBED = 16
N_ANTS = 4


@pytest.fixture(autouse=True, scope="module")
def _single_torch_thread() -> Iterator[None]:
    """Run the tiny models on one intra-op thread (oversubscription makes them much slower)."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def make_policy(seed: int = 0, **kwargs: Any) -> GFACSPolicy:
    """A tiny seeded GFACS policy."""
    torch.manual_seed(seed)
    return GFACSPolicy(
        embed_dim=EMBED, num_encoder_layers=1, num_heads=2, feedforward_dim=32, n_ants=N_ANTS, seed=seed, **kwargs
    )


def make_batch(seed: int = 0) -> tuple[Any, TensorDict]:
    """TSP environment and a reset batch."""
    env = get_env("tsp", num_loc=NUM_LOC, seed=seed)
    return env, env.reset(env.generator(batch_size=[BATCH]))


def test_default_call_follows_the_policy_contract() -> None:
    env, td = make_batch()
    policy = make_policy()
    out = policy(td, env)
    check_policy_output(out, batch_size=BATCH)
    assert env.check_solution(td, out["actions"]).all()
    assert out["logZ"] is policy.logZ
    assert isinstance(policy.encoder, GFACSEncoder)


def test_return_all_outputs_every_ant_and_logz() -> None:
    env, td = make_batch()
    out = make_policy()(td, env, return_all=True)
    assert out["actions"].shape == out["ls_actions"].shape == (BATCH, N_ANTS, NUM_LOC + 1)
    assert out["log_likelihood"].shape == (BATCH, N_ANTS)
    assert torch.isfinite(out["log_likelihood"]).all()
    assert out["ls_logZ"] is out["logZ"]


def test_log_pb_uniform_per_problem() -> None:
    actions = torch.tensor([[1, 2, 3, 0]])
    assert float(log_pb_uniform("tsp", actions)) == pytest.approx(math.log(1 / 8))
    assert float(log_pb_uniform("op", actions)) == pytest.approx(math.log(0.5))
    assert float(log_pb_uniform("pctsp", actions)) == pytest.approx(math.log(0.5))
    # Two routes ([1, 2] and [3]): -log(2!) for their order, -log 2 for the one multi-node route's direction.
    cvrp = log_pb_uniform("cvrp", torch.tensor([[1, 2, 0, 3, 0, 0], [4, 0, 0, 0, 0, 0]]))
    torch.testing.assert_close(cvrp, torch.tensor([-2 * math.log(2), 0.0]))
    with pytest.raises(ConfigurationError):
        log_pb_uniform("ptp", actions)


def test_trajectory_balance_loss_matches_the_formula() -> None:
    env, td = make_batch()
    algo = GFACS(env, make_policy(), seed=0)
    reward = torch.tensor([[-3.0, -4.0], [-2.0, -2.5]])
    ls_reward = torch.tensor([[-2.5, -3.0], [-1.5, -2.0]])
    ll = torch.tensor([[-5.0, -6.0], [-4.0, -7.0]])
    log_z = torch.tensor(0.7)
    actions = torch.zeros(2, 2, NUM_LOC + 1, dtype=torch.long)
    out = {
        "reward": reward,
        "ls_reward": ls_reward,
        "log_likelihood": ll,
        "ls_log_likelihood": ll,
        "actions": actions,
        "ls_actions": actions,
        "logZ": log_z,
        "ls_logZ": log_z,
    }
    loss, metrics = algo.calculate_loss(td, out)
    alpha, beta, log_pb = 0.5, 1.0, math.log(1 / (2 * (NUM_LOC + 1)))
    adv = reward - reward.mean(dim=1, keepdim=True)
    ls_adv = ls_reward - ls_reward.mean(dim=1, keepdim=True)
    guided = (1 - alpha) * adv + alpha * ls_adv
    expected = ((ll + log_z - log_pb - beta * guided) ** 2).mean() + ((ll + log_z - log_pb - beta * ls_adv) ** 2).mean()
    torch.testing.assert_close(loss, expected)
    assert float(metrics["alpha"]) == alpha
    with pytest.raises(ConfigurationError):
        algo.calculate_loss(td, {**out, "reward": reward[:, 0]})


def test_alpha_and_beta_schedules() -> None:
    env, _ = make_batch()
    algo = GFACS(env, make_policy(), alpha_flat_epochs=2, beta_min=1.0, beta_max=3.0, beta_flat_epochs=1, seed=0)
    assert (algo.alpha, algo.beta) == (0.5, 1.0)  # no max_epochs: the minima, as upstream without a trainer
    algo.max_epochs = 6
    algo.epoch = 2
    assert algo.alpha == pytest.approx(0.5 + 0.5 * 2 / 4)
    assert algo.beta == pytest.approx(1.0 + 2.0 * math.log(3) / math.log(5))
    algo.epoch = 10
    assert (algo.alpha, algo.beta) == (pytest.approx(1.0), pytest.approx(3.0))
    algo.max_epochs = 2  # max_epochs <= flat epochs: stay at the minimum instead of dividing by zero
    assert (algo.alpha, algo.beta) == (0.5, 1.0)


def test_training_steps_are_finite_and_train_logz() -> None:
    env, _ = make_batch()
    policy = make_policy()
    algo = GFACS(env, policy, optimizer_kwargs={"lr": 1e-2}, seed=0)
    for _ in range(3):
        metrics = algo.train_step(env.generator(batch_size=[BATCH]))
        assert all(math.isfinite(v) for v in metrics.values())
        assert {"tb_loss", "ls_tb_loss", "logZ"} <= metrics.keys()
    assert float(policy.logZ.detach()) != 0.0
    assert policy.encoder is not None
    assert all(p.grad is not None for p in policy.encoder.parameters())
    res = evaluate_policy(policy, env, env.generator(batch_size=[BATCH]), strategy="greedy")
    assert res["valid"].all()


def test_fit_sets_the_schedule_horizon_and_is_reproducible() -> None:
    histories = []
    for _ in range(2):
        env, _ = make_batch()
        algo = GFACS(env, make_policy(seed=1), optimizer_kwargs={"lr": 1e-3}, alpha_flat_epochs=0, seed=1)
        histories.append(algo.fit(epochs=2, train_size=8, batch_size=4, val_data=env.generator(batch_size=[4])))
        assert algo.max_epochs == 2
    assert histories[0] == histories[1]
    assert histories[0][1]["alpha"] == pytest.approx(0.75)


def test_without_local_search() -> None:
    env, _ = make_batch()
    policy = make_policy(use_local_search=False)
    algo = GFACS(env, policy, train_with_local_search=False, seed=0)
    metrics = algo.train_step(env.generator(batch_size=[BATCH]))
    assert "ls_tb_loss" not in metrics and math.isfinite(metrics["loss"])
    with pytest.raises(ConfigurationError):
        GFACS(env, policy, train_with_local_search=True, seed=0).train_step(env.generator(batch_size=[BATCH]))


def test_factory() -> None:
    factory = GFACSComponentFactory()
    assert isinstance(factory.create_encoder(embed_dim=EMBED, num_layers=1, num_heads=2), GFACSEncoder)
    assert isinstance(factory.create_decoder(n_ants=2), ACODecoder)


def test_registry_lookup_after_load_all() -> None:
    failures = load_all()
    assert "gfacs" not in failures
    assert "gfacs" in loaded_subpackages()
    assert get_model("nco_gfacs") is GFACSPolicy
    assert "gfacs" not in load_algorithms()
    env, _ = make_batch()
    assert isinstance(get_algorithm("gfacs", env=env, policy=make_policy()), GFACS)
