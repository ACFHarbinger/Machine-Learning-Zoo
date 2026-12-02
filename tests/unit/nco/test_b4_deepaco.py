"""Tests of DeepACO (src.models.nco.deepaco): heatmap encoder + ant colony decoder on the TSP."""

from __future__ import annotations

import copy
from collections.abc import Iterator
from typing import Any

import pytest
import torch
from src.envs.routing import get_env
from src.exceptions import ConfigurationError
from src.models.nco import load_all, loaded_subpackages
from src.models.nco.common.policy_contract import check_policy_output
from src.models.nco.deepaco import ACODecoder, DeepACOEncoder, DeepACOPolicy, tours_to_actions
from src.models.registry import get_model
from src.pipeline.nco import REINFORCE, evaluate_policy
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


def make_policy(seed: int = 0, **kwargs: Any) -> DeepACOPolicy:
    """A tiny seeded DeepACO policy."""
    torch.manual_seed(seed)
    kwargs.setdefault("n_ants", N_ANTS)
    return DeepACOPolicy(embed_dim=EMBED, num_encoder_layers=1, num_heads=2, feedforward_dim=32, seed=seed, **kwargs)


def make_batch(seed: int = 0) -> tuple[Any, TensorDict]:
    """TSP environment and a reset batch."""
    env = get_env("tsp", num_loc=NUM_LOC, seed=seed)
    return env, env.reset(env.generator(batch_size=[BATCH]))


def test_forward_returns_valid_tours_with_their_cost() -> None:
    env, td = make_batch()
    out = make_policy()(td, env)
    check_policy_output(out, batch_size=BATCH)
    assert out["actions"].shape == (BATCH, NUM_LOC + 1)
    assert (out["actions"][:, -1] == 0).all()
    assert torch.isfinite(out["log_likelihood"]).all()
    assert env.check_solution(td, out["actions"]).all()
    torch.testing.assert_close(-out["reward"], env.evaluate(td, out["actions"])["cost"])


def test_heatmap_rows_are_log_probabilities() -> None:
    _, td = make_batch()
    heatmap = DeepACOEncoder(embed_dim=EMBED, num_layers=1, num_heads=2, feedforward_dim=32)(td)
    assert heatmap.shape == (BATCH, NUM_LOC + 1, NUM_LOC + 1)
    torch.testing.assert_close(heatmap.logsumexp(dim=-1), torch.zeros(BATCH, NUM_LOC + 1), atol=1e-5, rtol=0)
    _, embeddings = DeepACOEncoder(embed_dim=EMBED, num_layers=1, num_heads=2, feedforward_dim=32)(
        td, return_embeddings=True
    )
    assert embeddings.shape == (BATCH, NUM_LOC + 1, EMBED)


def test_return_all_gives_every_ant_and_local_search_never_worsens() -> None:
    env, td = make_batch()
    out = make_policy()(td, env, return_all=True)
    assert out["actions"].shape == (BATCH, N_ANTS, NUM_LOC + 1)
    assert out["reward"].shape == out["log_likelihood"].shape == out["ls_reward"].shape == (BATCH, N_ANTS)
    assert (out["ls_reward"] >= out["reward"] - 1e-6).all()
    flat = out["ls_actions"].reshape(BATCH * N_ANTS, -1)
    rows = td.unsqueeze(1).expand(BATCH, N_ANTS).reshape(BATCH * N_ANTS)
    assert env.check_solution(rows, flat).all()
    torch.testing.assert_close(-out["ls_reward"].reshape(-1), env.evaluate(rows, flat)["cost"])


def test_best_ant_log_likelihood_is_the_ant_mean() -> None:
    _, td = make_batch()
    heatmap = torch.log_softmax(torch.randn(BATCH, NUM_LOC + 1, NUM_LOC + 1), dim=-1)
    dec = ACODecoder(n_ants=N_ANTS, use_local_search=False, seed=5)
    best = dec.construct(td, heatmap)
    dec.manual_seed(5)
    every = dec.construct(td, heatmap, return_all=True)
    torch.testing.assert_close(best["log_likelihood"], every["log_likelihood"].mean(dim=1))
    torch.testing.assert_close(best["reward"], every["reward"].max(dim=1).values)


def test_two_opt_fixes_a_crossing() -> None:
    locs = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]])
    dist = torch.cdist(locs, locs)
    crossed = torch.tensor([[0, 2, 1, 3]])
    tours, costs = ACODecoder()._two_opt(crossed, dist)
    torch.testing.assert_close(costs, torch.tensor([4.0]))
    assert tours[0, 0] == 0
    assert torch.equal(tours_to_actions(torch.tensor([0, 3, 1])), torch.tensor([3, 1, 0]))


def test_only_tsp_is_supported() -> None:
    with pytest.raises(ConfigurationError):
        DeepACOPolicy(env_name="cvrp")
    env = get_env("cvrp", num_loc=NUM_LOC, seed=0)
    with pytest.raises(ConfigurationError):
        make_policy()(env.reset(env.generator(batch_size=[2])), env)


def test_gradients_reach_the_encoder() -> None:
    env, td = make_batch()
    policy = make_policy()
    policy(td, env)["log_likelihood"].sum().backward()
    assert policy.encoder is not None
    grads = {name: p.grad for name, p in policy.encoder.named_parameters()}
    assert all(g is not None for g in grads.values())
    assert float(grads["init_embed.weight"].abs().sum()) > 0
    assert float(grads["edge_predictor.2.weight"].abs().sum()) > 0


def test_reinforce_training_steps_are_finite() -> None:
    env, _ = make_batch()
    policy = make_policy()
    before = [p.detach().clone() for p in policy.parameters()]
    algo = REINFORCE(env, policy, baseline="mean", optimizer_kwargs={"lr": 1e-3}, seed=0)
    for _ in range(3):
        metrics = algo.train_step(env.generator(batch_size=[BATCH]))
        assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values())
    assert any(not torch.equal(a, b) for a, b in zip(before, policy.parameters(), strict=True))
    res = evaluate_policy(policy, env, env.generator(batch_size=[BATCH]), strategy="greedy")
    assert res["valid"].all()


def test_seeded_construction_is_deterministic_and_survives_deepcopy() -> None:
    env, td = make_batch()
    first = make_policy(seed=2)(td, env)
    second = make_policy(seed=2)(td, env)
    assert torch.equal(first["actions"], second["actions"])
    torch.testing.assert_close(first["log_likelihood"], second["log_likelihood"])
    policy = make_policy(seed=2)
    clone = copy.deepcopy(policy)  # the rollout baseline deep-copies policies
    assert torch.equal(policy(td, env)["actions"], clone(td, env)["actions"])
    policy.manual_seed(9)
    a = policy(td, env)["actions"]
    policy.manual_seed(9)
    assert torch.equal(a, policy(td, env)["actions"])


def test_registry_lookup_after_load_all() -> None:
    failures = load_all()
    assert "deepaco" not in failures
    assert "deepaco" in loaded_subpackages()
    assert get_model("nco_deepaco") is DeepACOPolicy
