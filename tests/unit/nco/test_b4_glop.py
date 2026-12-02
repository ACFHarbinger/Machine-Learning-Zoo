"""Tests of GLOP (src.models.nco.glop): NAR-GNN partition + per-route local construction."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
import torch
from src.envs.routing import get_env
from src.exceptions import ConfigurationError
from src.exceptions import EnvironmentError as DecodeError
from src.models.nco import load_all, loaded_subpackages
from src.models.nco.common.decoding import batchify
from src.models.nco.common.policy_contract import check_policy_output
from src.models.nco.glop import (
    SUPPORTED_ENVS,
    GLOPPolicy,
    TSPAdapter,
    VRPAdapter,
    get_adapter,
    greedy_tsp_solver,
    route_segments,
)
from src.models.registry import get_model
from src.pipeline.nco import REINFORCE, evaluate_policy
from tensordict import TensorDict

NUM_LOC = 9  # 10 nodes with the depot
BATCH = 4
EMBED = 16
SAMPLES = 3


@pytest.fixture(autouse=True, scope="module")
def _single_torch_thread() -> Iterator[None]:
    """Run the tiny models on one intra-op thread (oversubscription makes them much slower)."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def make_policy(env_name: str, seed: int = 0, **kwargs: Any) -> GLOPPolicy:
    """A tiny seeded GLOP policy."""
    torch.manual_seed(seed)
    return GLOPPolicy(
        env_name=env_name,
        n_samples=SAMPLES,
        embed_dim=EMBED,
        num_layers_graph_encoder=2,
        num_layers_heatmap_generator=2,
        seed=seed,
        **kwargs,
    )


def make_batch(env_name: str, seed: int = 0) -> tuple[Any, TensorDict]:
    """Environment and a reset batch."""
    env = get_env(env_name, num_loc=NUM_LOC, seed=seed)
    return env, env.reset(env.generator(batch_size=[BATCH]))


def route_sets(actions: torch.Tensor) -> list[list[set[int]]]:
    """Customer set of every route of every row."""
    return [[set(row[s:e].tolist()) for s, e in route_segments(row)] for row in actions]


def test_route_segments() -> None:
    assert route_segments(torch.tensor([3, 1, 0, 2, 0, 0])) == [(0, 2), (3, 4)]
    assert route_segments(torch.tensor([0, 0])) == []
    assert route_segments(torch.tensor([4, 5])) == [(0, 2)]


def test_vrp_adapter_writes_each_route_back_in_place() -> None:
    locs = torch.tensor([[[0.0, 0.0], [0.1, 0.0], [0.2, 0.0], [0.3, 0.0], [0.9, 0.9], [0.8, 0.8]]])
    td = TensorDict({"locs": locs}, batch_size=[1])
    partition = torch.tensor([[3, 1, 2, 0, 4, 5, 0, 0]])
    adapter = VRPAdapter(td, partition)
    subprobs = list(adapter.get_batched_subprobs())
    assert [m.original_indices.tolist() for m in subprobs] == [[3, 1, 2], [4, 5]]
    assert subprobs[0].subprob_coordinates.shape == (4, 2)  # depot + 3 customers
    for mapping in subprobs:
        adapter.update_actions(mapping, greedy_tsp_solver(mapping.subprob_coordinates))
    assert adapter.get_actions().tolist() == [[1, 2, 3, 0, 5, 4, 0, 0]]


def test_tsp_adapter_keeps_single_customer_routes() -> None:
    locs = torch.tensor([[[0.0, 0.0], [0.5, 0.0], [0.1, 0.0], [0.3, 0.0], [0.9, 0.9]]])
    td = TensorDict({"locs": locs}, batch_size=[1])
    partition = torch.tensor([[1, 3, 2, 0, 4, 0]])
    adapter = TSPAdapter(td, partition)
    subprobs = list(adapter.get_batched_subprobs())
    assert len(subprobs) == 1 and subprobs[0].subprob_coordinates.shape == (3, 2)  # no depot, [4] skipped
    adapter.update_actions(subprobs[0], greedy_tsp_solver(subprobs[0].subprob_coordinates))
    assert adapter.get_actions().tolist() == [[1, 3, 2, 0, 4, 0]]  # nearest neighbour from customer 1
    with pytest.raises(DecodeError):
        adapter.update_actions(subprobs[0], torch.tensor([0, 0, 1]))
    with pytest.raises(DecodeError):
        TSPAdapter(td, partition.repeat(2, 1))
    assert get_adapter("cvrp") is VRPAdapter and get_adapter("unknown") is TSPAdapter


@pytest.mark.parametrize("env_name", SUPPORTED_ENVS)
def test_forward_samples_valid_improved_partitions(env_name: str) -> None:
    env, td = make_batch(env_name)
    policy = make_policy(env_name)
    out = policy(td, env, phase="train")
    rows = BATCH * SAMPLES
    check_policy_output(out, batch_size=rows)
    assert out["partition_actions"].shape == out["actions"].shape
    assert torch.isfinite(out["log_likelihood"]).all()
    assert not out["reward"].requires_grad
    td_rows = batchify(td, SAMPLES)
    assert env.check_solution(td_rows, out["partition_actions"]).all()
    assert env.check_solution(td_rows, out["actions"]).all()
    torch.testing.assert_close(-out["reward"], env.evaluate(td_rows, out["actions"])["cost"])
    # Local construction only reorders customers inside each route; depots stay where they were.
    assert route_sets(out["actions"]) == route_sets(out["partition_actions"])
    assert torch.equal(out["actions"] == 0, out["partition_actions"] == 0)


@pytest.mark.parametrize("env_name", SUPPORTED_ENVS)
def test_select_best_and_single_partition_decoding(env_name: str) -> None:
    env, td = make_batch(env_name)
    policy = make_policy(env_name)
    policy.manual_seed(42)
    every = policy(td, env, strategy="multistart_sampling")
    policy.manual_seed(42)
    best = policy(td, env, strategy="multistart_sampling", select_best=True)
    check_policy_output(best, batch_size=BATCH)
    torch.testing.assert_close(best["reward"], every["reward"].view(BATCH, SAMPLES).max(dim=1).values)
    greedy = policy(td, env, strategy="greedy")
    check_policy_output(greedy, batch_size=BATCH)
    res = evaluate_policy(policy, env, td, strategy="multistart_greedy")
    assert res["valid"].all() and res["reward"].shape == (BATCH,)


def test_custom_local_solver_and_configuration_errors() -> None:
    env, td = make_batch("cvrp")
    calls: list[int] = []

    def identity(coords: torch.Tensor) -> torch.Tensor:
        calls.append(coords.size(0))
        return torch.arange(coords.size(0))

    out = make_policy("cvrp", subprob_solver=identity)(td, env, strategy="multistart_sampling")
    assert calls and torch.equal(out["actions"], out["partition_actions"])
    with pytest.raises(ConfigurationError):
        make_policy("op")
    with pytest.raises(ConfigurationError):
        make_policy("cvrp", subprob_solver="lkh")


def test_gradients_reach_the_partition_encoder() -> None:
    env, td = make_batch("cvrp")
    policy = make_policy("cvrp")
    policy(td, env, phase="train")["log_likelihood"].sum().backward()
    assert policy.encoder is not None
    grads = [p.grad for p in policy.encoder.parameters() if p.grad is not None]
    assert grads and any(float(g.abs().sum()) > 0 for g in grads)


@pytest.mark.parametrize("env_name", SUPPORTED_ENVS)
def test_reinforce_with_the_shared_sample_baseline(env_name: str) -> None:
    env, _ = make_batch(env_name)
    policy = make_policy(env_name)
    before = [p.detach().clone() for p in policy.parameters()]
    algo = REINFORCE(env, policy, baseline="pomo", num_starts=SAMPLES, optimizer_kwargs={"lr": 1e-3}, seed=0)
    for _ in range(3):
        metrics = algo.train_step(env.generator(batch_size=[BATCH]))
        assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values())
        assert abs(metrics["advantage"]) < 1e-5  # the per-instance mean over the samples
    assert any(not torch.equal(a, b) for a, b in zip(before, policy.parameters(), strict=True))
    assert algo.validate(env.generator(batch_size=[BATCH]))["valid"].all()


def test_seeded_decoding_is_deterministic() -> None:
    env, td = make_batch("cvrp")
    first = make_policy("cvrp", seed=5)(td, env, strategy="multistart_sampling")
    second = make_policy("cvrp", seed=5)(td, env, strategy="multistart_sampling")
    assert torch.equal(first["actions"], second["actions"])
    torch.testing.assert_close(first["log_likelihood"], second["log_likelihood"])


def test_registry_lookup_after_load_all() -> None:
    failures = load_all()
    assert "glop" not in failures
    assert "glop" in loaded_subpackages()
    assert get_model("nco_glop") is GLOPPolicy
