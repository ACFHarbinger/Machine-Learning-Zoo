"""Tests of the hybrid attention models and their local-search operators (src.models.nco.hybrid_attention_model)."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
import torch
from src.envs.routing import get_env
from src.exceptions import ConfigurationError
from src.models.nco import load_all
from src.models.nco.common import check_policy_output
from src.models.nco.hybrid_attention_model import (
    HybridTwoStagePolicy,
    ImprovementStepDecoder,
    LocalSearchRefiner,
    NeuralHeuristicHybrid,
    actions_to_tours,
    constructive_init_solver,
    random_init_solver,
    tour_length,
    vectorized_relocate,
    vectorized_swap,
    vectorized_two_opt,
)
from src.models.registry import MODEL_REGISTRY
from src.pipeline.nco import REINFORCE

from .tiny_models import heuristic_policy, tiny_policy

NUM_LOC = 10
BATCH = 4


@pytest.fixture(autouse=True, scope="module")
def _single_torch_thread() -> Iterator[None]:
    """Run the tiny models on one intra-op thread."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def random_problem(batch: int = 8, num_loc: int = 12, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Random closed tours and their Euclidean distance matrices."""
    gen = torch.Generator().manual_seed(seed)
    locs = torch.rand(batch, num_loc + 1, 2, generator=gen)
    perm = torch.rand(batch, num_loc, generator=gen).argsort(dim=-1) + 1
    zeros = torch.zeros(batch, 1, dtype=torch.long)
    return torch.cat([zeros, perm, zeros], dim=1), torch.cdist(locs, locs)


def assert_closed_permutation(tours: torch.Tensor, num_loc: int) -> None:
    """Depot at both ends and every customer exactly once."""
    assert (tours[:, 0] == 0).all() and (tours[:, -1] == 0).all()
    assert torch.equal(tours[:, 1:-1].sort(dim=1).values, torch.arange(1, num_loc + 1).expand(tours.size(0), -1))


def hybrid(seed: int = 0, **kwargs: object) -> HybridTwoStagePolicy:
    """Tiny two-stage policy."""
    torch.manual_seed(seed)
    options = {"embed_dim": 16, "hidden_dim": 32, "n_encode_layers": 1, "n_heads": 2, "refine_steps": 3}
    options.update(kwargs)
    return HybridTwoStagePolicy("tsp", seed=seed, dropout_rate=0.0, **options)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------------------------- operators


@pytest.mark.parametrize("operator", [vectorized_two_opt, vectorized_relocate, vectorized_swap])
def test_operators_keep_a_permutation_and_never_lengthen(operator: object) -> None:
    tours, dist = random_problem()
    before = tour_length(tours, dist)
    original = tours.clone()
    out = operator(tours, dist, max_iterations=50, generator=torch.Generator().manual_seed(0))  # type: ignore[operator]
    assert torch.equal(tours, original)  # inputs are not modified
    assert_closed_permutation(out, 12)
    after = tour_length(out, dist)
    assert (after <= before + 1e-5).all() and (after < before - 1e-3).any()


def test_two_opt_reaches_a_two_opt_local_optimum() -> None:
    tours, dist = random_problem(batch=4)
    out = vectorized_two_opt(tours, dist, max_iterations=500)
    assert torch.equal(vectorized_two_opt(out, dist, max_iterations=5), out)


def test_relocate_to_an_earlier_position_moves_the_node() -> None:
    """Regression: upstream duplicated the node when it moved left (j < i) and lost its neighbour."""
    locs = torch.tensor([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [1.0, 0.5]])
    dist = torch.cdist(locs, locs).unsqueeze(0)
    tours = torch.tensor([[0, 1, 2, 3, 4, 0]])  # node 4 (position 4) belongs after node 1 (position 1)
    for seed in range(5):  # several sampled move sequences (seeds 1 and 3 hit a left move first)
        out = vectorized_relocate(tours, dist, max_iterations=300, generator=torch.Generator().manual_seed(seed))
        assert_closed_permutation(out, 4)
        assert torch.equal(out, torch.tensor([[0, 1, 4, 2, 3, 0]]))


def test_swap_of_adjacent_nodes_uses_the_true_gain() -> None:
    """Regression: upstream counted the edge between adjacent nodes twice and accepted worsening swaps."""
    locs = torch.tensor([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]])
    dist = torch.cdist(locs, locs).unsqueeze(0)
    tours = torch.tensor([[0, 1, 2, 3, 0]])  # optimal: every swap lengthens it
    out = vectorized_swap(tours, dist, max_iterations=200, generator=torch.Generator().manual_seed(0))
    assert torch.equal(out, tours)


def test_actions_to_tours_drops_depot_visits() -> None:
    tours = actions_to_tours(torch.tensor([[2, 0, 1, 3, 0, 0]]), num_nodes=4)
    assert torch.equal(tours, torch.tensor([[0, 2, 1, 3, 0]]))


# ---------------------------------------------------------------------------------------------- two-stage policy


def test_improvement_step_decoder_shapes() -> None:
    logits, mask = ImprovementStepDecoder(embed_dim=16, n_operators=5, hidden_dim=8)(None, torch.randn(3, 7, 16))  # type: ignore[arg-type]
    assert logits.shape == (3, 5) and mask.all()


@pytest.mark.parametrize("strategy", ["greedy", "sampling"])
def test_two_stage_forward_shapes_validity_and_log_probs(strategy: str) -> None:
    env = get_env("tsp", num_loc=NUM_LOC, seed=0)
    instances = env.generator(batch_size=[BATCH])
    solvers = {"random": random_init_solver, "nearest": constructive_init_solver(heuristic_policy("tsp"))}
    policy = hybrid(init_solvers=solvers)
    out = policy(env.reset(instances), env, strategy=strategy)
    check_policy_output(out, batch_size=BATCH)
    assert env.check_solution(instances, out["actions"]).all()
    assert torch.isfinite(out["log_likelihood"]).all()
    assert out["init_choice"].shape == (BATCH,) and int(out["init_choice"].max()) < 2
    locs = env.reset(instances)["locs"]
    torch.testing.assert_close(out["reward"], -tour_length(out["tours"], torch.cdist(locs, locs)))
    if strategy == "greedy":
        assert (out["log_likelihood"] == 0).all()
    else:
        assert (out["log_likelihood"] < 0).all()


def test_refinement_never_worsens_the_initial_tours() -> None:
    env = get_env("tsp", num_loc=NUM_LOC, seed=0)
    instances = env.generator(batch_size=[BATCH])
    td = env.reset(instances)
    nearest = heuristic_policy("tsp")(td, env, strategy="greedy")
    policy = hybrid(init_solvers={"nearest": constructive_init_solver(heuristic_policy("tsp"))}, refine_steps=4)
    out = policy(td, env, strategy="greedy")
    assert (out["reward"] >= nearest["reward"] - 1e-5).all()


def test_two_stage_gradients_reach_the_encoder() -> None:
    env = get_env("tsp", num_loc=NUM_LOC, seed=0)
    policy = hybrid()
    out = policy(env.reset(env.generator(batch_size=[BATCH])), env, strategy="sampling")
    out["log_likelihood"].sum().backward()
    for module in (policy.encoder, policy.init_embedding, policy.improvement_decoder):
        grads = [p.grad for p in module.parameters()]  # type: ignore[union-attr]
        assert all(g is not None for g in grads) and any(g.abs().sum() > 0 for g in grads)  # type: ignore[union-attr]


def test_two_stage_reinforce_training_steps_finite() -> None:
    env = get_env("tsp", num_loc=NUM_LOC, seed=0)
    policy = hybrid()
    algo = REINFORCE(env, policy, baseline="exponential", optimizer_kwargs={"lr": 1e-3}, seed=0)
    before = [p.detach().clone() for p in policy.improvement_decoder.parameters()]
    for _ in range(3):
        metrics = algo.train_step(env.generator(batch_size=[BATCH]))
        assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values())
    assert any(not torch.equal(b, p) for b, p in zip(before, policy.improvement_decoder.parameters()))


def test_two_stage_seeded_determinism() -> None:
    env = get_env("tsp", num_loc=NUM_LOC, seed=0)
    instances = env.generator(batch_size=[BATCH])
    outs = [hybrid(seed=4)(env.reset(instances), env, strategy="sampling") for _ in range(2)]
    assert torch.equal(outs[0]["actions"], outs[1]["actions"])
    torch.testing.assert_close(outs[0]["log_likelihood"], outs[1]["log_likelihood"])


def test_two_stage_rejects_other_problems() -> None:
    with pytest.raises(ConfigurationError):
        HybridTwoStagePolicy("cvrp")


# ---------------------------------------------------------------------------------------------- neural + heuristic


def test_neural_heuristic_hybrid_refines_the_neural_solution() -> None:
    env = get_env("tsp", num_loc=NUM_LOC, seed=0)
    instances = env.generator(batch_size=[BATCH])
    td = env.reset(instances)
    neural = tiny_policy("tsp")
    neural_out = neural(td, env, strategy="greedy")
    out = NeuralHeuristicHybrid(neural, LocalSearchRefiner(seed=0))(td, env, strategy="greedy")
    assert env.check_solution(instances, out["actions"]).all()
    assert (out["reward"] >= neural_out["reward"] - 1e-5).all() and (out["reward"] > neural_out["reward"] + 1e-3).any()


def test_registry_lookup_after_load_all() -> None:
    assert "hybrid_attention_model" not in load_all()
    assert MODEL_REGISTRY.get("nco_hybrid_two_stage") is HybridTwoStagePolicy
    assert MODEL_REGISTRY.get("nco_neural_heuristic_hybrid") is NeuralHeuristicHybrid
