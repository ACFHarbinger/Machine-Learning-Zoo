"""Tests of the NAR-GNN heatmap policy (src.models.nco.nargnn)."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
import torch
from src.envs.routing import get_env
from src.exceptions import ConfigurationError
from src.models.nco import load_all, loaded_subpackages
from src.models.nco.common.policy_contract import check_policy_output
from src.models.nco.deepaco import ACODecoder
from src.models.nco.nargnn import (
    SUPPORTED_ENVS,
    GNNLayer,
    NARComponentFactory,
    NARGNNEncoder,
    NARGNNNodeEncoder,
    NARGNNPolicy,
    SimpleNARDecoder,
    SimplifiedEdgeEmbedding,
)
from src.models.registry import get_model
from src.pipeline.nco import REINFORCE, evaluate_policy
from tensordict import TensorDict

NUM_LOC = 9  # 10 nodes with the depot
BATCH = 4
EMBED = 16


@pytest.fixture(autouse=True, scope="module")
def _single_torch_thread() -> Iterator[None]:
    """Run the tiny models on one intra-op thread (oversubscription makes them much slower)."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def make_policy(env_name: str, seed: int = 0, **kwargs: Any) -> NARGNNPolicy:
    """A tiny seeded NAR-GNN policy."""
    torch.manual_seed(seed)
    return NARGNNPolicy(
        env_name=env_name,
        embed_dim=EMBED,
        num_layers_graph_encoder=2,
        num_layers_heatmap_generator=2,
        seed=seed,
        **kwargs,
    )


def make_batch(env_name: str, seed: int = 0) -> tuple[Any, TensorDict]:
    """Environment and a reset batch of BATCH instances."""
    env = get_env(env_name, num_loc=NUM_LOC, seed=seed)
    return env, env.reset(env.generator(batch_size=[BATCH]))


@pytest.mark.parametrize("env_name", SUPPORTED_ENVS)
def test_sampling_forward_shapes_and_valid_solutions(env_name: str) -> None:
    env, td = make_batch(env_name)
    policy = make_policy(env_name)
    out = policy(td, env, strategy="sampling")
    check_policy_output(out, batch_size=BATCH)
    assert out["heatmap"].shape == (BATCH, NUM_LOC + 1, NUM_LOC + 1)
    assert out["node_embed"].shape == (BATCH, NUM_LOC + 1, EMBED)
    assert torch.isfinite(out["log_likelihood"]).all()
    assert (out["log_likelihood"] < 0).all()
    assert env.check_solution(td, out["actions"]).all()


@pytest.mark.parametrize("env_name", SUPPORTED_ENVS)
def test_greedy_and_multistart_decoding(env_name: str) -> None:
    env, td = make_batch(env_name)
    policy = make_policy(env_name)
    greedy = policy(td, env, strategy="greedy")
    assert env.check_solution(td, greedy["actions"]).all()
    multi = policy(td, env, strategy="multistart_sampling", num_starts=3)
    assert multi["actions"].shape[0] == BATCH * 3
    best = policy(td, env, strategy="multistart_sampling", num_starts=3, select_best=True)
    check_policy_output(best, batch_size=BATCH)
    assert env.check_solution(td, best["actions"]).all()


@pytest.mark.parametrize("env_name", ["tsp", "cvrp"])
def test_teacher_forcing_reproduces_the_sampled_log_likelihood(env_name: str) -> None:
    env, td = make_batch(env_name)
    policy = make_policy(env_name)
    policy.eval()  # batch norm uses running statistics: both passes see the same heatmap
    with torch.no_grad():
        sampled = policy(td, env, strategy="sampling")
        scored = policy(td, env, actions=sampled["actions"])
    torch.testing.assert_close(scored["log_likelihood"], sampled["log_likelihood"], rtol=1e-4, atol=1e-4)


def test_gradients_reach_every_encoder_block() -> None:
    env, td = make_batch("cvrp")
    policy = make_policy("cvrp")
    policy(td, env, strategy="sampling")["log_likelihood"].sum().backward()
    encoder = policy.encoder
    assert isinstance(encoder, NARGNNEncoder)
    for block in (encoder.init_embedding, encoder.edge_embedding, encoder.graph_network, encoder.heatmap_generator):
        grads = [p.grad for p in block.parameters()]
        assert grads and any(g is not None and float(g.abs().sum()) > 0 for g in grads)
    # As upstream, the heatmap reads only the edge features, so the node update of the LAST layer is unused;
    # every other parameter receives a gradient.
    no_grad = {name for name, p in policy.named_parameters() if p.grad is None}
    assert no_grad == {
        f"encoder.graph_network.layers.1.{mod}.{kind}"
        for mod in ("v_lin1", "v_lin2", "v_bn")
        for kind in ("weight", "bias")
    }


def test_knn_graph_matches_brute_force_neighbours() -> None:
    _, td = make_batch("tsp")
    emb = SimplifiedEdgeEmbedding(embed_dim=EMBED, k_sparse=3)
    graph = emb(td, torch.zeros(BATCH, NUM_LOC + 1, EMBED))
    n = NUM_LOC + 1
    assert graph.edge_index.shape == (2, BATCH * n * 3)
    assert graph.edge_attr.shape == (BATCH * n * 3, EMBED)
    locs = td["locs"]
    for b in range(BATCH):
        dist = torch.cdist(locs[b], locs[b])
        dist.fill_diagonal_(float("inf"))
        for i in range(n):
            expected = set(dist[i].argsort()[:3].tolist())
            sel = graph.edge_index[0] == b * n + i
            assert set((graph.edge_index[1, sel] - b * n).tolist()) == expected


def test_k_sparse_is_capped_on_small_graphs() -> None:
    emb = SimplifiedEdgeEmbedding(embed_dim=EMBED)  # default max(N // 5, 10) > N - 1 here
    assert emb.get_k_sparse(6) == 5
    env = get_env("tsp", num_loc=5, seed=0)
    td = env.reset(env.generator(batch_size=[2]))
    policy = make_policy("tsp")
    out = policy(td, env, strategy="sampling")
    assert env.check_solution(td, out["actions"]).all()
    with pytest.raises(ConfigurationError):
        SimplifiedEdgeEmbedding(embed_dim=EMBED, k_sparse=2.5)  # type: ignore[arg-type]


def test_heatmap_is_floored_outside_the_sparse_graph() -> None:
    env, td = make_batch("tsp")
    policy = make_policy("tsp", k_sparse=3)
    heatmap = policy(td, env, strategy="greedy")["heatmap"]
    on_graph = heatmap > torch.log(torch.tensor(1e-10))
    assert (on_graph.sum(dim=-1) == 3).all()
    assert not on_graph.diagonal(dim1=1, dim2=2).any()


def test_gnn_layer_mean_aggregation_matches_a_loop() -> None:
    torch.manual_seed(0)
    layer = GNNLayer(4).eval()
    x = torch.randn(5, 4)
    edge_index = torch.tensor([[0, 0, 1, 2, 4], [1, 2, 0, 0, 3]])
    w = torch.randn(5, 4)
    new_x, new_w = layer(x, edge_index, w)
    gated = torch.sigmoid(w) * layer.v_lin2(x)[edge_index[1]]
    agg = torch.zeros(5, 4)
    for node in range(5):
        sel = edge_index[0] == node
        if sel.any():
            agg[node] = gated[sel].mean(dim=0)
    expected_x = x + layer.act_fn(layer.v_bn(layer.v_lin1(x) + agg))
    torch.testing.assert_close(new_x, expected_x)
    assert new_w.shape == w.shape


def test_node_encoder_returns_processed_embeddings() -> None:
    _, td = make_batch("op")
    enc = NARGNNNodeEncoder(embed_dim=EMBED, env_name="op", num_layers_graph_encoder=1, num_layers_heatmap_generator=1)
    processed, init = enc(td)
    assert processed.shape == init.shape == (BATCH, NUM_LOC + 1, EMBED)
    assert not torch.allclose(processed, init)


def test_simple_decoder_uses_current_row_or_node_heatmap() -> None:
    env, td = make_batch("tsp")
    heatmap = torch.randn(BATCH, NUM_LOC + 1, NUM_LOC + 1)
    logits, mask = SimpleNARDecoder()(td, heatmap, env)
    torch.testing.assert_close(logits, heatmap[:, 0])
    assert torch.equal(mask, td["action_mask"])
    node_logits, _ = SimpleNARDecoder()(td, heatmap[:, 0], env)
    torch.testing.assert_close(node_logits, heatmap[:, 0])


@pytest.mark.parametrize("env_name", ["tsp", "cvrp", "pctsp"])
def test_reinforce_training_steps_are_finite(env_name: str) -> None:
    env, _ = make_batch(env_name)
    policy = make_policy(env_name)
    before = [p.detach().clone() for p in policy.parameters()]
    algo = REINFORCE(env, policy, baseline="mean", optimizer_kwargs={"lr": 1e-3}, seed=0)
    for _ in range(3):
        metrics = algo.train_step(env.generator(batch_size=[BATCH]))
        assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values())
    assert any(not torch.equal(a, b) for a, b in zip(before, policy.parameters(), strict=True))
    res = evaluate_policy(policy, env, env.generator(batch_size=[BATCH]), strategy="greedy")
    assert res["valid"].all()


def test_seeded_sampling_is_deterministic() -> None:
    env, td = make_batch("cvrp")
    first = make_policy("cvrp", seed=3)(td, env, strategy="sampling")
    second = make_policy("cvrp", seed=3)(td, env, strategy="sampling")
    assert torch.equal(first["actions"], second["actions"])
    torch.testing.assert_close(first["log_likelihood"], second["log_likelihood"])
    policy = make_policy("cvrp", seed=3)
    policy.manual_seed(11)
    a = policy(td, env, strategy="sampling")["actions"]
    policy.manual_seed(11)
    assert torch.equal(a, policy(td, env, strategy="sampling")["actions"])


def test_phase_selects_the_default_strategy() -> None:
    policy = make_policy("tsp")
    assert policy.resolve_strategy(None, "train") == "sampling"
    assert policy.resolve_strategy(None, "test") == "greedy"
    assert policy.resolve_strategy("multistart_greedy", "train") == "multistart_greedy"


def test_factory_builds_the_heatmap_components() -> None:
    factory = NARComponentFactory()
    enc = factory.create_encoder(embed_dim=EMBED, env_name="tsp", num_layers_graph_encoder=1)
    assert isinstance(enc, NARGNNEncoder)
    assert isinstance(factory.create_decoder("nar"), SimpleNARDecoder)
    assert isinstance(factory.create_decoder(), ACODecoder)
    with pytest.raises(ConfigurationError):
        factory.create_decoder("pointer")


def test_registry_lookup_after_load_all() -> None:
    failures = load_all()
    assert "nargnn" not in failures
    assert "nargnn" in loaded_subpackages()
    assert get_model("nco_nargnn") is NARGNNPolicy


def test_missing_encoder_raises_a_configuration_error() -> None:
    env, td = make_batch("tsp")
    policy = make_policy("tsp")
    policy.encoder = None
    with pytest.raises(ConfigurationError):
        policy(td, env)
