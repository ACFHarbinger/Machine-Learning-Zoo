"""Tests of the graph encoders (GAT, GAC, GCN, GGAC, MLP, TGC) and their graph inputs, plugged into the
autoregressive policy through :class:`GraphEncoderAdapter`."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, cast

import pytest
import torch
from src.envs.routing import get_env
from src.exceptions import ConfigurationError
from src.models.nco.common import AutoregressivePolicy
from src.models.nco.subnets.encoders.gac import GraphAttConvEncoder
from src.models.nco.subnets.encoders.gat import GraphAttentionEncoder
from src.models.nco.subnets.encoders.gcn import GraphConvolutionEncoder
from src.models.nco.subnets.encoders.ggac import GatedGraphAttConvEncoder
from src.models.nco.subnets.encoders.graph_inputs import (
    adjacency_to_edge_index,
    edge_index_to_adjacency,
    full_adjacency,
    knn_adjacency,
)
from src.models.nco.subnets.encoders.mlp import MLPEncoder
from src.models.nco.subnets.encoders.tgc import TransGraphConvEncoder
from src.models.nco.subnets.factories import GraphEncoderAdapter
from src.models.nco.subnets.modules import get_distance_matrix
from src.pipeline.nco import REINFORCE
from tensordict import TensorDict

from .tiny_models import TinyPointerDecoder

ENV_NAMES = ["tsp", "cvrp", "op", "pctsp"]
EMBED_DIM = 16
NUM_LOC = 10
BATCH = 4
K = 3

#: Small configuration of every encoder (GCN and MLP take their width from feed_forward_hidden).
ENCODER_KWARGS: dict[str, dict[str, Any]] = {
    "gat": {"n_heads": 2, "n_layers": 2, "feed_forward_hidden": 32},
    "gac": {"n_heads": 2, "n_layers": 2, "feed_forward_hidden": 32},
    "tgc": {"n_heads": 2, "n_layers": 1, "n_sublayers": 1, "feed_forward_hidden": 32},
    "ggac": {"n_heads": 2, "n_layers": 2, "feed_forward_hidden": 32},
    "gcn": {"n_layers": 2, "feed_forward_hidden": EMBED_DIM},
    "mlp": {"n_layers": 2, "feed_forward_hidden": EMBED_DIM},
}
ENCODER_CLASSES = {
    "gat": GraphAttentionEncoder,
    "gac": GraphAttConvEncoder,
    "tgc": TransGraphConvEncoder,
    "ggac": GatedGraphAttConvEncoder,
    "gcn": GraphConvolutionEncoder,
    "mlp": MLPEncoder,
}
GRAPH_ENCODERS = ["gac", "tgc", "ggac", "gcn"]


@pytest.fixture(autouse=True, scope="module")
def _single_torch_thread() -> Iterator[None]:
    """Run this module's tiny models on one intra-op thread (oversubscription makes them >10x slower)."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _policy(env_name: str, encoder: str, seed: int = 0, **overrides: Any) -> AutoregressivePolicy:
    torch.manual_seed(seed)
    kwargs = {**ENCODER_KWARGS[encoder], **overrides}
    adapter = GraphEncoderAdapter(env_name, encoder, embed_dim=EMBED_DIM, k_neighbors=K, **kwargs)
    decoder = TinyPointerDecoder(env_name, EMBED_DIM)
    return AutoregressivePolicy(adapter, decoder, env_name=env_name, embed_dim=EMBED_DIM, seed=seed)


def _reset(env_name: str, seed: int = 0, batch: int = BATCH) -> tuple[Any, TensorDict]:
    env = get_env(env_name, num_loc=NUM_LOC, seed=seed)
    return env, env.reset(env.generator(batch_size=[batch]))


def _inner(policy: AutoregressivePolicy) -> torch.nn.Module:
    return cast(GraphEncoderAdapter, policy.encoder).encoder


class TestGraphInputs:
    def test_knn_adjacency_matches_brute_force(self) -> None:
        torch.manual_seed(0)
        locs = torch.rand(3, NUM_LOC + 1, 2)
        adj = knn_adjacency(locs, k_neighbors=K)
        assert adj.shape == (3, NUM_LOC + 1, NUM_LOC + 1) and adj.dtype == torch.bool
        assert not adj.diagonal(dim1=1, dim2=2).any()
        # The depot is connected to and from every other node.
        assert adj[:, 0, 1:].all() and adj[:, 1:, 0].all()
        # Each customer has exactly its K nearest other customers.
        dist = get_distance_matrix(locs[:, 1:])
        for b in range(3):
            for i in range(NUM_LOC):
                order = [j for j in dist[b, i].argsort().tolist() if j != i][:K]
                assert set((adj[b, i + 1, 1:].nonzero().flatten()).tolist()) == set(order)

    def test_float_and_complete_graphs(self) -> None:
        locs = torch.rand(2, NUM_LOC + 1, 2, generator=torch.Generator().manual_seed(1))
        assert torch.equal(knn_adjacency(locs, None), full_adjacency(2, NUM_LOC + 1))
        assert torch.equal(knn_adjacency(locs, NUM_LOC - 1), full_adjacency(2, NUM_LOC + 1))
        half = knn_adjacency(locs, 0.5)
        assert int(half[0, 1, 1:].sum()) == NUM_LOC // 2

    def test_edge_index_round_trip(self) -> None:
        locs = torch.rand(2, 7, 2, generator=torch.Generator().manual_seed(2))
        adj = knn_adjacency(locs, 2)
        edge_index = adjacency_to_edge_index(adj)
        assert edge_index.shape[:2] == (2, 2)
        assert torch.equal(edge_index_to_adjacency(edge_index, 7), adj)
        uneven = adj.clone()
        uneven[0, 1, 2] = ~uneven[0, 1, 2]
        with pytest.raises(ConfigurationError):
            adjacency_to_edge_index(uneven)


@pytest.mark.parametrize("env_name", ENV_NAMES)
@pytest.mark.parametrize("encoder", list(ENCODER_KWARGS))
def test_forward_on_every_problem(encoder: str, env_name: str) -> None:
    env, td = _reset(env_name)
    policy = _policy(env_name, encoder)
    assert isinstance(_inner(policy), ENCODER_CLASSES[encoder])
    hidden = policy.encode(td)
    assert hidden.shape == (BATCH, NUM_LOC + 1, EMBED_DIM)
    assert torch.isfinite(hidden).all()
    for strategy in ("sampling", "greedy"):
        out = policy(td, env, strategy=strategy)
        assert out["actions"].shape[0] == BATCH and out["actions"].dtype == torch.long
        assert out["log_likelihood"].shape == (BATCH,)
        assert torch.isfinite(out["log_likelihood"]).all() and torch.isfinite(out["reward"]).all()
        assert bool(env.check_solution(td, out["actions"]).all())


@pytest.mark.parametrize("encoder", list(ENCODER_KWARGS))
def test_gradients_reach_every_encoder_parameter(encoder: str) -> None:
    env, td = _reset("cvrp")
    policy = _policy("cvrp", encoder)
    out = policy(td, env, strategy="sampling")
    (-out["log_likelihood"].mean()).backward()
    inner = _inner(policy)
    # The encoders return node features only, so the edge norm of the last gated convolution has no effect.
    last = len(cast(torch.nn.ModuleList, inner.layers)) - 1
    unused = (f"layers.{last}.norm_e.", f"layers.{last}.gated_gcn.norm_e.")
    missing = [
        name
        for name, p in inner.named_parameters()
        if (p.grad is None or not bool(p.grad.abs().sum() > 0)) and not name.startswith(unused)
    ]
    assert not missing, missing
    assert all(bool(torch.isfinite(p.grad).all()) for p in inner.parameters() if p.grad is not None)


@pytest.mark.parametrize("encoder", list(ENCODER_KWARGS))
def test_three_reinforce_steps(encoder: str) -> None:
    env = get_env("tsp", num_loc=NUM_LOC, seed=0)
    policy = _policy("tsp", encoder)
    algo = REINFORCE(env, policy, baseline="exponential", optimizer_kwargs={"lr": 1e-3}, seed=0)
    before = [p.detach().clone() for p in _inner(policy).parameters()]
    for _ in range(3):
        metrics = algo.train_step(env.generator(batch_size=[BATCH]))
        assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values()), metrics
        assert metrics["grad_norm"] > 0
    after = list(_inner(policy).parameters())
    assert any(not torch.equal(a, b) for a, b in zip(before, after, strict=True))


@pytest.mark.parametrize("encoder", list(ENCODER_KWARGS))
def test_seeded_determinism(encoder: str) -> None:
    env, td = _reset("cvrp")
    outs = []
    for _ in range(2):
        policy = _policy("cvrp", encoder, seed=3)
        torch.manual_seed(11)  # output dropout draws from the global generator
        outs.append(policy(td, env, strategy="sampling"))
    assert torch.equal(outs[0]["actions"], outs[1]["actions"])
    assert torch.equal(outs[0]["log_likelihood"], outs[1]["log_likelihood"])


class TestGraphStructure:
    """The graph encoders must use the adjacency the right way round (an inverted mask still trains)."""

    @staticmethod
    def _two_components(num_nodes: int = 8) -> torch.Tensor:
        half = num_nodes // 2
        adj = torch.zeros(num_nodes, num_nodes, dtype=torch.bool)
        adj[:half, :half] = True
        adj[half:, half:] = True
        adj &= ~torch.eye(num_nodes, dtype=torch.bool)
        return adj.unsqueeze(0).expand(2, -1, -1).clone()

    @staticmethod
    def _local_encoder(name: str) -> tuple[torch.nn.Module, Any]:
        torch.manual_seed(0)
        common = {"normalization": "layer", "dropout_rate": 0.0, "feed_forward_hidden": 32}
        if name == "tgc":
            enc: torch.nn.Module = TransGraphConvEncoder(
                n_heads=2, embed_dim=EMBED_DIM, n_layers=1, n_sublayers=1, **common
            )
            return enc, lambda x, adj: enc(x, adj)
        if name == "ggac":
            enc = GatedGraphAttConvEncoder(n_heads=2, embed_dim=EMBED_DIM, n_layers=2, **common)
            return enc, lambda x, adj: enc(x, mask=~adj)
        enc = GraphConvolutionEncoder(n_layers=2, feed_forward_hidden=EMBED_DIM, norm="layer")
        return enc, lambda x, adj: enc(x, adj)

    @pytest.mark.parametrize("name", ["tgc", "ggac", "gcn"])
    def test_information_stays_inside_a_component(self, name: str) -> None:
        enc, run = self._local_encoder(name)
        enc.eval()
        adj = self._two_components()
        x = torch.randn(2, 8, EMBED_DIM, generator=torch.Generator().manual_seed(5))
        base = run(x, adj)
        far = x.clone()
        far[:, 6] += 3.0  # node 6 is in the other component of nodes 0..3
        out_far = run(far, adj)
        assert torch.allclose(out_far[:, :4], base[:, :4], atol=1e-6)
        assert not torch.allclose(out_far[:, 4:], base[:, 4:], atol=1e-4)
        near = x.clone()
        near[:, 2] += 3.0  # node 2 is a neighbour of nodes 0, 1 and 3
        out_near = run(near, adj)
        assert not torch.allclose(out_near[:, [0, 1, 3]], base[:, [0, 1, 3]], atol=1e-4)

    @pytest.mark.parametrize("encoder", list(ENCODER_KWARGS))
    def test_only_graph_encoders_read_the_edges(self, encoder: str) -> None:
        _, td = _reset("tsp")
        policy = _policy("tsp", encoder, dropout_rate=0.0)
        policy.eval()
        adapter = cast(GraphEncoderAdapter, policy.encoder)
        knn = adapter(td)
        td_full = td.clone()
        td_full["edges"] = full_adjacency(BATCH, NUM_LOC + 1)
        complete = adapter(td_full)
        if encoder in GRAPH_ENCODERS:
            assert not torch.allclose(knn, complete, atol=1e-5)
        else:
            assert torch.allclose(knn, complete)

    def test_gcn_sparse_and_dense_edges_agree(self) -> None:
        torch.manual_seed(0)
        enc = GraphConvolutionEncoder(n_layers=2, feed_forward_hidden=EMBED_DIM)
        locs = torch.rand(3, 7, 2)
        adj = knn_adjacency(locs, 2)
        x = torch.randn(3, 7, EMBED_DIM)
        assert torch.allclose(enc(x, adj), enc(x, adjacency_to_edge_index(adj)), atol=1e-6)

    def test_gcn_two_node_graphs_are_read_by_dtype(self) -> None:
        torch.manual_seed(0)
        enc = GraphConvolutionEncoder(n_layers=1, feed_forward_hidden=EMBED_DIM)
        x = torch.randn(3, 2, EMBED_DIM)
        dense = torch.tensor([[False, True], [False, False]]).expand(3, 2, 2)  # only 0 -> 1
        sparse = adjacency_to_edge_index(dense)  # [3, 2, 1] long
        assert torch.allclose(enc(x, dense), enc(x, sparse), atol=1e-6)
        # An integer [B, 2, 2] tensor is an edge list (here 0 -> 1 twice), a bool one a dense adjacency.
        pairs = torch.tensor([[0, 0], [1, 1]]).expand(3, 2, 2)
        assert torch.allclose(enc(x, pairs), enc(x, dense), atol=1e-6)
        assert not torch.allclose(enc(x, dense), enc(x, dense.transpose(1, 2)), atol=1e-6)

    def test_adapter_depot_hub_follows_the_state(self) -> None:
        _, td = _reset("tsp")
        hub = GraphEncoderAdapter("tsp", "gat", embed_dim=EMBED_DIM, k_neighbors=2, n_heads=2, n_layers=1)
        plain = GraphEncoderAdapter(
            "tsp", "gat", embed_dim=EMBED_DIM, k_neighbors=2, n_heads=2, n_layers=1, add_depot=False
        )
        locs = cast(torch.Tensor, td["locs"])
        assert torch.equal(hub.adjacency(td), knn_adjacency(locs, 2, add_depot=True))
        assert torch.equal(plain.adjacency(td), knn_adjacency(locs, 2, add_depot=False))
        assert int(plain.adjacency(td).sum(-1).max()) == 2  # no hub row


class TestConfiguration:
    @pytest.mark.parametrize("cls", [GraphAttConvEncoder, TransGraphConvEncoder])
    def test_max_aggregation_needs_one_shared_adjacency(self, cls: type[torch.nn.Module]) -> None:
        torch.manual_seed(0)
        agg_kw = {"aggregate": "max"} if cls is GraphAttConvEncoder else {"agg": "max"}
        layers_kw = {"n_sublayers": 1} if cls is TransGraphConvEncoder else {}
        enc = cls(n_heads=2, embed_dim=EMBED_DIM, n_layers=1, feed_forward_hidden=32, **agg_kw, **layers_kw)
        x = torch.randn(2, 6, EMBED_DIM)
        shared = full_adjacency(2, 6)
        assert enc(x, shared).shape == (2, 6, EMBED_DIM)
        per_instance = knn_adjacency(torch.rand(2, 6, 2, generator=torch.Generator().manual_seed(0)), 2)
        with pytest.raises(ConfigurationError):
            enc(x, per_instance)

    def test_width_mismatch_is_reported(self) -> None:
        with pytest.raises(ConfigurationError):
            GraphEncoderAdapter("tsp", "gcn", embed_dim=EMBED_DIM, n_layers=1, feed_forward_hidden=2 * EMBED_DIM)

    def test_gac_layer_without_adjacency_is_reported(self) -> None:
        enc = GraphAttConvEncoder(n_heads=2, embed_dim=EMBED_DIM, n_layers=1, feed_forward_hidden=32)
        with pytest.raises(ConfigurationError):
            enc(torch.randn(2, 5, EMBED_DIM))

    def test_ggac_defaults_to_a_complete_graph_without_distances(self) -> None:
        torch.manual_seed(0)
        enc = GatedGraphAttConvEncoder(n_heads=2, embed_dim=EMBED_DIM, n_layers=1, feed_forward_hidden=32)
        enc.eval()
        x = torch.randn(2, 5, EMBED_DIM)
        assert torch.allclose(enc(x), enc(x, mask=torch.zeros(2, 5, 5, dtype=torch.bool)))
        shared = torch.rand(5, 5)
        assert enc(x, dist=shared).shape == (2, 5, EMBED_DIM)
