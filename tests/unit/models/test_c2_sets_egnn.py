"""Tests for the E(n)-equivariant GNN, src/models/sets/egnn.py."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
import torch
from src.exceptions import ConfigurationError
from src.models.sets import EGCL, EGNN
from src.utils.registry import MODEL_REGISTRY

N_NODES = 5


@pytest.fixture(autouse=True)
def few_threads() -> Iterator[None]:
    """Run on two threads: these tiny models are faster without thread contention on a busy host."""
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def random_orthogonal(n: int, gen: torch.Generator, reflect: bool) -> torch.Tensor:
    """Random float64 orthogonal matrix via QR; ``reflect`` forces determinant -1."""
    q, r = torch.linalg.qr(torch.randn(n, n, generator=gen, dtype=torch.float64))
    q = q * torch.sign(torch.diagonal(r))
    if (torch.det(q) < 0) != reflect:
        q[:, 0] = -q[:, 0]
    return q


def random_graph(batch: int, n: int, gen: torch.Generator) -> torch.Tensor:
    """Random symmetric weighted dense adjacency (about half the edges present), float64."""
    w = torch.rand(batch, n, n, generator=gen, dtype=torch.float64)
    keep = (torch.rand(batch, n, n, generator=gen) < 0.5).to(torch.float64)
    adj = w * keep
    return (adj + adj.transpose(1, 2)) / 2


def pair_energy(x: torch.Tensor) -> torch.Tensor:
    """Synthetic energy ``sum_{i<j} (||x_i - x_j|| - 1)^2`` per configuration."""
    d = torch.cdist(x, x)
    return ((d - 1.0) ** 2).triu(1).sum((1, 2))


def test_registry_lookup() -> None:
    assert MODEL_REGISTRY.get("egnn") is EGNN


def test_shapes_and_config_errors() -> None:
    torch.manual_seed(0)
    model = EGNN(4, hidden_dim=16, out_node_dim=3, n_layers=2, edge_dim=2, attention=True)
    h, x, adj = torch.randn(2, 6, 4), torch.randn(2, 6, 3), torch.ones(2, 6, 6)
    h_out, x_out = model(h, x, adj, edge_attr=torch.randn(2, 6, 6, 2))
    assert h_out.shape == (2, 6, 3) and x_out.shape == (2, 6, 3)
    assert model(h, x, adj, edge_attr=torch.randn(2, 6, 6, 2), return_embedding=True)[0].shape == (2, 6, 16)
    with pytest.raises(ConfigurationError):
        EGCL(4, 4, 8, coords_agg="max")


@pytest.mark.parametrize("reflect", [False, True])
@pytest.mark.parametrize(
    "options",
    [{}, {"attention": True, "normalize": True, "tanh": True}, {"coords_agg": "sum"}],
)
def test_e_n_equivariance_float64(reflect: bool, options: dict[str, object]) -> None:
    """f(Rx + t) = R f(x) + t for coordinates and invariant h, to 1e-5 in float64."""
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(1)
    model = EGNN(3, hidden_dim=16, out_node_dim=2, n_layers=3, **options).double().eval()  # type: ignore[arg-type]
    h = torch.randn(2, 7, 3, generator=gen, dtype=torch.float64)
    x = torch.randn(2, 7, 3, generator=gen, dtype=torch.float64)
    adj = random_graph(2, 7, gen)
    rot = random_orthogonal(3, gen, reflect)
    t = torch.randn(1, 1, 3, generator=gen, dtype=torch.float64)
    with torch.no_grad():
        h0, x0 = model(h, x, adj)
        h1, x1 = model(h, x @ rot.T + t, adj)
    assert torch.allclose(x1, x0 @ rot.T + t, atol=1e-5)
    assert torch.allclose(h1, h0, atol=1e-5)
    assert not torch.allclose(x0, x, atol=1e-6)  # coordinates were actually updated


def test_permutation_equivariance_and_node_mask() -> None:
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(2)
    model = EGNN(2, hidden_dim=16, n_layers=2).double().eval()
    h = torch.randn(1, 6, 2, generator=gen, dtype=torch.float64)
    x = torch.randn(1, 6, 3, generator=gen, dtype=torch.float64)
    adj = random_graph(1, 6, gen)
    perm = torch.randperm(6)
    with torch.no_grad():
        h0, x0 = model(h, x, adj)
        h1, x1 = model(h[:, perm], x[:, perm], adj[:, perm][:, :, perm])
        assert torch.allclose(h0[:, perm], h1, atol=1e-8) and torch.allclose(x0[:, perm], x1, atol=1e-8)
        pad_h = torch.cat([h, torch.randn(1, 3, 2, dtype=torch.float64)], dim=1)
        pad_x = torch.cat([x, torch.randn(1, 3, 3, dtype=torch.float64)], dim=1)
        pad_adj = torch.rand(1, 9, 9, dtype=torch.float64)
        pad_adj[:, :6, :6] = adj
        mask = torch.tensor([[True] * 6 + [False] * 3])
        h2, x2 = model(pad_h, pad_x, pad_adj, mask)
        assert torch.allclose(h2[:, :6], h0, atol=1e-8) and torch.allclose(x2[:, :6], x0, atol=1e-8)
        assert torch.equal(h2[:, 6:], torch.zeros_like(h2[:, 6:])) and torch.equal(x2[:, 6:], pad_x[:, 6:])
        assert torch.allclose(h2.sum(1), h0.sum(1), atol=1e-8)


def test_seeded_determinism() -> None:
    h, x, adj = (
        torch.ones(1, 4, 1),
        torch.randn(1, 4, 3, generator=torch.Generator().manual_seed(1)),
        torch.ones(1, 4, 4),
    )
    torch.manual_seed(13)
    a = EGNN(1, hidden_dim=8, n_layers=2)(h, x, adj)
    torch.manual_seed(13)
    b = EGNN(1, hidden_dim=8, n_layers=2)(h, x, adj)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


def test_regresses_pairwise_distance_energy() -> None:
    """5 nodes in 3-D, E = sum_{i<j} (d_ij - 1)^2 (variance ~75): held-out MSE < 1.5, i.e. < 2% of variance."""
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(0)
    model = EGNN(1, hidden_dim=32, out_node_dim=1, n_layers=3)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    def predict(x: torch.Tensor) -> torch.Tensor:
        b = x.size(0)
        h_out, _ = model(torch.ones(b, N_NODES, 1), x, torch.ones(b, N_NODES, N_NODES))
        return h_out.sum((1, 2))

    for _ in range(400):
        x = 0.8 * torch.randn(64, N_NODES, 3, generator=gen)
        loss = ((predict(x) - pair_energy(x)) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    xt = 0.8 * torch.randn(512, N_NODES, 3, generator=torch.Generator().manual_seed(9))
    et = pair_energy(xt)
    with torch.no_grad():
        mse = float(((predict(xt) - et) ** 2).mean())
    assert mse < 1.5
    assert mse < 0.02 * float(et.var())
