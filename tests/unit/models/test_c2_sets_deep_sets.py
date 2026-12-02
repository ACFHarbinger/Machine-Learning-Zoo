"""Tests for Deep Sets, src/models/sets/deep_sets.py."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
import torch
from src.exceptions import ConfigurationError
from src.models.sets import DeepSets, PermEquivariant, masked_pool
from src.utils.registry import MODEL_REGISTRY


@pytest.fixture(autouse=True)
def few_threads() -> Iterator[None]:
    """Run on two threads: these tiny models are faster without thread contention on a busy host."""
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def scalar_sets(batch: int, max_n: int, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """Random scalar sets in ``[0, 1)`` with random sizes ``2..max_n``, right-padded.

    Returns:
        ``(x, mask)`` with shapes ``(batch, max_n, 1)`` and ``(batch, max_n)``.
    """
    x = torch.rand(batch, max_n, 1, generator=gen)
    lengths = torch.randint(2, max_n + 1, (batch,), generator=gen)
    mask = torch.arange(max_n)[None] < lengths[:, None]
    return x, mask


def train_set_regressor(model: torch.nn.Module, target: str, steps: int, seed: int) -> float:
    """Fit ``model`` to the set-sum or set-max of scalar sets and return held-out MSE."""

    def label(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        v = x.squeeze(-1)
        if target == "sum":
            return (v * mask).sum(1, keepdim=True)
        return v.masked_fill(~mask, -1.0).max(1, keepdim=True).values

    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(steps):
        x, mask = scalar_sets(64, 10, gen)
        loss = ((model(x, mask) - label(x, mask)) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    xt, mt = scalar_sets(512, 10, torch.Generator().manual_seed(seed + 1000))
    with torch.no_grad():
        return float(((model(xt, mt) - label(xt, mt)) ** 2).mean())


def test_registry_lookup() -> None:
    assert MODEL_REGISTRY.get("deep_sets") is DeepSets


def test_shapes_and_outputs() -> None:
    torch.manual_seed(0)
    model = DeepSets(3, 5, hidden_dim=16, equivariant_layers=2)
    x = torch.randn(4, 7, 3)
    assert model(x).shape == (4, 5)
    assert model(x, return_embedding=True).shape == (4, 16)
    assert model(x, return_sequence=True).shape == (4, 7, 16)
    assert DeepSets(3, 5, hidden_dim=16, output_type="embedding")(x).shape == (4, 16)


@pytest.mark.parametrize("pool", ["sum", "mean", "max"])
def test_permutation_invariance(pool: str) -> None:
    torch.manual_seed(0)
    model = DeepSets(3, 2, hidden_dim=16, equivariant_layers=2, equivariant_pool=pool, pool=pool).eval()
    x = torch.randn(5, 9, 3)
    perm = torch.randperm(9)
    with torch.no_grad():
        assert torch.allclose(model(x), model(x[:, perm]), atol=1e-5)
        seq = model(x, return_sequence=True)
        assert torch.allclose(seq[:, perm], model(x[:, perm], return_sequence=True), atol=1e-5)


@pytest.mark.parametrize("pool", ["sum", "mean", "max"])
def test_padding_under_mask_is_ignored(pool: str) -> None:
    torch.manual_seed(0)
    model = DeepSets(2, 3, hidden_dim=16, equivariant_layers=1, equivariant_pool=pool, pool=pool).eval()
    real = torch.randn(1, 4, 2)
    padded = torch.cat([real, 100.0 * torch.randn(1, 3, 2)], dim=1)
    mask = torch.tensor([[True] * 4 + [False] * 3])
    with torch.no_grad():
        assert torch.allclose(model(real), model(padded, mask), atol=1e-5)


def test_perm_equivariant_layer_and_masked_pool() -> None:
    torch.manual_seed(0)
    layer = PermEquivariant(3, 4, pool="mean")
    x = torch.randn(2, 6, 3)
    perm = torch.randperm(6)
    assert torch.allclose(layer(x)[:, perm], layer(x[:, perm]), atol=1e-6)
    mask = torch.tensor([[True, True, False, False, False, False]] * 2)
    assert torch.allclose(masked_pool(x, mask, "mean"), x[:, :2].mean(1))
    assert torch.allclose(masked_pool(x, mask, "max"), x[:, :2].max(1).values)
    with pytest.raises(ConfigurationError):
        masked_pool(x, mask, "median")


def test_seeded_determinism() -> None:
    x = torch.randn(2, 5, 3, generator=torch.Generator().manual_seed(1))
    torch.manual_seed(42)
    a = DeepSets(3, 2, hidden_dim=8)(x)
    torch.manual_seed(42)
    b = DeepSets(3, 2, hidden_dim=8)(x)
    assert torch.equal(a, b)


def test_learns_set_sum() -> None:
    """Sum of up to 10 uniform scalars (target variance ~2.5): held-out MSE must fall below 0.02."""
    torch.manual_seed(0)
    mse = train_set_regressor(DeepSets(1, 1, hidden_dim=32, pool="sum"), "sum", steps=600, seed=0)
    assert mse < 0.02


def test_learns_set_max() -> None:
    """Max of up to 10 uniform scalars (target variance ~0.035): held-out MSE must fall below 0.002."""
    torch.manual_seed(0)
    mse = train_set_regressor(DeepSets(1, 1, hidden_dim=32, pool="max"), "max", steps=600, seed=0)
    assert mse < 0.002
