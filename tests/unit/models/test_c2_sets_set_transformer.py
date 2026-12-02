"""Tests for the Set Transformer, src/models/sets/set_transformer.py."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
import torch
from src.exceptions import ConfigurationError
from src.models.sets import ISAB, MAB, PMA, SAB, DeepSets, SetTransformer
from src.utils.registry import MODEL_REGISTRY


@pytest.fixture(autouse=True)
def few_threads() -> Iterator[None]:
    """Run on two threads: these tiny models are faster without thread contention on a busy host."""
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def scalar_sets(batch: int, max_n: int, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """Random scalar sets in ``[0, 1)`` with random sizes ``2..max_n``, right-padded."""
    x = torch.rand(batch, max_n, 1, generator=gen)
    lengths = torch.randint(2, max_n + 1, (batch,), generator=gen)
    mask = torch.arange(max_n)[None] < lengths[:, None]
    return x, mask


def set_max(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Max over the real elements of each scalar set, shape ``(B, 1)``."""
    return x.squeeze(-1).masked_fill(~mask, -1.0).max(1, keepdim=True).values


def fit_max(model: torch.nn.Module, steps: int = 200) -> float:
    """Train ``model`` on max-of-set and return held-out MSE."""
    gen = torch.Generator().manual_seed(1)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    for _ in range(steps):
        x, mask = scalar_sets(32, 10, gen)
        loss = ((model(x, mask) - set_max(x, mask)) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    xt, mt = scalar_sets(512, 10, torch.Generator().manual_seed(99))
    with torch.no_grad():
        return float(((model(xt, mt) - set_max(xt, mt)) ** 2).mean())


def test_registry_lookup() -> None:
    assert MODEL_REGISTRY.get("set_transformer") is SetTransformer


def test_shapes() -> None:
    torch.manual_seed(0)
    x = torch.randn(3, 11, 4)
    model = SetTransformer(4, 2, dim_hidden=16, num_heads=2, num_inds=4)
    assert model(x).shape == (3, 2)
    assert model(x, return_embedding=True).shape == (3, 16)
    assert model(x, return_sequence=True).shape == (3, 11, 16)
    multi = SetTransformer(4, 2, dim_hidden=16, num_heads=2, num_inds=0, num_outputs=3)
    assert multi(x).shape == (3, 3, 2)
    assert SAB(4, 16, 2)(x).shape == (3, 11, 16)
    assert ISAB(4, 16, 2, num_inds=5)(x).shape == (3, 11, 16)
    assert PMA(16, 2, num_seeds=2)(torch.randn(3, 11, 16)).shape == (3, 2, 16)
    with pytest.raises(ConfigurationError):
        MAB(4, 4, 10, num_heads=3)


@pytest.mark.parametrize("num_inds", [0, 6])
def test_permutation_invariance(num_inds: int) -> None:
    torch.manual_seed(0)
    model = SetTransformer(3, 2, dim_hidden=16, num_heads=4, num_inds=num_inds).eval()
    x = torch.randn(4, 13, 3)
    perm = torch.randperm(13)
    with torch.no_grad():
        assert torch.allclose(model(x), model(x[:, perm]), atol=1e-5)
        enc = model(x, return_sequence=True)
        assert torch.allclose(enc[:, perm], model(x[:, perm], return_sequence=True), atol=1e-5)


@pytest.mark.parametrize("num_inds", [0, 6])
def test_padding_under_mask_is_ignored(num_inds: int) -> None:
    torch.manual_seed(0)
    model = SetTransformer(2, 3, dim_hidden=16, num_heads=2, num_inds=num_inds).eval()
    real = torch.randn(2, 5, 2)
    padded = torch.cat([real, 50.0 * torch.randn(2, 4, 2)], dim=1)
    mask = torch.zeros(2, 9, dtype=torch.bool)
    mask[:, :5] = True
    with torch.no_grad():
        assert torch.allclose(model(real), model(padded, mask), atol=1e-5)


def test_seeded_determinism() -> None:
    x = torch.randn(2, 5, 3, generator=torch.Generator().manual_seed(1))
    torch.manual_seed(7)
    a = SetTransformer(3, 2, dim_hidden=8, num_heads=2, num_inds=2).eval()(x)
    torch.manual_seed(7)
    b = SetTransformer(3, 2, dim_hidden=8, num_heads=2, num_inds=2).eval()(x)
    assert torch.equal(a, b)


def test_max_of_set_beats_mean_pool_baseline() -> None:
    """ISAB+PMA Set Transformer vs a mean-pool Deep Sets of the same width on max-of-set.

    Required: held-out MSE below 0.01 and below half of the baseline's MSE.
    """
    torch.manual_seed(0)
    st_mse = fit_max(SetTransformer(1, 1, dim_hidden=16, num_heads=2, num_inds=4, num_decoder_layers=1))
    torch.manual_seed(0)
    base_mse = fit_max(DeepSets(1, 1, hidden_dim=16, pool="mean"))
    assert st_mse < 0.01
    assert st_mse < 0.5 * base_mse
