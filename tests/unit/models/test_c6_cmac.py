"""Tests for CMAC (src/models/unconventional/cmac.py)."""

from __future__ import annotations

import math
from collections.abc import Iterator

import pytest
import torch
from src.models.unconventional.cmac import CMAC
from src.utils.registry import MODEL_REGISTRY


@pytest.fixture(autouse=True)
def single_thread() -> Iterator[None]:
    """Tiny models run fastest (and most reproducibly) on one thread on a busy CPU."""
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def data(n: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """sin(x) cos(y) on [0, 2 pi]^2."""
    gen = torch.Generator().manual_seed(seed)
    x = torch.rand(n, 2, generator=gen) * 2 * math.pi
    return x, torch.sin(x[:, 0]) * torch.cos(x[:, 1])


def test_error_decreases_with_more_tilings() -> None:
    x, y = data(1500, 0)
    x_test, y_test = data(1000, 1)
    errors = []
    for n_tilings in (1, 4, 16):
        model = CMAC(2, 1, n_tilings=n_tilings, n_bins=8, input_low=0.0, input_high=2 * math.pi)
        model.fit_lms(x, y, epochs=10, lr=0.5)
        with torch.no_grad():
            errors.append(float(torch.sqrt(torch.mean((model(x_test)[:, 0] - y_test) ** 2))))
    print(f"CMAC test RMSE for 1/4/16 tilings: {errors} (predict-zero baseline {float(y_test.std()):.3f})")
    assert errors[0] > errors[1] > errors[2]
    assert errors[2] < 0.05


@pytest.mark.parametrize("hash_size", [None, 13])
@pytest.mark.parametrize("offsets", ["uniform", "asymmetric"])
def test_exactly_n_tilings_active_weights(hash_size: int | None, offsets: str) -> None:
    model = CMAC(3, 2, n_tilings=7, n_bins=5, input_low=-1.0, input_high=1.0, offsets=offsets, hash_size=hash_size)
    x = torch.cat([torch.rand(100, 3) * 2 - 1, torch.tensor([[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0], [5.0, -5.0, 0.0]])])
    idx = model.active_indices(x)
    assert idx.shape == (103, 7)
    assert all(len(set(row.tolist())) == 7 for row in idx)
    assert torch.all(idx >= 0) and torch.all(idx < model.weights.shape[0])
    assoc = model.association(x)
    torch.testing.assert_close(assoc.sum(dim=1), torch.full((103,), 7.0))
    # Output is exactly the sum of the active weights.
    with torch.no_grad():
        model.weights.normal_()
        torch.testing.assert_close(model(x), assoc @ model.weights)


def test_local_generalisation_and_lms_step() -> None:
    model = CMAC(1, 1, n_tilings=4, n_bins=10, input_low=0.0, input_high=1.0)
    x = torch.tensor([[0.5]])
    model.fit_lms(x, torch.tensor([1.0]), epochs=1, lr=1.0)
    with torch.no_grad():
        assert float(model(x)) == pytest.approx(1.0)  # lr = 1 corrects the whole error
        near, far = float(model(torch.tensor([[0.52]]))), float(model(torch.tensor([[0.9]])))
    assert 0.0 < near < 1.0 + 1e-6
    assert far == 0.0


def test_forward_conventions_registry_and_determinism() -> None:
    assert MODEL_REGISTRY.get("cmac") is CMAC
    x, y = data(200, 2)
    a = CMAC(2, 1, n_tilings=4, input_high=2 * math.pi)
    b = CMAC(2, 1, n_tilings=4, input_high=2 * math.pi)
    assert a.fit_lms(x, y, epochs=2) == b.fit_lms(x, y, epochs=2)
    assert a(x).shape == (200, 1)
    assert a(x, return_embedding=True).shape == (200, 4)
    seq = torch.rand(3, 6, 2)
    assert a(seq).shape == (3, 1)
    assert a(seq, return_sequence=True).shape == (3, 6, 1)
