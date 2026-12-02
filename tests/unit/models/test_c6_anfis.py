"""Tests for ANFIS (src/models/unconventional/anfis.py)."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
import torch
from src.models.unconventional.anfis import ANFIS
from src.utils.registry import MODEL_REGISTRY


@pytest.fixture(autouse=True)
def single_thread() -> Iterator[None]:
    """Tiny models run fastest (and most reproducibly) on one thread on a busy CPU."""
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def sinc(v: torch.Tensor) -> torch.Tensor:
    """sin(v) / v with sinc(0) = 1."""
    safe = torch.where(v.abs() < 1e-8, torch.ones_like(v), v)
    return torch.where(v.abs() < 1e-8, torch.ones_like(v), torch.sin(safe) / safe)


def sinc_grid(n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The reference's 2-D sinc set: an n x n grid on [-10, 10]^2."""
    lin = torch.linspace(-10, 10, n)
    xx, yy = torch.meshgrid(lin, lin, indexing="ij")
    x = torch.stack([xx.ravel(), yy.ravel()], dim=1)
    return x, sinc(x[:, 0]) * sinc(x[:, 1])


@pytest.mark.parametrize("mf_type", ["bell", "gaussian"])
def test_approximates_2d_sinc_training_set(mf_type: str) -> None:
    """Approximation task of the reference: 121 grid points on [-10, 10]^2, 4 MFs per input (16 rules)."""
    torch.manual_seed(0)
    x, z = sinc_grid(11)
    model = ANFIS(2, 1, n_mfs=4, mf_type=mf_type)
    hist = model.fit_hybrid(x, z, epochs=200, lr=0.05)
    baseline = float(z.std())
    print(f"ANFIS {mf_type}: train RMSE {hist[0]:.4f} -> {hist[-1]:.4f} (threshold 0.035, baseline {baseline:.3f})")
    assert hist[-1] < 0.035 < baseline
    assert hist[-1] < hist[0]


def test_gaussian_anfis_generalises_on_sinc() -> None:
    """Held-out check: train on a 21 x 21 grid, test on a 41 x 41 grid."""
    torch.manual_seed(0)
    x, z = sinc_grid(21)
    model = ANFIS(2, 1, n_mfs=4, mf_type="gaussian")
    model.fit_hybrid(x, z, epochs=200, lr=0.05)
    x_test, z_test = sinc_grid(41)
    with torch.no_grad():
        rmse = float(torch.sqrt(torch.mean((model(x_test)[:, 0] - z_test) ** 2)))
    baseline = float(z_test.std())
    print(f"ANFIS gaussian held-out RMSE {rmse:.4f} (threshold 0.04, predict-mean baseline {baseline:.3f})")
    assert rmse < 0.04 < baseline


@pytest.mark.parametrize("mf_type", ["bell", "gaussian"])
def test_normalised_firing_strengths_sum_to_one_even_far_away(mf_type: str) -> None:
    model = ANFIS(3, 2, n_mfs=[2, 3, 4], mf_type=mf_type)
    assert model.n_rules == 24
    x = torch.cat([torch.rand(50, 3) * 2 - 1, torch.full((2, 3), 1e4)])  # includes far-out inputs
    wbar = model.firing_strengths(x)
    assert wbar.shape == (52, 24)
    assert torch.all(torch.isfinite(wbar)) and torch.all(wbar >= 0)
    torch.testing.assert_close(wbar.sum(dim=1), torch.ones(52), atol=1e-5, rtol=0)
    w = model.firing_strengths(x[:50], normalized=False)
    torch.testing.assert_close(wbar[:50], w / w.sum(dim=1, keepdim=True), atol=1e-5, rtol=1e-4)


def test_bell_gradient_is_finite_at_centre() -> None:
    model = ANFIS(1, 1, n_mfs=3, mf_type="bell")
    x = model.centers[:, :1].detach().T.clone()  # exactly at a centre
    model(x).sum().backward()
    model.firing_strengths(x).sum().backward()
    assert all(torch.all(torch.isfinite(p.grad)) for p in model.parameters() if p.grad is not None)


def test_forward_conventions_registry_and_determinism() -> None:
    assert MODEL_REGISTRY.get("anfis") is ANFIS
    x = torch.rand(6, 2) * 2 - 1
    model = ANFIS(2, 3, n_mfs=3)
    assert model(x).shape == (6, 3)
    assert model(x, return_embedding=True).shape == (6, 9)
    seq = torch.rand(4, 5, 2)
    assert model(seq).shape == (4, 3)
    assert model(seq, return_sequence=True).shape == (4, 5, 3)
    xs, zs = sinc_grid(7)
    a, b = ANFIS(2, 1, n_mfs=3), ANFIS(2, 1, n_mfs=3)
    ha, hb = a.fit_hybrid(xs, zs, epochs=5), b.fit_hybrid(xs, zs, epochs=5)
    assert ha == hb
