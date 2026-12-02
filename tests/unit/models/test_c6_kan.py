"""Tests for the B-spline Kolmogorov-Arnold Network (src/models/general/kan_bspline.py)."""

from __future__ import annotations

import math
from collections.abc import Iterator

import pytest
import torch
from src.models.general.kan_bspline import BSplineKAN, BSplineKANLayer, b_spline_basis, make_extended_grid
from src.utils.registry import MODEL_REGISTRY


@pytest.fixture(autouse=True)
def single_thread() -> Iterator[None]:
    """Tiny models run fastest (and most reproducibly) on one thread on a busy CPU."""
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def cox_de_boor(x: float, knots: list[float], i: int, p: int) -> float:
    """Textbook scalar Cox-de Boor recursion (reference implementation)."""
    if p == 0:
        return 1.0 if knots[i] <= x < knots[i + 1] else 0.0
    left_den = knots[i + p] - knots[i]
    right_den = knots[i + p + 1] - knots[i + 1]
    left = 0.0 if left_den == 0 else (x - knots[i]) / left_den * cox_de_boor(x, knots, i, p - 1)
    right = 0.0 if right_den == 0 else (knots[i + p + 1] - x) / right_den * cox_de_boor(x, knots, i + 1, p - 1)
    return left + right


def target(x: torch.Tensor) -> torch.Tensor:
    """f(x, y) = exp(sin(pi x) + y^2), the toy function of the reference."""
    return torch.exp(torch.sin(math.pi * x[:, :1]) + x[:, 1:] ** 2)


@pytest.mark.parametrize("k", [0, 1, 2, 3])
def test_basis_partition_of_unity_and_matches_reference(k: int) -> None:
    grid_size = 6
    grid = make_extended_grid(2, grid_size, k, -1.0, 1.0)
    assert grid.shape == (2, grid_size + 2 * k + 1)
    gen = torch.Generator().manual_seed(0)
    # Strictly inside the half-open grid interior [-1, 1).
    x = torch.rand(200, 2, generator=gen) * 1.98 - 0.99
    B = b_spline_basis(x, grid, k)
    assert B.shape == (200, 2, grid_size + k)
    assert torch.all(B >= -1e-6)
    torch.testing.assert_close(B.sum(dim=-1), torch.ones(200, 2), atol=1e-5, rtol=0)
    knots = grid[0].tolist()
    for n in range(0, 200, 17):
        xv = float(x[n, 0])
        ref = torch.tensor([cox_de_boor(xv, knots, i, k) for i in range(grid_size + k)])
        torch.testing.assert_close(B[n, 0], ref, atol=1e-5, rtol=0)


def test_layer_shapes_and_edge_sum() -> None:
    torch.manual_seed(0)
    layer = BSplineKANLayer(3, 4, grid_size=5, spline_order=3)
    x = torch.rand(7, 3) * 2 - 1
    acts = layer.edge_activations(x)
    assert acts.shape == (7, 3, 4)
    torch.testing.assert_close(layer(x), acts.sum(dim=1))


def test_fits_toy_function_and_grid_extension_preserves_it() -> None:
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(0)
    x = torch.rand(500, 2, generator=gen) * 2 - 1
    x_test = torch.rand(500, 2, generator=gen) * 1.9 - 0.95
    y, y_test = target(x), target(x_test)
    model = BSplineKAN(2, [5], 1, grid_size=5, spline_order=3)
    model.update_grid(x)
    model.fit_lbfgs(x, y, steps=20)
    with torch.no_grad():
        pred = model(x_test)
        rmse = float(torch.sqrt(torch.mean((pred - y_test) ** 2)))
    baseline = float(y_test.std())
    print(f"KAN [2,5,1] G=5 test RMSE={rmse:.4g} (threshold 0.02, predict-mean baseline {baseline:.3f})")
    assert rmse < 0.02
    model.extend_grid(x, grid_size=10)
    assert all(layer.grid_size == 10 and layer.coef.shape[-1] == 13 for layer in model.layers)
    with torch.no_grad():
        pred_fine = model(x_test)
    drift = float((pred_fine - pred).abs().max())
    print(f"grid extension 5 -> 10: max |f_fine - f_coarse| = {drift:.3g} (tolerance 0.01)")
    assert drift < 0.01


def test_forward_conventions_registry_and_determinism() -> None:
    assert MODEL_REGISTRY.get("kan_bspline") is BSplineKAN
    torch.manual_seed(3)
    a = BSplineKAN(4, [6, 5], 2)
    torch.manual_seed(3)
    b = BSplineKAN(4, [6, 5], 2)
    x = torch.rand(8, 4) * 2 - 1
    torch.testing.assert_close(a(x), b(x))
    assert a(x).shape == (8, 2)
    assert a(x, return_embedding=True).shape == (8, 5)
    seq = torch.rand(3, 7, 4)
    assert a(seq).shape == (3, 2)
    assert a(seq, return_sequence=True).shape == (3, 7, 2)
    torch.testing.assert_close(a(seq)[:, :], a(seq[:, -1, :]))
    emb = BSplineKAN(4, [6], 2, output_type="embedding")
    assert emb(x).shape == (8, 6)
    reg = a.regularization_loss(x)
    assert reg.dim() == 0 and torch.isfinite(reg)


def test_quantile_grid_on_repeated_values_stays_finite() -> None:
    """A data-adaptive grid (grid_eps=0) on data with many ties must not produce zero-width intervals."""
    torch.manual_seed(0)
    model = BSplineKAN(1, [], 1)
    x = torch.tensor([[0.0], [0.0], [0.0], [0.0], [1.0]]).repeat(4, 1)
    model.update_grid(x, grid_eps=0.0)
    grid = model.head.grid
    assert bool((grid[:, 1:] > grid[:, :-1]).all())
    out = model(x)
    assert bool(torch.isfinite(out).all())
