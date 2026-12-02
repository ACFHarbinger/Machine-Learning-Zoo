"""Tests for the GMDH polynomial network (src/models/unconventional/gmdh.py)."""

from __future__ import annotations

import itertools

import numpy as np
import torch
from src.models.unconventional.gmdh import GMDHModel, GMDHRegressor, quadratic_features
from src.utils.registry import MODEL_REGISTRY


def make_data(n: int, noise: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """y = x1 * x2 + x3^2 + noise, with two irrelevant inputs."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1, 1, size=(n, 5))
    y = X[:, 0] * X[:, 1] + X[:, 2] ** 2 + noise * rng.normal(size=n)
    return X, y


def test_quadratic_features() -> None:
    u, v = np.array([2.0, -1.0]), np.array([3.0, 0.5])
    np.testing.assert_allclose(quadratic_features(u, v), [[1, 2, 3, 6, 4, 9], [1, -1, 0.5, -0.5, 1, 0.25]])


def test_fits_product_plus_square_and_stops_when_criterion_worsens() -> None:
    X, y = make_data(1000, noise=0.05, seed=0)
    model = GMDHRegressor(max_layers=8, n_survivors=4, seed=0).fit(X, y)
    hist = model.criterion_history_
    print(f"GMDH layers={model.n_layers_}, criterion per tried layer={np.round(hist, 6)}, val R^2={model.val_r2_:.4f}")
    assert model.val_r2_ > 0.95
    assert model.n_layers_ <= 4
    assert model.stop_reason_ == "criterion_worsened"
    # The layer that was tried and rejected did not improve on the last accepted one.
    assert len(hist) == model.n_layers_ + 1
    assert hist[-1] >= hist[-2]
    # Accepted layers improve monotonically, and prediction uses the accepted stack (not the rejected layer).
    accepted = hist[: model.n_layers_]
    assert all(later < earlier for earlier, later in itertools.pairwise(accepted))
    X_test, y_test = make_data(300, noise=0.0, seed=1)
    r2 = model.score(X_test, y_test)
    baseline = 0.0  # predicting the mean
    assert r2 > 0.95 > baseline
    np.testing.assert_allclose(model.predict(torch.as_tensor(X_test)), model.predict(X_test))


def test_first_layer_selects_the_relevant_pairs() -> None:
    X, y = make_data(400, noise=0.0, seed=2)
    model = GMDHRegressor(max_layers=4, n_survivors=4, seed=0).fit(X, y)
    first = model.layers_[0]
    assert (first[0].i, first[0].j) == (0, 1)  # x1 * x2 explains the most variance
    assert all(2 in (nr.i, nr.j) for nr in first[1:])  # the next survivors all use x3
    assert model.layers_[1][0].criterion < 0.1 * first[0].criterion  # layer 2 combines both terms
    assert model.val_r2_ > 0.98


def test_seeded_determinism_and_registry() -> None:
    X, y = make_data(200, noise=0.05, seed=3)
    a = GMDHRegressor(seed=4).fit(X, y)
    b = GMDHRegressor(seed=4).fit(X, y)
    assert a.criterion_history_ == b.criterion_history_
    np.testing.assert_array_equal(a.predict(X), b.predict(X))
    cls = MODEL_REGISTRY.get("gmdh")
    assert cls is GMDHModel
    wrapper = cls(seed=0, max_layers=3)
    wrapper.fit(torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32))
    out = wrapper(torch.tensor(X, dtype=torch.float32))
    assert out.shape == (200, 1)
    assert float(torch.corrcoef(torch.stack([out[:, 0], torch.tensor(y, dtype=torch.float32)]))[0, 1]) > 0.95
