"""Tests for GP symbolic regression (src/models/unconventional/symbolic_regression.py)."""

from __future__ import annotations

import numpy as np
import torch
from src.models.unconventional.symbolic_regression import (
    Program,
    SymbolicRegressionModel,
    SymbolicRegressor,
    protected_div,
    protected_log,
)
from src.utils.registry import MODEL_REGISTRY

FUNCS = ("add", "sub", "mul", "div", "log")


def test_recovers_x_squared_plus_x() -> None:
    xs = np.linspace(-2, 2, 40)[:, None]
    ys = xs[:, 0] ** 2 + xs[:, 0]
    sr = SymbolicRegressor(population_size=200, generations=20, function_set=FUNCS, const_range=None, seed=1)
    sr.fit(xs, ys)
    expr = sr.expression()
    print(f"GP expression: {expr} after {sr.generations_} generations")
    x_new = np.linspace(-3.1, 2.9, 57)[:, None]  # unseen points
    mse = float(np.mean((sr.predict(x_new) - (x_new[:, 0] ** 2 + x_new[:, 0])) ** 2))
    assert mse < 1e-6
    # The exported string evaluates to the same function.
    namespace = {"x0": x_new[:, 0], "log": np.log, "abs": np.abs}
    np.testing.assert_allclose(eval(expr, {"__builtins__": {}}, namespace), sr.predict(x_new), atol=1e-9)
    assert sr.generations_ <= 20


def test_protected_operators_never_produce_nan() -> None:
    a = np.array([0.0, -0.0, 1e-300, -5.0, 1e6, -1e6, 1e300, 3.0])
    b = np.array([0.0, 1e-4, 0.0, -1e-3, 1e-6, 0.0, 1e-300, -2.0])
    for out in (protected_div(a, b), protected_log(a), protected_log(b)):
        assert np.all(np.isfinite(out))
    assert protected_div(np.array(3.0), np.array(0.0)) == 1.0
    assert protected_div(np.array(3.0), np.array(-2.0)) == -1.5
    assert protected_log(np.array(-np.e)) == 1.0
    # A program built to divide by zero and take log(0) stays finite on adversarial inputs.
    # (x0 / (x0 - x0)) + log(x0 - x0)
    prog = Program([0, 3, -1, 1, -1, -1, 7, 1, -1, -1], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    X = np.array([[0.0], [-1e6], [1e6], [1e-12], [-3.0]])
    assert np.all(np.isfinite(prog.evaluate(X)))
    # Evolved populations on data containing zeros never produce NaN predictions.
    x = np.linspace(-1, 1, 21)[:, None]
    sr = SymbolicRegressor(population_size=60, generations=3, seed=0).fit(x, np.cos(3 * x[:, 0]))
    assert all(np.isfinite(h["best_raw_fitness"]) for h in sr.history_)
    assert np.all(np.isfinite(sr.predict(np.array([[0.0], [1e6], [-1e6]]))))


def test_parsimony_and_determinism() -> None:
    xs = np.linspace(-1, 1, 30)[:, None]
    ys = np.sin(2 * xs[:, 0]) + 0.3
    kwargs = {"population_size": 80, "generations": 5, "seed": 3}
    a = SymbolicRegressor(**kwargs).fit(xs, ys)
    b = SymbolicRegressor(**kwargs).fit(torch.as_tensor(xs), torch.as_tensor(ys))
    assert a.expression() == b.expression()
    heavy = SymbolicRegressor(population_size=80, generations=5, seed=3, parsimony_coefficient=0.5).fit(xs, ys)
    assert heavy.history_[-1]["mean_length"] < a.history_[-1]["mean_length"]


def test_registry_wrapper() -> None:
    cls = MODEL_REGISTRY.get("symbolic_regression")
    assert cls is SymbolicRegressionModel
    xs = np.linspace(-2, 2, 40)[:, None]
    ys = xs[:, 0] ** 2 + xs[:, 0]
    model = cls(seed=1, population_size=200, generations=20, function_set=FUNCS, const_range=None)
    model.fit(torch.tensor(xs), torch.tensor(ys))
    out = model(torch.tensor(xs, dtype=torch.float32))
    assert out.shape == (40, 1)
    assert float(torch.max(torch.abs(out[:, 0] - torch.tensor(ys, dtype=torch.float32)))) < 1e-4
    assert model.expression() == model.formula
