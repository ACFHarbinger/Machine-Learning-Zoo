"""Tests for the multiclass Tsetlin Machine (src/models/unconventional/tsetlin.py)."""

from __future__ import annotations

import time

import numpy as np
import pytest
import torch
from src.models.unconventional.tsetlin import Booleanizer, TsetlinMachine, TsetlinMachineModel, booleanize
from src.utils.registry import MODEL_REGISTRY


def noisy_xor(n: int, rng: np.random.Generator, noise: float, n_features: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """12 random bits; label = x0 XOR x1, flipped with probability ``noise``."""
    X = rng.integers(0, 2, size=(n, n_features))
    y = X[:, 0] ^ X[:, 1]
    if noise > 0:
        y = np.where(rng.random(n) < noise, 1 - y, y)
    return X, y


def test_booleanize_threshold_and_thermometer() -> None:
    X = np.array([[0.0, 10.0], [1.0, 20.0], [2.0, 30.0], [3.0, 40.0]])
    single = booleanize(X, thresholds=[1.5, 25.0])
    np.testing.assert_array_equal(single, [[0, 0], [0, 0], [1, 1], [1, 1]])
    therm = Booleanizer(n_bits=3).fit(X)
    bits = therm.transform(X)
    assert bits.shape == (4, 6) and bits.dtype == np.uint8
    # Thermometer property: within a feature, bit j+1 set implies bit j set; codes grow with the value.
    per_feature = bits.reshape(4, 2, 3)
    assert np.all(per_feature[:, :, 1:] <= per_feature[:, :, :-1])
    assert np.all(np.diff(per_feature.sum(axis=2), axis=0) >= 0)


def test_rejects_non_boolean_input_without_booleanizer() -> None:
    with pytest.raises(Exception, match="boolean"):
        TsetlinMachine(n_clauses=4, n_epochs=1, seed=0).fit(np.array([[0.5, 1.0], [0.0, 1.0]]), np.array([0, 1]))


def test_automaton_states_stay_within_bounds() -> None:
    rng = np.random.default_rng(0)
    X, y = noisy_xor(400, rng, noise=0.2)
    # A tiny number of states forces the automata to saturate at both ends.
    tm = TsetlinMachine(n_clauses=8, T=10, s=3.0, n_states=3, n_epochs=5, seed=0).fit(X, y)
    state = tm.ta_state_
    assert state.shape == (2, 8, 24)
    assert np.issubdtype(state.dtype, np.integer)
    assert state.min() >= 1 and state.max() <= 2 * tm.n_states
    assert state.min() == 1 and state.max() == 2 * tm.n_states  # the bounds are actually reached
    tm2 = TsetlinMachine(n_clauses=8, n_states=100, n_epochs=3, seed=1).fit(X, y)
    assert tm2.ta_state_.min() >= 1 and tm2.ta_state_.max() <= 200


def test_clause_output_equals_explicit_conjunction() -> None:
    rng = np.random.default_rng(1)
    X, y = noisy_xor(300, rng, noise=0.1, n_features=6)
    tm = TsetlinMachine(n_clauses=10, T=8, s=3.9, n_states=50, n_epochs=5, seed=1).fit(X, y)
    X_eval = rng.integers(0, 2, size=(64, 6))
    out = tm.clause_outputs(X_eval)
    assert out.shape == (64, 2, 10)
    n_f = 6
    checked_nonempty = 0
    for c in range(2):
        for j in range(10):
            lits = tm.clause_literals(c, j)
            checked_nonempty += bool(lits)
            for i in range(64):
                values = [X_eval[i, k] == 1 if k < n_f else X_eval[i, k - n_f] == 0 for k in lits]
                expected = bool(lits) and all(values)  # empty clauses output 0 at inference
                assert out[i, c, j] == expected
    assert checked_nonempty > 0


def test_clauses_as_text_renders_conjunctions() -> None:
    tm = TsetlinMachine(n_clauses=2, n_states=10, n_epochs=0, seed=0)
    tm.fit(np.array([[0, 1, 0], [1, 0, 1]]), np.array([0, 1]))
    tm.ta_state_[:] = 1  # exclude everything
    tm.ta_state_[1, 0, 0] = 20  # include x0
    tm.ta_state_[1, 0, 3 + 1] = 20  # include NOT x1
    texts = tm.clauses_as_text(class_index=1)
    assert texts[0] == "x0 AND NOT x1"
    assert texts[1] == "(empty)"
    assert tm.clauses_as_text(class_index=1, with_polarity=True)[0] == "+ x0 AND NOT x1"
    named = tm.clauses_as_text(feature_names=["a", "b", "c"])
    assert named[1][0] == "a AND NOT b"
    # Clause semantics agree with the text.
    out = tm.clause_outputs(np.array([[1, 0, 0], [1, 1, 0], [0, 0, 1]]))
    np.testing.assert_array_equal(out[:, 1, 0], [True, False, False])


def test_seeded_determinism_and_global_rng_untouched() -> None:
    X, y = noisy_xor(300, np.random.default_rng(2), noise=0.2)
    np.random.seed(1234)
    before = np.random.get_state()[1].copy()
    a = TsetlinMachine(n_clauses=10, n_epochs=3, seed=7).fit(X, y)
    b = TsetlinMachine(n_clauses=10, n_epochs=3, seed=np.random.default_rng(7)).fit(X, y)
    np.testing.assert_array_equal(np.random.get_state()[1], before)
    np.testing.assert_array_equal(a.ta_state_, b.ta_state_)
    c = TsetlinMachine(n_clauses=10, n_epochs=3, seed=8).fit(X, y)
    assert not np.array_equal(a.ta_state_, c.ta_state_)


def test_partial_fit_accumulates_and_respects_classes() -> None:
    rng = np.random.default_rng(3)
    X, y = noisy_xor(400, rng, noise=0.0, n_features=4)
    y3 = y.copy()
    tm = TsetlinMachine(n_clauses=10, T=10, s=3.9, n_states=50, seed=3)
    tm.partial_fit(X[:200], y3[:200], classes=[0, 1, 2])
    assert tm.ta_state_.shape == (3, 10, 8)
    first = tm.ta_state_.copy()
    for _ in range(10):
        tm.partial_fit(X, y3)
    assert not np.array_equal(first, tm.ta_state_)
    assert tm.score(X, y3) > 0.8


def test_noisy_xor_accuracy_and_learned_xor_conjunctions() -> None:
    """Noisy XOR of the reference: 10% label noise in training only, clean test set, 10 irrelevant bits.

    20 clauses rather than the reference's 10: with 10 clauses an occasional seed settles in a local optimum
    (the reference also reports this). 20 clauses reached 1.0 accuracy and both XOR conjunctions on seeds 0-11.
    """
    rng = np.random.default_rng(0)
    X_train, y_train = noisy_xor(5000, rng, noise=0.1)
    X_test, y_test = noisy_xor(5000, rng, noise=0.0)
    t0 = time.perf_counter()
    tm = TsetlinMachine(n_clauses=20, T=15, s=3.9, n_states=100, n_epochs=25, seed=0).fit(X_train, y_train)
    elapsed = time.perf_counter() - t0
    acc = tm.score(X_test, y_test)
    print(f"noisy XOR clean test accuracy={acc:.4f} (threshold 0.95), train time {elapsed:.1f}s")
    assert acc >= 0.95
    # Clause readout: the positive-polarity clauses of class 1 contain both XOR conjunctions exactly.
    n_f = X_train.shape[1]
    positive_class1 = {frozenset(tm.clause_literals(1, j)) for j in range(tm.n_clauses) if tm.polarity_[j] > 0}
    assert frozenset({0, n_f + 1}) in positive_class1  # x0 AND NOT x1
    assert frozenset({1, n_f + 0}) in positive_class1  # x1 AND NOT x0
    texts = tm.clauses_as_text(class_index=1)
    assert "x0 AND NOT x1" in texts and "x1 AND NOT x0" in texts
    # Torch input gives the same predictions as numpy input.
    np.testing.assert_array_equal(tm.predict(torch.as_tensor(X_test[:50])), tm.predict(X_test[:50]))


def test_registry_wrapper_fits_real_valued_data() -> None:
    cls = MODEL_REGISTRY.get("tsetlin_machine")
    assert cls is TsetlinMachineModel
    rng = np.random.default_rng(4)
    X = rng.normal(size=(300, 3))
    y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(np.int64)
    model = cls(n_clauses=10, T=10, s=3.0, n_epochs=15, n_bits=4, seed=0)
    out_unfitted = model(torch.tensor(X[:5], dtype=torch.float32))
    assert out_unfitted.shape == (5, 1)
    model.fit(torch.tensor(X, dtype=torch.float32), torch.tensor(y[:, None], dtype=torch.float32))
    out = model(torch.tensor(X, dtype=torch.float32))
    assert out.shape == (300, 1) and out.dtype == torch.float32
    acc = float((out[:, 0].numpy() == y).mean())
    baseline = max(y.mean(), 1 - y.mean())
    assert acc > baseline + 0.1
