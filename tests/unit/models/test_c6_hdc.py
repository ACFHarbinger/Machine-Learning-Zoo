"""Tests for hyperdimensional computing (src/models/unconventional/hdc.py)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from src.models.unconventional.hdc import (
    BSCBackend,
    HDCClassifierModel,
    HDClassifier,
    ItemMemory,
    LevelEncoder,
    MAPBackend,
    NGramEncoder,
    make_backend,
)
from src.utils.registry import MODEL_REGISTRY


def gaussian_classes(n_per_class: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Three isotropic Gaussian classes in 4-D with well-separated means."""
    means = np.array([[0.0, 0.0, 0.0, 0.0], [2.5, 2.5, 0.0, 0.0], [0.0, 2.5, 2.5, 2.5]])
    X = np.concatenate([rng.normal(m, 1.0, size=(n_per_class, 4)) for m in means])
    y = np.repeat(np.arange(3), n_per_class)
    return X, y


@pytest.mark.parametrize("name", ["map", "bsc", "hrr"])
def test_random_hypervectors_are_near_orthogonal(name: str) -> None:
    be = make_backend(name, dim=10_000, seed=0)
    hv = be.random(20)
    sims = be.similarity(hv, hv)
    off = np.abs(sims[~np.eye(20, dtype=bool)])
    print(f"{name}: max |cos| between random hypervectors at D=10k: {off.max():.4f}")
    assert off.max() < 0.05
    np.testing.assert_allclose(np.diag(sims), 1.0, atol=1e-6)


@pytest.mark.parametrize("name", ["map", "bsc"])
def test_bind_unbind_recovers_value_from_record(name: str) -> None:
    be = make_backend(name, dim=10_000, seed=1)
    keys = ItemMemory(be, [f"key{i}" for i in range(6)], seed=2)
    values = ItemMemory(be, [f"val{i}" for i in range(12)], seed=3)
    pairs = {f"key{i}": f"val{(5 * i + 1) % 12}" for i in range(6)}
    record = be.bundle(np.stack([be.bind(keys[k], values[v]) for k, v in pairs.items()]))
    for k, v in pairs.items():
        query = be.unbind(record, keys[k])
        sims = be.similarity(values.vectors, query)
        assert values.cleanup(query) == v
        top2 = np.sort(sims)[-2:]
        assert top2[1] > top2[0] + 0.1  # clear top-1 margin
    # Bind output is dissimilar to its inputs; permutation is invertible and decorrelates.
    a, b = keys["key0"], values["val0"]
    assert abs(be.similarity(be.bind(a, b), a)) < 0.05
    assert abs(be.similarity(be.permute(a), a)) < 0.05
    np.testing.assert_array_equal(be.permute(be.permute(a, 3), -3), a)


def test_bsc_ops_are_binary_xor_and_majority() -> None:
    be = BSCBackend(dim=64, seed=0)
    a, b, c = be.random(3)
    assert a.dtype == np.uint8 and set(np.unique(a)) <= {0, 1}
    np.testing.assert_array_equal(be.bind(a, b), a ^ b)
    np.testing.assert_array_equal(be.unbind(be.bind(a, b), b), a)
    maj = be.bundle(np.stack([a, b, c]))
    np.testing.assert_array_equal(maj, ((a.astype(int) + b + c) >= 2).astype(np.uint8))
    # Similarity is 1 - 2 * Hamming / D.
    np.testing.assert_allclose(be.similarity(a, b), 1 - 2 * np.mean(a != b), atol=1e-12)


def test_level_encoder_similarity_decreases_with_distance() -> None:
    be = MAPBackend(dim=10_000, seed=0)
    lv = LevelEncoder(be, n_levels=11, low=0.0, high=1.0, seed=1)
    sims = be.similarity(lv.levels[0], lv.levels)
    assert np.all(np.diff(sims) < 0)
    np.testing.assert_allclose(sims[-1], -1.0, atol=1e-6)


@pytest.mark.parametrize("name", ["map", "bsc"])
def test_classifies_gaussian_classes_and_retraining_helps(name: str) -> None:
    rng = np.random.default_rng(0)
    X_train, y_train = gaussian_classes(150, rng)
    X_test, y_test = gaussian_classes(150, rng)
    single = HDClassifier(backend=name, dim=4000, n_levels=16, retrain_epochs=0, seed=0).fit(X_train, y_train)
    retrained = HDClassifier(backend=name, dim=4000, n_levels=16, retrain_epochs=5, seed=0).fit(X_train, y_train)
    acc_single, acc_re = single.score(X_test, y_test), retrained.score(X_test, y_test)
    print(f"{name}: single-pass test acc {acc_single:.3f}, retrained {acc_re:.3f} (threshold 0.85, chance 0.33)")
    assert acc_re > 0.85
    assert retrained.train_accuracy_[-1] >= retrained.train_accuracy_[0]
    # Torch inputs work and give identical predictions; seeded runs are deterministic.
    np.testing.assert_array_equal(retrained.predict(torch.as_tensor(X_test)), retrained.predict(X_test))
    again = HDClassifier(backend=name, dim=4000, n_levels=16, retrain_epochs=5, seed=0).fit(X_train, y_train)
    np.testing.assert_array_equal(again.prototypes_, retrained.prototypes_)


def test_ngram_encoder_separates_sequences() -> None:
    be = BSCBackend(dim=10_000, seed=0)
    enc = NGramEncoder(be, n=3, seed=1)
    a = list("abcdefgh") * 3
    b = list("hgfedcba") * 3
    ha, hb, ha2 = enc.encode([a, b, a])
    assert be.similarity(ha, ha2) == pytest.approx(1.0)
    assert be.similarity(ha, hb) < 0.2


def test_registry_wrapper() -> None:
    cls = MODEL_REGISTRY.get("hdc_classifier")
    assert cls is HDCClassifierModel
    rng = np.random.default_rng(5)
    X, y = gaussian_classes(60, rng)
    model = cls(backend="bsc", dim=2000, n_levels=16, retrain_epochs=2, seed=0)
    model.fit(torch.tensor(X, dtype=torch.float32), torch.tensor(y))
    out = model(torch.tensor(X, dtype=torch.float32))
    assert out.shape == (180, 1)
    assert float((out[:, 0].numpy() == y).mean()) > 0.8
