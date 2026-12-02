"""Tests for unit c5: spectral clustering, Affinity Propagation, NMF, Isomap/LLE, Growing Neural Gas, Fuzzy ART/ARTMAP.

All datasets are generated in numpy with fixed seeds (n <= 500). sklearn is used only for k-means baselines and the
adjusted Rand index.
"""

from __future__ import annotations

from collections.abc import Iterator
from itertools import pairwise

import numpy as np
import pytest
import torch
from numpy.typing import NDArray
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score
from src.exceptions import ConfigurationError, DataError
from src.models.competitive.art import FuzzyART, FuzzyARTMAP
from src.models.competitive.neural_gas import GrowingNeuralGas
from src.models.helper import clustering, dim_reduction  # noqa: F401  (registers the wrappers)
from src.models.helper.clustering_algorithm.affinity_propagation import AffinityPropagationAlgorithm
from src.models.helper.clustering_algorithm.kmeans import KMeansAlgorithm
from src.models.helper.clustering_algorithm.spectral import SpectralClusteringAlgorithm
from src.models.helper.dimensionality_reduction.manifold import IsomapAlgorithm, LLEAlgorithm
from src.models.helper.dimensionality_reduction.nmf import NMFAlgorithm, nmf_objective
from src.utils.registry import MODEL_REGISTRY
from threadpoolctl import threadpool_limits


@pytest.fixture(autouse=True)
def _single_thread_blas() -> Iterator[None]:
    """Pin BLAS/OpenMP to one thread so the dense eigen-solvers stay fast on a busy CPU."""
    with threadpool_limits(limits=1):
        yield


# --------------------------------------------------------------------------- data


def make_moons(n: int, noise: float, seed: int) -> tuple[NDArray[np.float64], NDArray[np.int_]]:
    """Two interleaved half circles."""
    rng = np.random.default_rng(seed)
    h = n // 2
    t1, t2 = np.linspace(0, np.pi, h), np.linspace(0, np.pi, n - h)
    X = np.vstack([np.c_[np.cos(t1), np.sin(t1)], np.c_[1 - np.cos(t2), 0.5 - np.sin(t2)]])
    return X + noise * rng.standard_normal(X.shape), np.r_[np.zeros(h), np.ones(n - h)].astype(np.int_)


def make_circles(n: int, noise: float, seed: int, factor: float = 0.5) -> tuple[NDArray[np.float64], NDArray[np.int_]]:
    """Two concentric circles."""
    rng = np.random.default_rng(seed)
    h = n // 2
    t1 = np.linspace(0, 2 * np.pi, h, endpoint=False)
    t2 = np.linspace(0, 2 * np.pi, n - h, endpoint=False)
    X = np.vstack([np.c_[np.cos(t1), np.sin(t1)], factor * np.c_[np.cos(t2), np.sin(t2)]])
    return X + noise * rng.standard_normal(X.shape), np.r_[np.zeros(h), np.ones(n - h)].astype(np.int_)


def make_blobs(
    centers: list[list[float]], n_per: int, std: float, seed: int
) -> tuple[NDArray[np.float64], NDArray[np.int_]]:
    """Isotropic Gaussian blobs, shuffled."""
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.normal(c, std, (n_per, len(c))) for c in centers])
    y = np.repeat(np.arange(len(centers)), n_per)
    order = rng.permutation(len(y))
    return X[order], y[order]


def make_swiss_roll(n: int, seed: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Swiss roll in 3-D and its roll parameter ``t``."""
    rng = np.random.default_rng(seed)
    t = rng.uniform(1.5 * np.pi, 4.5 * np.pi, n)
    height = rng.uniform(0.0, 5.0, n)
    return np.c_[t * np.cos(t), height, t * np.sin(t)], t


def make_ring(n: int, seed: int) -> NDArray[np.float64]:
    """Points on an annulus of radii 0.8-1.0."""
    rng = np.random.default_rng(seed)
    angle = rng.uniform(0, 2 * np.pi, n)
    radius = rng.uniform(0.8, 1.0, n)
    return np.c_[radius * np.cos(angle), radius * np.sin(angle)]


# --------------------------------------------------------------- 1. spectral


@pytest.mark.parametrize(
    "dataset", [make_moons(300, 0.05, 0), make_circles(300, 0.04, 0)], ids=["two_moons", "circles"]
)
def test_spectral_beats_kmeans_on_non_convex(dataset: tuple[NDArray[np.float64], NDArray[np.int_]]) -> None:
    """Spectral clustering separates moons/circles (ARI > 0.9) where k-means fails (ARI < 0.5)."""
    X, y = dataset
    labels = SpectralClusteringAlgorithm(n_clusters=2, n_neighbors=10, random_state=0).fit_predict(X)
    km = KMeansAlgorithm(n_clusters=2, n_init=10, random_state=0).fit_predict(X)
    assert adjusted_rand_score(y, labels) > 0.9
    assert adjusted_rand_score(y, km) < 0.5


def test_spectral_shapes_embedding_and_determinism() -> None:
    """Embedding rows are unit-norm, eigenvalues of L_sym lie in [0, 2], predict and seeds are consistent."""
    X, _ = make_moons(200, 0.05, 1)
    a = SpectralClusteringAlgorithm(n_clusters=2, random_state=3).fit(X)
    b = SpectralClusteringAlgorithm(n_clusters=2, random_state=3).fit(X)
    assert a.labels_ is not None and a.embedding_ is not None and a.eigenvalues_ is not None
    assert a.labels_.shape == (200,)
    np.testing.assert_allclose(np.linalg.norm(a.embedding_, axis=1), 1.0, atol=1e-10)
    assert np.all(a.eigenvalues_ >= -1e-9) and np.all(a.eigenvalues_ <= 2 + 1e-9)
    assert np.array_equal(a.labels_, b.labels_)
    assert np.array_equal(a.predict(X), a.labels_)
    rbf = SpectralClusteringAlgorithm(n_clusters=2, affinity="rbf", gamma=20.0, random_state=0).fit_predict(X)
    assert rbf.shape == (200,)
    with pytest.raises(ConfigurationError):
        SpectralClusteringAlgorithm(affinity="bogus")  # type: ignore[arg-type]


# ----------------------------------------------------- 2. affinity propagation

FOUR_CENTERS = [[0.0, 0.0], [10.0, 0.0], [0.0, 10.0], [10.0, 10.0]]


def test_affinity_propagation_median_preference_recovers_blobs() -> None:
    """With the median preference AP finds the four well-separated blobs exactly."""
    X, y = make_blobs(FOUR_CENTERS, 40, 0.7, 0)
    ap = AffinityPropagationAlgorithm(damping=0.9, max_iter=1000, random_state=0).fit(X)
    assert ap.converged_
    assert ap.n_clusters_ == 4
    assert ap.labels_ is not None and adjusted_rand_score(y, ap.labels_) == pytest.approx(1.0)
    # Exemplars are data points and label themselves; new points go to the nearest exemplar.
    assert ap.cluster_centers_indices_ is not None
    exemplars = ap.cluster_centers_indices_
    assert np.array_equal(ap.labels_[exemplars], np.arange(4))
    assert np.array_equal(ap.predict(X), ap.labels_)


def test_affinity_propagation_cluster_count_grows_with_preference() -> None:
    """The number of exemplars is non-decreasing as the preference rises."""
    X, _ = make_blobs(FOUR_CENTERS, 40, 0.7, 0)
    S = -np.sum((X[:, None] - X[None]) ** 2, axis=-1)
    med = float(np.median(S[~np.eye(len(X), dtype=bool)]))
    prefs = [float(S.min()), 5 * med, med, med / 5, med / 50, -1.0]
    counts = [
        AffinityPropagationAlgorithm(damping=0.9, max_iter=2000, convergence_iter=50, preference=p, random_state=0)
        .fit(X)
        .n_clusters_
        for p in prefs
    ]
    assert all(b >= a for a, b in pairwise(counts)), counts
    assert counts[-1] > counts[0]


def test_affinity_propagation_determinism_and_validation() -> None:
    """Seeded runs agree; bad damping is rejected."""
    X, _ = make_blobs(FOUR_CENTERS[:3], 20, 0.5, 2)
    a = AffinityPropagationAlgorithm(damping=0.8, random_state=1).fit_predict(X)
    b = AffinityPropagationAlgorithm(damping=0.8, random_state=1).fit_predict(X)
    assert np.array_equal(a, b)
    with pytest.raises(ConfigurationError):
        AffinityPropagationAlgorithm(damping=0.3)


# --------------------------------------------------------------------- 3. NMF


def planted_nmf(n: int, m: int, k: int, seed: int) -> NDArray[np.float64]:
    """An exactly rank-``k`` non-negative matrix ``W H``."""
    rng = np.random.default_rng(seed)
    return rng.uniform(0, 1, (n, k)) @ rng.uniform(0, 1, (k, m))


@pytest.mark.parametrize("loss", ["frobenius", "kl"])
def test_nmf_objective_monotone_and_non_negative(loss: str) -> None:
    """The multiplicative updates never increase the objective and keep both factors non-negative."""
    V = planted_nmf(60, 30, 4, 0) + 0.01
    model = NMFAlgorithm(n_components=4, loss=loss, max_iter=300, tol=0.0, random_state=0)  # type: ignore[arg-type]
    W = model.fit_transform(V)
    hist = np.asarray(model.objective_history_)
    assert hist.shape == (301,)
    slack = 1e-12 * np.abs(hist[:-1]) + 1e-12
    assert np.all(np.diff(hist) <= slack)
    assert hist[-1] < 0.05 * hist[0]
    assert model.components_ is not None
    assert np.all(W >= 0) and np.all(model.components_ >= 0)
    assert W.shape == (60, 4) and model.components_.shape == (4, 30)
    assert model.reconstruction_err_ == pytest.approx(nmf_objective(V, W, model.components_, loss))  # type: ignore[arg-type]


@pytest.mark.parametrize("loss", ["frobenius", "kl"])
def test_nmf_reconstructs_planted_rank(loss: str) -> None:
    """A planted rank-4 matrix is reconstructed to relative Frobenius error < 2%."""
    V = planted_nmf(80, 40, 4, 1)
    model = NMFAlgorithm(n_components=4, loss=loss, max_iter=2000, tol=0.0, random_state=0)  # type: ignore[arg-type]
    W = model.fit_transform(V)
    rel = np.linalg.norm(V - model.inverse_transform(W)) / np.linalg.norm(V)
    assert rel < 0.02, rel
    # Encoding the training data again with the learned basis gives a comparable reconstruction.
    codes = model.transform(V, max_iter=2000)
    assert np.linalg.norm(V - model.inverse_transform(codes)) / np.linalg.norm(V) < 0.05


def test_nmf_determinism_and_validation() -> None:
    """Seeded fits agree and negative input is rejected."""
    V = planted_nmf(30, 20, 3, 2)
    a = NMFAlgorithm(3, max_iter=50, random_state=5).fit_transform(V)
    b = NMFAlgorithm(3, max_iter=50, random_state=5).fit_transform(V)
    np.testing.assert_array_equal(a, b)
    with pytest.raises(DataError):
        NMFAlgorithm(2).fit(-V)
    with pytest.raises(ConfigurationError):
        NMFAlgorithm(2, loss="hinge")  # type: ignore[arg-type]


# ---------------------------------------------------------- 4. Isomap and LLE


def _abs_spearman(a: NDArray[np.float64], b: NDArray[np.float64]) -> float:
    return float(abs(spearmanr(a, b)[0]))


def test_isomap_and_lle_unroll_swiss_roll_better_than_pca() -> None:
    """1-D Isomap and LLE embeddings follow the roll parameter (|Spearman| > 0.9); PCA does not."""
    X, t = make_swiss_roll(500, 0)
    iso = IsomapAlgorithm(n_components=1, n_neighbors=10).fit_transform(X)
    lle = LLEAlgorithm(n_components=1, n_neighbors=10).fit_transform(X)
    Xc = X - X.mean(axis=0)
    pca = Xc @ np.linalg.svd(Xc, full_matrices=False)[2][0]
    rho_iso, rho_lle, rho_pca = _abs_spearman(iso[:, 0], t), _abs_spearman(lle[:, 0], t), _abs_spearman(pca, t)
    assert rho_iso > 0.9 and rho_lle > 0.9
    assert rho_pca < min(rho_iso, rho_lle)
    assert rho_pca < 0.5


def test_isomap_properties() -> None:
    """Shapes, out-of-sample consistency on training points, and disconnected-graph error."""
    X, _ = make_swiss_roll(300, 1)
    model = IsomapAlgorithm(n_components=2, n_neighbors=10)
    Y = model.fit_transform(X)
    assert Y.shape == (300, 2)
    assert model.dist_matrix_ is not None and np.allclose(model.dist_matrix_, model.dist_matrix_.T)
    np.testing.assert_allclose(model.transform(X[:20]), Y[:20], atol=1e-6)
    assert 0.0 <= model.reconstruction_error() < 0.2
    far = np.vstack([X, X + 1000.0])
    with pytest.raises(DataError):
        IsomapAlgorithm(n_components=1, n_neighbors=5).fit(far)


def test_lle_properties_and_determinism() -> None:
    """Weights rows sum to one, embedding is centred with unit variance, and repeated fits agree."""
    X, _ = make_swiss_roll(300, 2)
    model = LLEAlgorithm(n_components=2, n_neighbors=10)
    Y = model.fit_transform(X)
    assert Y.shape == (300, 2)
    assert model.reconstruction_weights_ is not None
    np.testing.assert_allclose(model.reconstruction_weights_.sum(axis=1), 1.0, atol=1e-8)
    np.testing.assert_allclose(Y.mean(axis=0), 0.0, atol=1e-6)
    np.testing.assert_allclose(Y.T @ Y / 300, np.eye(2), atol=1e-6)
    np.testing.assert_allclose(LLEAlgorithm(2, 10).fit_transform(X), Y)
    out = model.transform(X[:10] + 1e-3)
    assert out.shape == (10, 2)
    assert np.max(np.abs(out - Y[:10])) < 0.5


# -------------------------------------------------------- 5. Growing Neural Gas


def _has_cycle(n_nodes: int, edges: NDArray[np.int_]) -> bool:
    """A connected undirected graph has a cycle iff it has at least as many edges as nodes."""
    return len(edges) >= n_nodes


def test_gng_ring_quantisation_and_topology() -> None:
    """On a ring the quantisation error falls during training and the graph is one component with a cycle."""
    ring = make_ring(400, 0)
    rng = np.random.default_rng(1)
    gng = GrowingNeuralGas(max_nodes=30, random_state=0)
    gng.partial_fit(ring[:50])
    errors = [gng.quantization_error(ring)]
    for _ in range(15):
        gng.partial_fit(ring[rng.permutation(len(ring))])
        errors.append(gng.quantization_error(ring))
    assert errors[-1] < 0.25 * errors[0]
    assert errors[-1] <= min(errors[:5])
    assert gng.nodes_ is not None and gng.edges_ is not None
    assert gng.nodes_.shape == (30, 2)
    assert gng.edges_.shape[1] == 2 and np.all(gng.edges_[:, 0] < gng.edges_[:, 1])
    n_comp, _ = connected_components(
        coo_matrix((np.ones(len(gng.edges_)), (gng.edges_[:, 0], gng.edges_[:, 1])), shape=(30, 30)),
        directed=False,
    )
    assert n_comp == 1 and gng.n_components_ == 1
    assert _has_cycle(30, gng.edges_)
    assert gng.ages_ is not None and np.all(gng.ages_ <= gng.a_max)


def test_gng_two_blobs_two_components_and_determinism() -> None:
    """Two separated blobs give a two-component graph whose components match the blobs."""
    X, y = make_blobs([[0.0, 0.0], [5.0, 5.0]], 200, 0.3, 0)
    a = GrowingNeuralGas(max_nodes=20, n_epochs=10, random_state=0).fit(X)
    b = GrowingNeuralGas(max_nodes=20, n_epochs=10, random_state=0).fit(X)
    assert a.n_components_ == 2
    assert adjusted_rand_score(y, a.predict(X)) == pytest.approx(1.0)
    assert a.nodes_ is not None and b.nodes_ is not None
    np.testing.assert_array_equal(a.nodes_, b.nodes_)
    assert a.transform(X).shape == (400,)


# ---------------------------------------------------------- 6. Fuzzy ART/ARTMAP


def test_fuzzy_art_complement_coding_norm() -> None:
    """Complement-coded inputs have |I| = M for every sample."""
    X = np.random.default_rng(0).uniform(0, 1, (100, 3))
    coded = FuzzyART.complement_code(X)
    assert coded.shape == (100, 6)
    np.testing.assert_allclose(coded.sum(axis=1), 3.0)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_fuzzy_art_categories_non_decreasing_in_vigilance(seed: int) -> None:
    """Box sizes obey |R_j| <= M (1 - rho) (guaranteed), and the category count does not fall along a coarse rho grid.

    The count check is an empirical regression check on these fixed seeds only: Fuzzy ART's category count is
    order-dependent and is not monotone in vigilance in general (seed 6 on this grid gives ..., 11, 9, ...).
    ``test_fuzzy_art_mean_categories_increase_with_vigilance`` checks the trend over many seeds.
    """
    X = np.random.default_rng(seed).uniform(0, 1, (300, 2))
    grid = [0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95]
    counts = []
    for rho in grid:
        art = FuzzyART(rho=rho).fit(X)
        counts.append(art.n_categories_)
        box_sizes = 2 - art.weights_.sum(axis=1)  # |R_j| = M - |w_j| with complement coding, M = 2.
        assert np.all(box_sizes <= 2 * (1 - rho) + 1e-9)
    assert all(b >= a for a, b in pairwise(counts)), counts
    assert counts[-1] > counts[0]


def test_fuzzy_art_mean_categories_increase_with_vigilance() -> None:
    """Averaged over 20 data seeds, the category count strictly increases along the rho grid."""
    grid = [0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95]
    counts = np.array(
        [
            [FuzzyART(rho=rho).fit(np.random.default_rng(seed).uniform(0, 1, (300, 2))).n_categories_ for rho in grid]
            for seed in range(20)
        ]
    )
    means = counts.mean(axis=0)
    assert np.all(np.diff(means) > 0), means


def test_fuzzy_art_stability_and_partial_fit() -> None:
    """A second pass over the same data commits no new categories; weights never increase."""
    X = np.random.default_rng(3).uniform(0, 1, (200, 2))
    art = FuzzyART(rho=0.8).fit(X)
    before_n, before_w = art.n_categories_, art.weights_
    art.partial_fit(X)
    assert art.n_categories_ == before_n
    assert np.all(art.weights_ <= before_w + 1e-12)
    assert art.labels_ is not None and art.labels_.shape == (200,)
    assert np.array_equal(FuzzyART(rho=0.8).fit_predict(X), FuzzyART(rho=0.8).fit_predict(X))
    with pytest.raises(DataError):
        FuzzyART().fit(X + 2.0)


def test_fuzzy_artmap_classifies_blobs() -> None:
    """ARTMAP reaches > 0.9 test accuracy on Gaussian blobs in [0, 1]^2 and trains in one pass."""
    X, y = make_blobs([[0.2, 0.2], [0.8, 0.25], [0.5, 0.8]], 100, 0.08, 0)
    X = np.clip(X, 0.0, 1.0)
    model = FuzzyARTMAP(random_state=0).fit(X[:200], y[:200])
    assert model.score(X[200:], y[200:]) > 0.9
    assert model.score(X[:200], y[:200]) == pytest.approx(1.0)
    assert model.n_categories_ >= 3
    # Incremental learning keeps the classes and can add more categories.
    n_before = model.n_categories_
    model.partial_fit(X[200:], y[200:])
    assert model.n_categories_ >= n_before
    with pytest.raises(DataError):
        model.partial_fit(X[:5])
    with pytest.raises(DataError):
        FuzzyARTMAP().fit(X[:10], y[:5])


def test_fuzzy_artmap_match_tracking_resolves_conflicts() -> None:
    """Overlapping classes trigger match tracking and still give perfect training accuracy with fast learning."""
    rng = np.random.default_rng(4)
    X = rng.uniform(0, 1, (300, 2))
    y = ((X[:, 0] - 0.5) * (X[:, 1] - 0.5) > 0).astype(np.int_)  # XOR-like quadrants.
    model = FuzzyARTMAP(n_epochs=3, random_state=0).fit(X, y)
    assert model.n_match_tracking_ > 0
    assert model.score(X, y) > 0.95


# -------------------------------------------------------------- registry/wrappers


@pytest.mark.parametrize(
    "name",
    [
        "spectral_clustering",
        "affinity_propagation",
        "nmf",
        "isomap",
        "lle",
        "growing_neural_gas",
        "fuzzy_art",
        "fuzzy_artmap",
    ],
)
def test_registry_lookup(name: str) -> None:
    """Every new model is registered and constructible with defaults."""
    model = MODEL_REGISTRY.get(name)()
    assert model.model is not None


def test_wrappers_fit_and_forward() -> None:
    """The ClassicalModel wrappers fit on tensors and return one output row per sample."""
    X, y = make_blobs([[0.2, 0.2], [0.8, 0.8]], 30, 0.05, 0)
    X = np.clip(X, 0, 1)
    xt = torch.tensor(X, dtype=torch.float32)
    spectral = MODEL_REGISTRY.get("spectral_clustering")(n_clusters=2, random_state=0)
    spectral.fit(xt)
    assert spectral(xt).shape == (60, 1)
    lle = MODEL_REGISTRY.get("lle")(n_components=1, n_neighbors=8)
    lle.fit(xt)
    assert lle(xt).shape == (60, 1)
    artmap = MODEL_REGISTRY.get("fuzzy_artmap")()
    artmap.fit(xt, torch.tensor(y))
    assert np.array_equal(artmap(xt).numpy().ravel().astype(int), y)
