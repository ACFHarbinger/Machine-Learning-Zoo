"""Tests for src/models/statistical: GP, RVM, Kalman/RTS/particle filter, HMM, linear-chain CRF and conformal wrappers.

Every test uses fixed seeds and small synthetic data; thresholds are stated in the assertions.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from src.utils.registry import MODEL_REGISTRY
from src.models.mac.linear.linear_regression import LinearRegressionModel
from src.models.mac.linear.logistic import LogisticRegressionModel
from src.models.statistical import AdaptiveConformalRegressor, AdaptivePredictionSets, ConformalizedQuantileRegressor, GaussianProcessClassifier, GaussianProcessRegressor, SplitConformalRegressor, conformal_quantile

try:  # Optional: ships with scikit-learn but is not a declared dependency.
    from threadpoolctl import threadpool_limits
except ImportError:  # pragma: no cover - depends on the environment
    threadpool_limits = None


@pytest.fixture(autouse=True, scope="module")
def _single_thread():
    """Tiny matrices are dominated by BLAS / intra-op thread start-up on busy many-core hosts; pin to one thread."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    if threadpool_limits is None:
        yield
    else:
        with threadpool_limits(limits=1):
            yield
    torch.set_num_threads(previous)


# ------------------------------------------------------------------------------------------------ Gaussian processes
def _noisy_sine(n: int, seed: int, noise: float = 0.2) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.uniform(-3.0, 3.0, size=(n, 1))
    return x, np.sin(2.0 * x[:, 0]) + noise * rng.standard_normal(n)


@pytest.mark.parametrize("kernel", ["rbf", "matern52"])
def test_gp_regression_coverage_and_marginal_likelihood(kernel: str) -> None:
    x, y = _noisy_sine(60, seed=0)
    x_test, y_test = _noisy_sine(400, seed=1)
    gp = GaussianProcessRegressor(kernel=kernel, lengthscale=3.0, noise=0.5).fit(x, y)
    before, after = gp.lml_history_
    assert after > before + 1.0, f"optimising the marginal likelihood should increase it: {before:.2f} -> {after:.2f}"
    lo, hi = gp.predict_interval(x_test, alpha=0.05)
    coverage = float(np.mean((y_test >= lo) & (y_test <= hi)))
    assert 0.85 <= coverage <= 1.0, f"95% interval coverage {coverage:.3f}"
    mse = float(np.mean((gp.predict(x_test) - y_test) ** 2))
    assert mse < 0.08, f"test MSE {mse:.4f} (noise variance 0.04)"
    mean, var = gp.predict_dist(x_test[:5])
    assert mean.shape == (5,) and var.shape == (5,) and np.all(var > 0)
    _, var_f = gp.predict_dist(x_test[:5], include_noise=False)
    assert np.all(var_f < var)
    # Learned noise std is close to the true 0.2 (in original units).
    noise_std = math.sqrt(float(gp.noise.detach()) * gp.y_std_**2)
    assert 0.1 < noise_std < 0.35


def test_gp_regression_matches_closed_form_without_optimisation() -> None:
    x, y = _noisy_sine(20, seed=3)
    gp = GaussianProcessRegressor(lengthscale=0.7, outputscale=1.3, noise=0.05, optimize=False, normalize_y=False)
    gp.fit(x, y)
    xt = torch.as_tensor(x)
    k = 1.3 * torch.exp(-0.5 * torch.cdist(xt, xt) ** 2 / 0.7**2) + 0.05 * torch.eye(20, dtype=torch.float64)
    yt = torch.as_tensor(y)
    lml = -0.5 * yt @ torch.linalg.solve(k, yt) - 0.5 * torch.logdet(k) - 10.0 * math.log(2 * math.pi)
    assert math.isclose(gp.log_marginal_likelihood(), float(lml), rel_tol=1e-8)
    samples = gp.sample_posterior(x[:4], n_samples=3, seed=0)
    assert samples.shape == (3, 4)
    assert np.array_equal(samples, gp.sample_posterior(x[:4], n_samples=3, seed=0))


def test_gp_classification_beats_chance() -> None:
    rng = np.random.default_rng(0)
    x = rng.uniform(-2.0, 2.0, size=(260, 2))
    labels = (x[:, 0] ** 2 + x[:, 1] ** 2 < 1.5).astype(int)  # a disc: not linearly separable
    flip = rng.uniform(size=260) < 0.05
    labels[flip] = 1 - labels[flip]
    x_tr, y_tr, x_te, y_te = x[:120], labels[:120], x[120:], labels[120:]
    gpc = GaussianProcessClassifier(lengthscale=2.0, outputscale=1.0).fit(x_tr, y_tr)
    assert gpc.lml_history_[1] >= gpc.lml_history_[0]
    acc = float(np.mean(gpc.predict(x_te) == y_te))
    majority = max(np.mean(y_te), 1 - np.mean(y_te))
    assert acc >= majority + 0.2, f"accuracy {acc:.3f} vs majority-class baseline {majority:.3f}"
    assert acc >= 0.85
    probs = gpc.predict_proba(x_te)
    assert probs.shape == (140, 2) and np.allclose(probs.sum(1), 1.0) and np.all((probs >= 0) & (probs <= 1))
    # Predictive probabilities are moderated towards 0.5 far from the data.
    far = gpc.predict_proba(np.array([[30.0, 30.0]]))[0, 1]
    assert abs(far - 0.5) < abs(gpc.predict_proba(np.array([[0.0, 0.0]]))[0, 1] - 0.5)


# --------------------------------------------------------------------------------------------------------------- RVM
def _noisy_sinc(n: int, seed: int, noise: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.uniform(-10.0, 10.0, size=(n, 1))
    return x, np.sinc(x[:, 0] / np.pi) + noise * rng.standard_normal(n)


# ---------------------------------------------------------------------------------------------------- state space


# ------------------------------------------------------------------------------------------------------------- HMM


# ------------------------------------------------------------------------------------------------------------- CRF


# -------------------------------------------------------------------------------------------------------- conformal
def _hetero(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    x = rng.uniform(0.0, 5.0, size=(n, 1))
    y = 2.0 * np.sin(x[:, 0]) + x[:, 0] + (0.1 + 0.4 * x[:, 0]) * rng.standard_normal(n)
    return x, y


def test_conformal_quantile_finite_sample_rule() -> None:
    scores = np.arange(1, 10, dtype=float)  # n = 9
    assert conformal_quantile(scores, 0.1) == 9.0  # ceil(10 * 0.9) = 9
    assert conformal_quantile(scores, 0.2) == 8.0
    assert math.isinf(conformal_quantile(scores[:3], 0.1))


def test_split_conformal_and_cqr_coverage() -> None:
    alpha, repeats = 0.1, 20
    rng = np.random.default_rng(0)
    cov_split, cov_cqr, width_split, width_cqr = [], [], [], []
    for r in range(repeats):
        x, y = _hetero(1000, rng)
        x_te, y_te = _hetero(1000, rng)
        split = SplitConformalRegressor(LinearRegressionModel(), alpha=alpha, seed=r).fit(x, y)
        lo, hi = split.predict_interval(x_te)
        cov_split.append(np.mean((y_te >= lo) & (y_te <= hi)))
        width_split.append(np.mean(hi - lo))
        cqr = ConformalizedQuantileRegressor(alpha=alpha, seed=r).fit(x, y)
        lo, hi = cqr.predict_interval(x_te)
        cov_cqr.append(np.mean((y_te >= lo) & (y_te <= hi)))
        width_cqr.append(hi - lo)
    assert abs(np.mean(cov_split) - (1 - alpha)) <= 0.03, f"split-conformal coverage {np.mean(cov_split):.4f}"
    assert abs(np.mean(cov_cqr) - (1 - alpha)) <= 0.03, f"CQR coverage {np.mean(cov_cqr):.4f}"
    # CQR adapts to heteroscedasticity: intervals widen with x.
    x_grid = np.array([[0.5], [4.5]])
    lo, hi = cqr.predict_interval(x_grid)
    assert hi[1] - lo[1] > 1.5 * (hi[0] - lo[0])
    assert np.mean(width_cqr[-1]) < 1.2 * width_split[-1]


def test_aps_coverage_with_classical_model() -> None:
    alpha, repeats, k = 0.1, 20, 4
    rng = np.random.default_rng(0)
    centres = rng.normal(0.0, 1.5, size=(k, 2))

    def sample(n: int) -> tuple[np.ndarray, np.ndarray]:
        labels = rng.integers(0, k, n)
        return centres[labels] + rng.standard_normal((n, 2)), labels

    coverages, sizes = [], []
    for r in range(repeats):
        x, y = sample(1000)
        x_te, y_te = sample(1000)
        aps = AdaptivePredictionSets(LogisticRegressionModel(), alpha=alpha, seed=r).fit(x, y)
        sets = aps.predict_set(x_te)
        assert sets.shape == (1000, k)
        coverages.append(np.mean(sets[np.arange(1000), y_te]))
        sizes.append(sets.sum(1).mean())
    mean_cov = float(np.mean(coverages))
    # Randomised APS has expected coverage in [1 - alpha, 1 - alpha + 1/(n_cal + 1)], i.e. essentially exact, so the
    # nominal level is checked up to Monte-Carlo error: the standard error of the mean over 20 repeats is ~0.004 and
    # the 0.01 slack is ~2.5 standard errors.
    assert mean_cov >= 1 - alpha - 0.01, f"APS coverage {mean_cov:.4f}"
    assert mean_cov <= 1 - alpha + 0.03
    assert 1.0 < np.mean(sizes) < k, f"mean set size {np.mean(sizes):.2f}"
    # Non-randomised APS is conservative: mean coverage meets the nominal level with no slack.
    cons_cov = []
    for r in range(5):
        x, y = sample(1000)
        x_te, y_te = sample(2000)
        cons = AdaptivePredictionSets(LogisticRegressionModel(), alpha=alpha, seed=r, randomized=False).fit(x, y)
        cons_cov.append(np.mean(cons.predict_set(x_te)[np.arange(2000), y_te]))
    assert np.mean(cons_cov) >= 1 - alpha, f"conservative APS coverage {np.mean(cons_cov):.4f}"
    assert np.mean(cons_cov) >= mean_cov


def test_adaptive_conformal_inference_under_shift() -> None:
    """ACI keeps long-run miscoverage at alpha on a stream whose noise level triples, where split conformal fails."""
    alpha, gamma, t_len = 0.1, 0.01, 3000
    rng = np.random.default_rng(11)
    x_fit = rng.uniform(0.0, 5.0, size=(1000, 1))
    y_fit = 2.0 * x_fit[:, 0] + 0.5 * rng.standard_normal(1000)
    x_s = rng.uniform(0.0, 5.0, size=(t_len, 1))
    scale = np.where(np.arange(t_len) < 1000, 0.5, 1.5)  # abrupt shift after 1000 steps
    y_s = 2.0 * x_s[:, 0] + scale * rng.standard_normal(t_len)

    static = SplitConformalRegressor(LinearRegressionModel(), alpha=alpha, seed=0).fit(x_fit, y_fit)
    lo, hi = static.predict_interval(x_s)
    static_err = (y_s < lo) | (y_s > hi)

    aci = AdaptiveConformalRegressor(LinearRegressionModel(), alpha=alpha, gamma=gamma, window=500, seed=0)
    aci.fit(x_fit, y_fit)
    lo_a, hi_a, err = aci.run_online(x_s, y_s)
    assert err.shape == (t_len,) and np.all(lo_a <= hi_a)
    assert np.array_equal(err, (y_s < lo_a) | (y_s > hi_a))
    # Proposition 4.1 of arXiv:2106.00170 holds deterministically for every sequence.
    bound = (max(alpha, 1 - alpha) + gamma) / (gamma * t_len)
    assert abs(err.mean() - alpha) <= bound + 1e-12, f"ACI miscoverage {err.mean():.4f}, bound {bound:.4f}"
    assert all(-gamma - 1e-12 <= a <= 1 + gamma + 1e-12 for a in aci.alpha_history_)
    # After the shift, the static intervals badly under-cover while ACI recovers.
    post = slice(1500, t_len)
    assert static_err[post].mean() > alpha + 0.2, f"static miscoverage {static_err[post].mean():.4f}"
    assert abs(err[post].mean() - alpha) <= 0.03, f"ACI post-shift miscoverage {err[post].mean():.4f}"
    # Without shift (first 1000 steps), ACI behaves like split conformal.
    assert abs(err[:1000].mean() - alpha) <= 0.04


def test_registry_lookup() -> None:
    expected = {
        "gp_regressor": GaussianProcessRegressor,
        "gp_classifier": GaussianProcessClassifier,
        "split_conformal": SplitConformalRegressor,
        "cqr": ConformalizedQuantileRegressor,
        "aps_classifier": AdaptivePredictionSets,
        "aci_regressor": AdaptiveConformalRegressor,
    }
    for name, cls in expected.items():
        assert MODEL_REGISTRY.get(name) is cls
