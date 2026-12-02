"""Tests for src/models/statistical: GP, RVM, Kalman/RTS/particle filter, HMM, linear-chain CRF and conformal wrappers.

Every test uses fixed seeds and small synthetic data; thresholds are stated in the assertions.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
import torch
from scipy.optimize import linear_sum_assignment
from src.models.mac.linear.linear_regression import LinearRegressionModel
from src.models.mac.linear.logistic import LogisticRegressionModel
from src.models.statistical import (
    AdaptiveConformalRegressor,
    AdaptivePredictionSets,
    BootstrapParticleFilter,
    ConformalizedQuantileRegressor,
    CRFConfig,
    CRFTagger,
    GaussianProcessClassifier,
    GaussianProcessRegressor,
    HiddenMarkovModel,
    KalmanFilter,
    LinearChainCRF,
    RVMClassifier,
    RVMRegressor,
    SplitConformalRegressor,
    bio_transition_constraints,
    conformal_quantile,
)
from src.utils.registry import MODEL_REGISTRY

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


def test_registry_lookup() -> None:
    expected = {
        "gp_regressor": GaussianProcessRegressor,
        "gp_classifier": GaussianProcessClassifier,
        "rvm_regressor": RVMRegressor,
        "rvm_classifier": RVMClassifier,
        "kalman_filter": KalmanFilter,
        "particle_filter": BootstrapParticleFilter,
        "hmm": HiddenMarkovModel,
        "linear_chain_crf": LinearChainCRF,
        "crf_tagger": CRFTagger,
        "split_conformal": SplitConformalRegressor,
        "cqr": ConformalizedQuantileRegressor,
        "aps_classifier": AdaptivePredictionSets,
        "aci_regressor": AdaptiveConformalRegressor,
    }
    for name, cls in expected.items():
        assert MODEL_REGISTRY.get(name) is cls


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


def test_rvm_regression_is_sparse_and_accurate() -> None:
    x, y = _noisy_sinc(100, seed=0)
    x_test = np.linspace(-10, 10, 500)[:, None]
    rvm = RVMRegressor(kernel="rbf", gamma=0.1).fit(x, y)
    assert rvm.n_relevance_vectors < 20, f"{rvm.n_relevance_vectors} relevance vectors out of 100 (< 20%)"
    assert rvm.n_relevance_vectors >= 3
    mse = float(np.mean((rvm.predict(x_test) - np.sinc(x_test[:, 0] / np.pi)) ** 2))
    assert mse < 0.01, f"MSE to the noise-free sinc {mse:.4f}"
    noise_std = 1.0 / math.sqrt(rvm.beta_)
    assert 0.05 < noise_std < 0.2
    lo, hi = rvm.predict_interval(x_test)
    assert np.all(hi > lo)
    # Deterministic.
    again = RVMRegressor(kernel="rbf", gamma=0.1).fit(x, y)
    assert np.array_equal(again.relevance_indices_, rvm.relevance_indices_)


def test_rvm_classification() -> None:
    rng = np.random.default_rng(1)
    x = rng.uniform(-2.0, 2.0, size=(300, 2))
    labels = np.where(x[:, 1] > np.sin(2.0 * x[:, 0]), "up", "down")
    x_tr, y_tr, x_te, y_te = x[:150], labels[:150], x[150:], labels[150:]
    rvm = RVMClassifier(kernel="rbf", gamma=1.0).fit(x_tr, y_tr)
    acc = float(np.mean(rvm.predict(x_te) == y_te))
    majority = max(np.mean(y_te == "up"), np.mean(y_te == "down"))
    assert acc >= max(0.85, majority + 0.25), f"accuracy {acc:.3f}, majority {majority:.3f}"
    assert rvm.n_relevance_vectors < 0.25 * 150
    probs = rvm.predict_proba(x_te)
    assert probs.shape == (150, 2) and np.allclose(probs.sum(1), 1.0)


# ---------------------------------------------------------------------------------------------------- state space
def _constant_velocity(seed: int, steps: int = 200, q: float = 0.05, r: float = 1.0) -> tuple[KalmanFilter, ...]:
    dt = 1.0
    a = torch.tensor([[1.0, dt], [0.0, 1.0]], dtype=torch.float64)
    c = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    qm = q * torch.tensor([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]], dtype=torch.float64)
    rm = torch.tensor([[r**2]], dtype=torch.float64)
    kf = KalmanFilter(2, 1, a, c, qm, rm, torch.zeros(2, dtype=torch.float64), torch.eye(2, dtype=torch.float64))
    states, obs = kf.sample(steps, 1, generator=torch.Generator().manual_seed(seed))
    return kf, states[0], obs[0]


def test_kalman_filter_and_rts_smoother_reduce_error() -> None:
    kf, states, obs = _constant_velocity(seed=0)
    pos = states[:, 0]
    raw = float(torch.sqrt(((obs[:, 0] - pos) ** 2).mean()))
    filt = kf.predict(obs, smooth=False)
    smooth = kf.predict(obs)
    filt_rmse = float(torch.sqrt(((filt[:, 0] - pos) ** 2).mean()))
    smooth_rmse = float(torch.sqrt(((smooth[:, 0] - pos) ** 2).mean()))
    assert filt_rmse < 0.8 * raw, f"filtered RMSE {filt_rmse:.3f} vs observation-noise RMSE {raw:.3f}"
    assert smooth_rmse < filt_rmse, f"smoothed RMSE {smooth_rmse:.3f} vs filtered {filt_rmse:.3f}"
    means, covs = kf.predict_dist(obs)
    assert means.shape == (200, 2) and covs.shape == (200, 2, 2)
    # Smoothed variances never exceed filtered variances.
    _, fcovs = kf.predict_dist(obs, smooth=False)
    assert torch.all(covs.diagonal(dim1=-2, dim2=-1) <= fcovs.diagonal(dim1=-2, dim2=-1) + 1e-12)


def test_kalman_em_increases_likelihood_and_handles_missing_data() -> None:
    kf, _, obs = _constant_velocity(seed=1, steps=150)
    model = KalmanFilter(2, 1, transition=kf.A.detach(), observation=kf.C.detach())
    model.fit(obs, n_iter=15, tol=-1.0, learn=("Q", "R"))
    assert np.diff(model.history_).min() > -1e-6
    assert model.history_[-1] > model.history_[0]
    mask = torch.ones(150, dtype=torch.bool)
    mask[40:60] = False
    ll_missing = kf.log_likelihood(obs, mask)
    assert torch.isfinite(ll_missing)
    assert kf.predict(obs, mask).shape == (150, 2)


def test_particle_filter_matches_kalman_on_linear_model() -> None:
    # q = 0.2 keeps enough process noise that resampling does not impoverish the velocity particles.
    kf, _, obs = _constant_velocity(seed=2, steps=60, q=0.2)
    pf = BootstrapParticleFilter.from_linear_gaussian(kf, n_particles=500, seed=0)
    pf_means, pf_covs = pf.predict_dist(obs)
    kf_means = kf.predict(obs, smooth=False)
    kf_sd = torch.sqrt(kf.filter(obs).filtered_covs[0, :, 0, 0]).detach()
    rms_diff = float(torch.sqrt(((pf_means[:, 0] - kf_means[:, 0]) ** 2).mean()))
    assert rms_diff < 0.25 * float(kf_sd.mean()), f"PF vs KF position RMS diff {rms_diff:.4f}, KF sd {kf_sd.mean():.3f}"
    assert pf_covs.shape == (60, 2, 2)
    # Log-likelihood estimate is close to the exact one.
    assert abs(float(pf.filter(obs).log_likelihood) - float(kf.log_likelihood(obs).detach())) < 2.0
    # Seeded determinism, and systematic resampling also works.
    assert torch.equal(pf.predict(obs), pf_means)
    sys_pf = BootstrapParticleFilter.from_linear_gaussian(kf, n_particles=500, seed=0, resampling="systematic")
    assert float(torch.sqrt(((sys_pf.predict(obs)[:, 0] - kf_means[:, 0]) ** 2).mean())) < 0.25 * float(kf_sd.mean())


def test_particle_filter_nonlinear_model() -> None:
    """Univariate nonstationary growth model from the bootstrap-filter reference (Section 4)."""
    gen = torch.Generator().manual_seed(0)
    steps = 50
    x = torch.zeros(steps, dtype=torch.float64)
    y = torch.zeros(steps, 1, dtype=torch.float64)
    x[0] = torch.randn((), generator=gen, dtype=torch.float64) * math.sqrt(5.0)
    for t in range(steps):
        if t > 0:
            prev = x[t - 1]
            x[t] = 0.5 * prev + 25 * prev / (1 + prev**2) + 8 * math.cos(1.2 * t)
            x[t] += math.sqrt(10.0) * torch.randn((), generator=gen, dtype=torch.float64)
        y[t, 0] = x[t] ** 2 / 20 + torch.randn((), generator=gen, dtype=torch.float64)

    def initial(n: int, g: torch.Generator) -> torch.Tensor:
        return math.sqrt(5.0) * torch.randn(n, 1, generator=g, dtype=torch.float64)

    def transition(p: torch.Tensor, t: int, g: torch.Generator) -> torch.Tensor:
        mean = 0.5 * p + 25 * p / (1 + p**2) + 8 * math.cos(1.2 * t)
        return mean + math.sqrt(10.0) * torch.randn(p.shape, generator=g, dtype=p.dtype)

    def loglik(y_t: torch.Tensor, p: torch.Tensor, t: int) -> torch.Tensor:
        return -0.5 * (y_t[0] - p[:, 0] ** 2 / 20) ** 2

    pf = BootstrapParticleFilter(initial, transition, loglik, n_particles=1000, seed=0)
    est = pf.fit(y).result_.means[:, 0]
    # The likelihood is symmetric in x, so score the magnitude; a prior-only guess does much worse.
    err = float(torch.sqrt(((est.abs() - x.abs()) ** 2).mean()))
    baseline = float(torch.sqrt(((x.abs() - x.abs().mean()) ** 2).mean()))
    assert err < 0.6 * baseline, f"PF |x| RMSE {err:.3f} vs constant baseline {baseline:.3f}"


# ------------------------------------------------------------------------------------------------------------- HMM
def _gaussian_hmm(seed: int = 0) -> HiddenMarkovModel:
    hmm = HiddenMarkovModel(n_states=3, n_features=2, emission="gaussian", seed=seed)
    gen = torch.Generator().manual_seed(seed)
    start = torch.rand(3, generator=gen, dtype=torch.float64) + 0.1
    trans = torch.rand(3, 3, generator=gen, dtype=torch.float64) + 0.1
    hmm.set_parameters(
        start_probs=start / start.sum(),
        transition=trans / trans.sum(-1, keepdim=True),
        means=torch.randn(3, 2, generator=gen, dtype=torch.float64),
        variances=torch.rand(3, 2, generator=gen, dtype=torch.float64) + 0.5,
    )
    return hmm


def _hmm_brute_force(hmm: HiddenMarkovModel, obs: torch.Tensor) -> tuple[torch.Tensor, tuple[int, ...]]:
    """Enumerate every state path: returns (log P(O), argmax path)."""
    with torch.no_grad():
        log_b = hmm.emission_log_prob(obs.unsqueeze(0))[0]
        log_pi, log_a = hmm.log_start, hmm.log_transition
    steps, k = log_b.shape
    paths = list(itertools.product(range(k), repeat=steps))
    scores = []
    for path in paths:
        s = log_pi[path[0]] + log_b[0, path[0]]
        for t in range(1, steps):
            s = s + log_a[path[t - 1], path[t]] + log_b[t, path[t]]
        scores.append(s)
    stacked = torch.stack(scores)
    return torch.logsumexp(stacked, 0), paths[int(stacked.argmax())]


def test_hmm_forward_and_viterbi_match_enumeration() -> None:
    hmm = _gaussian_hmm(1)
    gen = torch.Generator().manual_seed(3)
    for _ in range(4):
        obs = 1.5 * torch.randn(5, 2, generator=gen, dtype=torch.float64)
        brute_ll, brute_path = _hmm_brute_force(hmm, obs)
        assert torch.allclose(hmm.log_likelihood(obs), brute_ll, atol=1e-10, rtol=0)
        assert tuple(hmm.predict(obs).tolist()) == brute_path
    cat = HiddenMarkovModel(n_states=3, emission="categorical", n_symbols=4, seed=5)
    obs = torch.tensor([0, 3, 1, 1, 2])
    brute_ll, brute_path = _hmm_brute_force(cat, obs)
    assert torch.allclose(cat.log_likelihood(obs), brute_ll, atol=1e-10, rtol=0)
    assert tuple(cat.viterbi(obs)[0].tolist()) == brute_path


def test_hmm_posteriors_and_padding() -> None:
    hmm = _gaussian_hmm(6)
    gen = torch.Generator().manual_seed(1)
    short = torch.randn(3, 2, generator=gen, dtype=torch.float64)
    long = torch.randn(6, 2, generator=gen, dtype=torch.float64)
    padded = torch.full((2, 6, 2), float("nan"), dtype=torch.float64)
    padded[0, :3], padded[1] = short, long
    mask = torch.tensor([[True] * 3 + [False] * 3, [True] * 6])
    ll = hmm.log_likelihood(padded, mask)
    assert torch.allclose(ll[0], hmm.log_likelihood(short)) and torch.allclose(ll[1], hmm.log_likelihood(long))
    paths = hmm.predict(padded, mask)
    assert paths[0, :3].tolist() == hmm.predict(short).tolist() and bool((paths[0, 3:] == -1).all())
    gamma = hmm.predict_proba(padded, mask)
    assert torch.allclose(gamma[1].sum(-1), torch.ones(6, dtype=torch.float64))
    assert torch.all(gamma[0, 3:] == 0)


def test_hmm_baum_welch_recovers_transition_matrix() -> None:
    truth = HiddenMarkovModel(n_states=3, n_features=1)
    true_a = torch.tensor([[0.90, 0.05, 0.05], [0.10, 0.80, 0.10], [0.05, 0.15, 0.80]], dtype=torch.float64)
    truth.set_parameters(
        start_probs=torch.tensor([0.5, 0.3, 0.2], dtype=torch.float64),
        transition=true_a,
        means=torch.tensor([[-3.0], [0.0], [3.0]], dtype=torch.float64),
        variances=torch.full((3, 1), 0.6, dtype=torch.float64),
    )
    obs, states = truth.sample(200, 20, generator=torch.Generator().manual_seed(42))
    best: HiddenMarkovModel | None = None
    for restart in range(3):
        model = HiddenMarkovModel(n_states=3, n_features=1, seed=restart)
        model.fit(obs, n_iter=150, tol=1e-6, init="kmeans", seed=restart)
        assert np.diff(model.history_).min() >= -1e-6, "Baum-Welch must never decrease the likelihood"
        if best is None or model.history_[-1] > best.history_[-1]:
            best = model
    assert best is not None
    cost = (best.means.detach()[:, None, 0] - truth.means.detach()[None, :, 0]).abs().numpy()
    rows, cols = linear_sum_assignment(cost)
    perm = torch.as_tensor(cols[np.argsort(rows)])  # learned state i -> true state perm[i]
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(3)
    learned_a = torch.exp(best.log_transition).detach()[inv][:, inv]
    err = float((learned_a - true_a).abs().max())
    assert err <= 0.06, f"transition max-abs error {err:.4f}"
    acc = float((perm[best.predict(obs)] == states).double().mean())
    assert acc >= 0.9, f"Viterbi state accuracy {acc:.3f}"


def test_hmm_determinism_and_gradients() -> None:
    a = HiddenMarkovModel(n_states=4, n_features=3, seed=123)
    b = HiddenMarkovModel(n_states=4, n_features=3, seed=123)
    x = torch.randn(2, 7, 3, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    assert torch.equal(a(x), b(x)) and a(x).shape == (2, 7, 4)
    a.log_likelihood(x).sum().backward()
    assert a.transition_logits.grad is not None and torch.isfinite(a.transition_logits.grad).all()


# ------------------------------------------------------------------------------------------------------------- CRF
def _crf_brute_force(crf: LinearChainCRF, emissions: torch.Tensor) -> tuple[torch.Tensor, tuple[int, ...]]:
    start, trans, end = crf.constrained_scores()
    steps, k = emissions.shape
    paths = list(itertools.product(range(k), repeat=steps))
    scores = []
    for path in paths:
        s = start[path[0]] + emissions[0, path[0]]
        for t in range(1, steps):
            s = s + trans[path[t - 1], path[t]] + emissions[t, path[t]]
        scores.append(s + end[path[-1]])
    stacked = torch.stack(scores)
    return torch.logsumexp(stacked, 0), paths[int(stacked.argmax())]


@pytest.mark.parametrize("steps", [1, 2, 3, 4])
def test_crf_partition_and_viterbi_match_enumeration(steps: int) -> None:
    torch.manual_seed(steps)
    crf = LinearChainCRF(num_tags=3, init_scale=1.0).double()
    emissions = torch.randn(1, steps, 3, dtype=torch.float64)
    with torch.no_grad():
        brute_z, brute_path = _crf_brute_force(crf, emissions[0])
        assert torch.allclose(crf.log_partition(emissions)[0], brute_z, atol=1e-10)
        assert tuple(crf.decode(emissions)[0].tolist()) == brute_path
        # Probabilities of all labellings sum to one.
        tags = torch.tensor(list(itertools.product(range(3), repeat=steps)))
        ll = crf(emissions.expand(tags.shape[0], -1, -1), tags, reduction="none")
        assert torch.allclose(torch.logsumexp(ll, 0), torch.zeros((), dtype=torch.float64), atol=1e-10)
        marg = crf.marginals(emissions)
        assert torch.allclose(marg.sum(-1), torch.ones(1, steps, dtype=torch.float64))


def test_crf_constraints_and_padding() -> None:
    names = ("O", "B-X", "I-X")
    allowed, allowed_start = bio_transition_constraints(names)
    crf = LinearChainCRF(3, allowed_transitions=allowed, allowed_start=allowed_start).double()
    torch.manual_seed(0)
    emissions = torch.randn(4, 6, 3, dtype=torch.float64)
    emissions[..., 2] += 3.0  # tempt the decoder towards the I-X tag everywhere
    mask = torch.ones(4, 6, dtype=torch.bool)
    mask[1, 4:] = False
    paths = crf.decode(emissions, mask)
    for row, m in zip(paths, mask):
        seq = row[m].tolist()
        assert seq[0] != 2
        assert all(not (b == 2 and a == 0) for a, b in itertools.pairwise(seq)), seq
    assert bool((paths[1, 4:] == -1).all())
    short = crf.decode(emissions[1:2, :4])
    assert paths[1, :4].tolist() == short[0].tolist()
    z_pad = crf.log_partition(emissions, mask)[1]
    assert torch.allclose(z_pad, crf.log_partition(emissions[1:2, :4])[0])


def test_crf_learns_tagging_with_forbidden_transitions() -> None:
    """Tags cycle 0->1->2->3->0 (stay or advance); other transitions are forbidden in the data-generating process."""
    k, steps, n_seq = 4, 12, 160
    rng = np.random.default_rng(0)
    tags = np.zeros((n_seq, steps), dtype=np.int64)
    tags[:, 0] = rng.integers(0, k, n_seq)
    for t in range(1, steps):
        tags[:, t] = (tags[:, t - 1] + (rng.uniform(size=n_seq) < 0.5)) % k
    feats = np.eye(k)[tags] + 0.7 * rng.standard_normal((n_seq, steps, k))
    x = torch.as_tensor(feats, dtype=torch.float32)
    y = torch.as_tensor(tags)
    x_tr, y_tr, x_te, y_te = x[:120], y[:120], x[120:], y[120:]
    torch.manual_seed(0)
    model = CRFTagger(CRFConfig(input_dim=k, num_tags=k, reduction="mean"))
    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    for _ in range(150):
        opt.zero_grad()
        loss = -model(x_tr, y_tr)
        loss.backward()
        opt.step()
    pred = model.decode(x_te)
    crf_acc = float((pred == y_te).float().mean())
    emission_acc = float((model.emissions(x_te).argmax(-1) == y_te).float().mean())
    assert crf_acc >= emission_acc + 0.1, f"CRF {crf_acc:.3f} vs emission-only argmax {emission_acc:.3f}"
    assert crf_acc >= 0.8
    allowed = torch.zeros(k, k, dtype=torch.bool)
    for i in range(k):
        allowed[i, i] = allowed[i, (i + 1) % k] = True
    p = pred.numpy()
    violations = sum(not allowed[a, b] for row in p for a, b in itertools.pairwise(row))
    assert violations == 0, f"{violations} forbidden transitions decoded"
    trans = model.crf.transitions.detach()
    assert float(trans[~allowed].max()) < float(trans[allowed].min())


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


def test_conformal_prefit_and_determinism() -> None:
    rng = np.random.default_rng(5)
    x, y = _hetero(400, rng)
    model = RVMRegressor(gamma=0.5).fit(x[:200], y[:200])
    a = SplitConformalRegressor(model, alpha=0.2, prefit=True).fit(x[200:], y[200:])
    b = SplitConformalRegressor(model, alpha=0.2, prefit=True).fit(x[200:], y[200:])
    assert a.q_hat_ == b.q_hat_
    lo, hi = a.predict_interval(x[:5])
    assert lo.shape == (5,) and np.all(hi - lo == pytest.approx(2 * a.q_hat_))
