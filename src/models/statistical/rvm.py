"""
Relevance Vector Machine for regression and binary classification.

From "Sparse Bayesian Learning and the Relevance Vector Machine" (JMLR 1:211-244, 2001, DOI 10.1162/15324430152748236):
a linear model ``y(x) = sum_i w_i K(x, x_i) + w_0`` over a kernel basis centred on the training points, with an
independent zero-mean Gaussian prior on every weight whose precision ``alpha_i`` is a hyperparameter (ARD).

- Regression (Section 2): for fixed ``alpha, beta`` the weight posterior is Gaussian with
  ``Sigma = (beta Phi^T Phi + A)^{-1}`` and ``mu = beta Sigma Phi^T t`` (eqs. 12-13). Type-II maximum likelihood
  re-estimates ``gamma_i = 1 - alpha_i Sigma_ii``, ``alpha_i <- gamma_i / mu_i^2`` and
  ``beta^{-1} <- ||t - Phi mu||^2 / (N - sum_i gamma_i)`` (eqs. 16-18). Most ``alpha_i`` diverge; their basis
  functions are pruned and the survivors are the *relevance vectors*. Predictions are Gaussian with mean
  ``mu^T phi(x)`` and variance ``beta^{-1} + phi(x)^T Sigma phi(x)`` (eqs. 21-22).
- Classification (Section 3): Bernoulli likelihood with a logistic link. For fixed ``alpha`` the weight posterior is
  replaced by its Laplace approximation: the mode ``w_MP`` comes from iteratively-reweighted least squares and
  ``Sigma = (Phi^T B Phi + A)^{-1}`` with ``B = diag(y_n (1 - y_n))`` (eqs. 25-27); ``alpha`` is then updated with
  eq. 16 using ``mu = w_MP``.

Implemented with numpy in float64.

Stopping rule: besides the change in ``log alpha`` over retained bases, the loop also stops when the posterior mean
weights change by less than ``tol`` relative to their largest magnitude. This second test is an addition to the
reference: the precisions of bases that are about to be pruned keep growing geometrically, so a ``log alpha``-only
test rarely triggers before ``max_iter`` even after the fitted function has stopped changing.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import expit
from scipy.stats import norm

from ...exceptions import ConfigurationError, DataError, TrainingError
from ...utils.registry import register_model

__all__ = ["RVMClassifier", "RVMConfig", "RVMRegressor", "rvm_kernel"]

KernelFn = Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]]


def rvm_kernel(name: Literal["rbf", "linear", "poly"], gamma: float = 1.0, degree: int = 3) -> KernelFn:
    """Kernel function by name.

    Args:
        name: ``"rbf"`` (``exp(-gamma |x - x'|^2)``), ``"linear"`` or ``"poly"`` (``(1 + x.x')^degree``).
        gamma: RBF inverse squared width.
        degree: Polynomial degree.

    Returns:
        Callable ``k(X1 (N1, D), X2 (N2, D)) -> (N1, N2)``.

    Raises:
        ConfigurationError: For an unknown name.
    """
    if name == "rbf":

        def rbf(a: NDArray[np.float64], b: NDArray[np.float64]) -> NDArray[np.float64]:
            d = (a * a).sum(-1)[:, None] - 2.0 * a @ b.T + (b * b).sum(-1)[None, :]
            return np.exp(-gamma * np.maximum(d, 0.0))

        return rbf
    if name == "linear":
        return lambda a, b: a @ b.T
    if name == "poly":
        return lambda a, b: (1.0 + a @ b.T) ** degree
    raise ConfigurationError(f"unknown kernel {name!r}; choose rbf, linear or poly")


@dataclass
class RVMConfig:
    """RVM hyperparameters.

    Attributes:
        kernel: Kernel name.
        gamma: RBF inverse squared width.
        degree: Polynomial degree.
        bias: Include a constant basis function.
        max_iter: Maximum re-estimation cycles.
        tol: Stop when ``max |log alpha_new - log alpha_old|`` over retained bases falls below this, or when the
            posterior mean weights change by less than ``tol`` relative to their largest magnitude (precisions of
            irrelevant bases keep growing geometrically long after the fit itself has converged).
        alpha_threshold: Prune basis functions whose precision exceeds this.
    """

    kernel: Literal["rbf", "linear", "poly"] = "rbf"
    gamma: float = 1.0
    degree: int = 3
    bias: bool = True
    max_iter: int = 1000
    tol: float = 1e-3
    alpha_threshold: float = 1e9


def _arr2d(x: ArrayLike | Any) -> NDArray[np.float64]:
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    a = np.asarray(x, dtype=np.float64)
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2:
        raise DataError(f"inputs must be (N, D) or (N,), got shape {a.shape}")
    return a


def _arr1d(y: ArrayLike | Any) -> NDArray[Any]:
    if hasattr(y, "detach"):
        y = y.detach().cpu().numpy()
    return np.asarray(y).reshape(-1)


class _RVMBase:
    """Shared basis construction, pruning and bookkeeping."""

    def __init__(
        self,
        kernel: Literal["rbf", "linear", "poly"] | KernelFn = "rbf",
        gamma: float = 1.0,
        degree: int = 3,
        bias: bool = True,
        max_iter: int = 1000,
        tol: float = 1e-3,
        alpha_threshold: float = 1e9,
    ) -> None:
        """Initialize the RVM.

        Args:
            kernel: Kernel name (see :func:`rvm_kernel`) or a callable ``k(X1, X2)``.
            gamma: RBF inverse squared width.
            degree: Polynomial degree.
            bias: Include a constant basis function ``phi_0 = 1``.
            max_iter: Maximum re-estimation cycles.
            tol: Convergence tolerance on ``log alpha`` and on the relative change of the weights.
            alpha_threshold: Pruning threshold on ``alpha``.
        """
        self.kernel_fn: KernelFn = kernel if callable(kernel) else rvm_kernel(kernel, gamma, degree)
        self.bias = bias
        self.max_iter = max_iter
        self.tol = tol
        self.alpha_threshold = alpha_threshold

    @classmethod
    def from_config(cls, config: RVMConfig) -> Any:
        """Build from an :class:`RVMConfig`."""
        return cls(
            kernel=config.kernel,
            gamma=config.gamma,
            degree=config.degree,
            bias=config.bias,
            max_iter=config.max_iter,
            tol=config.tol,
            alpha_threshold=config.alpha_threshold,
        )

    def _design(self, x: NDArray[np.float64], centres: NDArray[np.float64]) -> NDArray[np.float64]:
        phi = self.kernel_fn(x, centres)
        if self.bias:
            phi = np.concatenate([np.ones((x.shape[0], 1)), phi], axis=1)
        return phi

    def _finish(self, x: NDArray[np.float64], keep: NDArray[np.intp], alpha: NDArray[np.float64]) -> None:
        """Record retained bases; ``keep`` indexes columns of the full design (0 = bias when present)."""
        offset = 1 if self.bias else 0
        self.active_ = keep
        self.alpha_ = alpha
        self.has_bias_ = bool(self.bias and keep.size and keep[0] == 0)
        rv = keep[keep >= offset] - offset
        self.relevance_indices_ = rv
        self.relevance_vectors_ = x[rv]

    @property
    def n_relevance_vectors(self) -> int:
        """Number of retained kernel basis functions (the bias is not counted)."""
        return int(self.relevance_indices_.shape[0])

    def _active_design(self, x: ArrayLike | Any) -> NDArray[np.float64]:
        if not hasattr(self, "active_"):
            raise TrainingError("call fit() before predicting")
        xs = _arr2d(x)
        cols = [self.kernel_fn(xs, self.relevance_vectors_)] if self.n_relevance_vectors else []
        if self.has_bias_:
            cols.insert(0, np.ones((xs.shape[0], 1)))
        return np.concatenate(cols, axis=1) if cols else np.zeros((xs.shape[0], 0))


def _posterior(
    phi: NDArray[np.float64], weights: NDArray[np.float64], alpha: NDArray[np.float64], rhs: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """``Sigma = (Phi^T diag(weights) Phi + diag(alpha))^{-1}`` and ``Sigma @ rhs`` via Cholesky."""
    h = (phi * weights[:, None]).T @ phi + np.diag(alpha)
    try:
        chol = np.linalg.cholesky(h)
    except np.linalg.LinAlgError:
        chol = np.linalg.cholesky(h + 1e-10 * np.trace(h) / h.shape[0] * np.eye(h.shape[0]))
    inv_chol = np.linalg.solve(chol, np.eye(h.shape[0]))
    sigma = inv_chol.T @ inv_chol
    return sigma, sigma @ rhs


def _weights_converged(
    prev: NDArray[np.float64], keep: NDArray[np.intp], mu: NDArray[np.float64], tol: float
) -> tuple[NDArray[np.float64], bool]:
    """Scatter ``mu`` into a full-length vector and test ``max |mu - mu_prev| < tol * max |mu|``."""
    full = np.zeros_like(prev)
    full[keep] = mu
    change = np.max(np.abs(full - prev))  # NaN on the first iteration -> not converged
    return full, bool(change < tol * max(float(np.max(np.abs(mu))), 1e-12))


@register_model("rvm_regressor")
class RVMRegressor(_RVMBase):
    """Sparse Bayesian kernel regression (JMLR 1, 2001, Section 2)."""

    def fit(self, x: ArrayLike | Any, y: ArrayLike | Any) -> RVMRegressor:
        """Run type-II maximum-likelihood re-estimation of ``alpha`` and ``beta``.

        Args:
            x: Training inputs (N, D) or (N,).
            y: Targets (N,).

        Returns:
            ``self`` with ``mu_``, ``sigma_``, ``alpha_``, ``beta_``, ``relevance_vectors_`` and ``n_iter_``.

        Raises:
            DataError: If shapes disagree.
        """
        xs, t = _arr2d(x), _arr1d(y).astype(np.float64)
        n = xs.shape[0]
        if t.shape[0] != n:
            raise DataError(f"x has {n} rows but y has {t.shape[0]}")
        phi_full = self._design(xs, xs)
        m = phi_full.shape[1]
        keep = np.arange(m)
        alpha = np.full(m, 1.0 / max(n, 1) ** 2)
        var_t = float(np.var(t))
        beta = 1.0 / max(0.1 * var_t, 1e-12)
        mu = np.zeros(m)
        sigma = np.zeros((m, m))
        self.n_iter_ = 0
        prev = np.full(m, np.nan)
        for it in range(1, self.max_iter + 1):
            phi = phi_full[:, keep]
            sigma, mu = _posterior(phi, np.full(n, beta), alpha, beta * phi.T @ t)
            prev, done = _weights_converged(prev, keep, mu, self.tol)
            if done:
                break
            gamma = 1.0 - alpha * np.diag(sigma)
            new_alpha = gamma / np.maximum(mu * mu, 1e-300)
            resid = t - phi @ mu
            beta = max(n - float(gamma.sum()), 1e-12) / max(float(resid @ resid), 1e-300)
            retained = new_alpha < self.alpha_threshold
            delta = np.max(np.abs(np.log(new_alpha[retained]) - np.log(alpha[retained]))) if retained.any() else 0.0
            self.n_iter_ = it
            if not retained.any():
                raise TrainingError("every basis function was pruned; try a wider kernel")
            alpha, keep = new_alpha[retained], keep[retained]
            if retained.all() and delta < self.tol:
                break
        phi = phi_full[:, keep]
        sigma, mu = _posterior(phi, np.full(n, beta), alpha, beta * phi.T @ t)
        self.mu_, self.sigma_, self.beta_ = mu, sigma, beta
        self._finish(xs, keep, alpha)
        return self

    def predict_dist(self, x: ArrayLike | Any) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Predictive mean and variance ``beta^{-1} + phi^T Sigma phi`` (eqs. 21-22)."""
        phi = self._active_design(x)
        mean = phi @ self.mu_
        var = 1.0 / self.beta_ + np.einsum("ij,jk,ik->i", phi, self.sigma_, phi)
        return mean, var

    def predict(self, x: ArrayLike | Any) -> NDArray[np.float64]:
        """Predictive mean."""
        return self.predict_dist(x)[0]

    def predict_interval(
        self, x: ArrayLike | Any, alpha: float = 0.05
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Central ``1 - alpha`` Gaussian predictive interval."""
        mean, var = self.predict_dist(x)
        half = norm.ppf(1.0 - alpha / 2.0) * np.sqrt(var)
        return mean - half, mean + half


@register_model("rvm_classifier")
class RVMClassifier(_RVMBase):
    """Sparse Bayesian binary classification with a logistic link and Laplace approximation (Section 3)."""

    def __init__(self, *args: Any, irls_max_iter: int = 50, irls_tol: float = 1e-8, **kwargs: Any) -> None:
        """Initialize the classifier.

        Args:
            *args: See :class:`_RVMBase`.
            irls_max_iter: Newton/IRLS iterations for the posterior mode per re-estimation cycle.
            irls_tol: IRLS convergence tolerance on the weights.
            **kwargs: See :class:`_RVMBase`.
        """
        super().__init__(*args, **kwargs)
        self.irls_max_iter = irls_max_iter
        self.irls_tol = irls_tol

    def _mode(
        self, phi: NDArray[np.float64], t: NDArray[np.float64], alpha: NDArray[np.float64], w: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """IRLS for ``w_MP`` (eq. 25) with step halving; returns ``(w_MP, Sigma)`` (eq. 26)."""

        def objective(v: NDArray[np.float64]) -> float:
            a = phi @ v
            return float(np.sum(t * a - np.logaddexp(0.0, a)) - 0.5 * np.sum(alpha * v * v))

        current = objective(w)
        for _ in range(self.irls_max_iter):
            y = expit(phi @ w)
            b = y * (1.0 - y)
            sigma, step = _posterior(phi, b, alpha, phi.T @ (t - y) - alpha * w)
            scale = 1.0
            while scale > 1e-8:
                cand = w + scale * step
                value = objective(cand)
                if value >= current - 1e-12:
                    break
                scale *= 0.5
            w, current = cand, value
            if np.max(np.abs(scale * step)) < self.irls_tol:
                break
        y = expit(phi @ w)
        sigma, _ = _posterior(phi, y * (1.0 - y), alpha, np.zeros_like(w))
        return w, sigma

    def fit(self, x: ArrayLike | Any, y: ArrayLike | Any) -> RVMClassifier:
        """Alternate the Laplace approximation with the ``alpha`` update (eq. 16).

        Args:
            x: Training inputs (N, D) or (N,).
            y: Binary labels (N,).

        Returns:
            ``self``.

        Raises:
            DataError: If ``y`` does not contain exactly two classes or shapes disagree.
        """
        xs, labels = _arr2d(x), _arr1d(y)
        n = xs.shape[0]
        if labels.shape[0] != n:
            raise DataError(f"x has {n} rows but y has {labels.shape[0]}")
        self.classes_ = np.unique(labels)
        if self.classes_.shape[0] != 2:
            raise DataError(f"binary classification needs exactly two classes, got {self.classes_.tolist()}")
        t = (labels == self.classes_[1]).astype(np.float64)
        phi_full = self._design(xs, xs)
        m = phi_full.shape[1]
        keep = np.arange(m)
        alpha = np.full(m, 1.0 / max(n, 1) ** 2)
        w = np.zeros(m)
        self.n_iter_ = 0
        prev = np.full(m, np.nan)
        for it in range(1, self.max_iter + 1):
            phi = phi_full[:, keep]
            w, sigma = self._mode(phi, t, alpha, w)
            prev, done = _weights_converged(prev, keep, w, self.tol)
            if done:
                break
            gamma = 1.0 - alpha * np.diag(sigma)
            new_alpha = np.maximum(gamma, 1e-12) / np.maximum(w * w, 1e-300)
            retained = new_alpha < self.alpha_threshold
            self.n_iter_ = it
            if not retained.any():
                raise TrainingError("every basis function was pruned; try a wider kernel")
            delta = float(np.max(np.abs(np.log(new_alpha[retained]) - np.log(alpha[retained]))))
            alpha, keep, w = new_alpha[retained], keep[retained], w[retained]
            if retained.all() and delta < self.tol:
                break
        w, sigma = self._mode(phi_full[:, keep], t, alpha, w)
        self.mu_, self.sigma_ = w, sigma
        self._finish(xs, keep, alpha)
        return self

    def decision_function(self, x: ArrayLike | Any) -> NDArray[np.float64]:
        """Latent score ``phi(x)^T w_MP``."""
        return self._active_design(x) @ self.mu_

    def predict_proba(self, x: ArrayLike | Any) -> NDArray[np.float64]:
        """Class probabilities ``[1 - sigma(a), sigma(a)]``, shape (M, 2)."""
        p1 = expit(self.decision_function(x))
        return np.stack([1.0 - p1, p1], axis=-1)

    def predict(self, x: ArrayLike | Any) -> NDArray[Any]:
        """Class labels in the original label values."""
        return self.classes_[(self.decision_function(x) > 0.0).astype(int)]
