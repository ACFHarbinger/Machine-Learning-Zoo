"""
Exact Gaussian-process regression and Laplace-approximate binary Gaussian-process classification.

Follows "Gaussian Processes for Machine Learning" (MIT Press, 2006, ISBN 0-262-18253-X):

- Regression (Chapter 2): Algorithm 2.1 (Cholesky-based predictive mean/variance and log marginal likelihood,
  eq. 2.30). Hyperparameters (length-scales, signal and noise variance) are fitted by maximising the log marginal
  likelihood (Chapter 5, eq. 5.8) with L-BFGS on unconstrained (softplus) parameters; gradients come from autograd.
- Kernels (Chapter 4): squared exponential (eq. 4.9) and Matern nu in {1/2, 3/2, 5/2} (eqs. 4.14, 4.16, 4.17), with
  an optional per-dimension (ARD) length-scale.
- Classification (Chapter 3): logistic likelihood, Algorithm 3.1 (Newton mode-finding with the numerically stable
  ``B = I + W^1/2 K W^1/2`` formulation) and Algorithm 3.2 (predictive mean/variance of the latent function and the
  averaged predictive probability, here integrated with Gauss-Hermite quadrature). The approximate log marginal
  likelihood (eq. 3.32) is maximised as in Section 5.5.1: at the mode, one extra Newton step taken with the kernel
  attached to the autograd graph has exactly the implicit derivative ``d f_hat / d theta`` of eq. 5.24, so autograd
  of eq. 3.32 through that step yields the full gradient of Algorithm 5.1.

Estimators accept numpy arrays or tensors and return numpy arrays, like the helper clustering classes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch
from numpy.typing import ArrayLike, NDArray
from scipy.stats import norm
from torch import nn

from ...exceptions import ConfigurationError, DataError, TrainingError
from ...utils.registry import register_model
from ._linalg import inv_softplus, positive, safe_cholesky

__all__ = [
    "GaussianProcessClassifier",
    "GaussianProcessConfig",
    "GaussianProcessRegressor",
    "MaternKernel",
    "RBFKernel",
    "StationaryKernel",
    "make_kernel",
]

_LOG_2PI = math.log(2.0 * math.pi)
KernelName = Literal["rbf", "matern12", "matern32", "matern52"]


# ---------------------------------------------------------------------------------------------------------- kernels
class StationaryKernel(nn.Module):
    """Base of stationary kernels ``k(x, x') = s^2 g(r)`` with ``r`` the length-scale-weighted distance."""

    def __init__(
        self,
        input_dim: int = 1,
        lengthscale: float = 1.0,
        outputscale: float = 1.0,
        ard: bool = False,
        dtype: torch.dtype = torch.float64,
    ) -> None:
        """Initialize the kernel.

        Args:
            input_dim: Input dimension (needed for ARD length-scales).
            lengthscale: Initial length-scale ``ell``.
            outputscale: Initial signal variance ``s^2``.
            ard: One length-scale per input dimension (automatic relevance determination).
            dtype: Parameter dtype.

        Raises:
            ConfigurationError: If a scale is not positive.
        """
        super().__init__()
        if lengthscale <= 0 or outputscale <= 0:
            raise ConfigurationError("lengthscale and outputscale must be positive")
        n_ls = input_dim if ard else 1
        self.raw_lengthscale = nn.Parameter(inv_softplus(torch.full((n_ls,), float(lengthscale), dtype=dtype)))
        self.raw_outputscale = nn.Parameter(inv_softplus(torch.tensor(float(outputscale), dtype=dtype)))

    @property
    def lengthscale(self) -> torch.Tensor:
        """Length-scale(s) ``ell``."""
        return positive(self.raw_lengthscale)

    @property
    def outputscale(self) -> torch.Tensor:
        """Signal variance ``s^2``."""
        return positive(self.raw_outputscale)

    def sq_dist(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        """Squared scaled distances ``|(x1 - x2) / ell|^2``, shape (N1, N2)."""
        a, b = x1 / self.lengthscale, x2 / self.lengthscale
        d = (a * a).sum(-1, keepdim=True) - 2.0 * a @ b.T + (b * b).sum(-1)
        return d.clamp_min(0.0)

    def profile(self, sq_dist: torch.Tensor) -> torch.Tensor:
        """Correlation ``g`` as a function of the squared distance (implemented by subclasses)."""
        raise NotImplementedError

    def forward(self, x1: torch.Tensor, x2: torch.Tensor | None = None) -> torch.Tensor:
        """Gram matrix ``K(x1, x2)``, shape (N1, N2)."""
        return self.outputscale * self.profile(self.sq_dist(x1, x1 if x2 is None else x2))

    def diag(self, x: torch.Tensor) -> torch.Tensor:
        """Diagonal ``k(x_i, x_i) = s^2``, shape (N,)."""
        return self.outputscale.expand(x.shape[0]).clone()


class RBFKernel(StationaryKernel):
    """Squared-exponential kernel ``s^2 exp(-r^2 / 2)`` (eq. 4.9)."""

    def profile(self, sq_dist: torch.Tensor) -> torch.Tensor:
        """Correlation as a function of the squared distance."""
        return torch.exp(-0.5 * sq_dist)


class MaternKernel(StationaryKernel):
    """Matern kernel with half-integer smoothness ``nu`` in {1/2, 3/2, 5/2} (eqs. 4.14-4.17)."""

    def __init__(self, nu: float = 2.5, **kwargs: Any) -> None:
        """Initialize the kernel.

        Args:
            nu: Smoothness, one of 0.5, 1.5, 2.5.
            **kwargs: Forwarded to :class:`StationaryKernel`.

        Raises:
            ConfigurationError: For an unsupported ``nu``.
        """
        if nu not in (0.5, 1.5, 2.5):
            raise ConfigurationError(f"nu must be 0.5, 1.5 or 2.5, got {nu}")
        super().__init__(**kwargs)
        self.nu = nu

    def profile(self, sq_dist: torch.Tensor) -> torch.Tensor:
        """Correlation as a function of the squared distance."""
        # The clamp keeps the gradient of sqrt finite on the diagonal (where the profile is flat anyway).
        r = torch.sqrt(sq_dist.clamp_min(1e-30))
        if self.nu == 0.5:
            return torch.exp(-r)
        if self.nu == 1.5:
            s = math.sqrt(3.0) * r
            return (1.0 + s) * torch.exp(-s)
        s = math.sqrt(5.0) * r
        return (1.0 + s + s * s / 3.0) * torch.exp(-s)


def make_kernel(
    name: KernelName,
    input_dim: int,
    lengthscale: float = 1.0,
    outputscale: float = 1.0,
    ard: bool = False,
    dtype: torch.dtype = torch.float64,
) -> StationaryKernel:
    """Build a kernel by name.

    Args:
        name: ``"rbf"``, ``"matern12"``, ``"matern32"`` or ``"matern52"``.
        input_dim: Input dimension.
        lengthscale: Initial length-scale.
        outputscale: Initial signal variance.
        ard: Per-dimension length-scales.
        dtype: Parameter dtype.

    Returns:
        The kernel module.

    Raises:
        ConfigurationError: For an unknown name.
    """
    kwargs: dict[str, Any] = {
        "input_dim": input_dim,
        "lengthscale": lengthscale,
        "outputscale": outputscale,
        "ard": ard,
        "dtype": dtype,
    }
    if name == "rbf":
        return RBFKernel(**kwargs)
    nus = {"matern12": 0.5, "matern32": 1.5, "matern52": 2.5}
    if name in nus:
        return MaternKernel(nu=nus[name], **kwargs)
    raise ConfigurationError(f"unknown kernel {name!r}; choose rbf, matern12, matern32 or matern52")


@dataclass
class GaussianProcessConfig:
    """Hyperparameters shared by the GP estimators.

    Attributes:
        kernel: Kernel name.
        lengthscale: Initial length-scale.
        outputscale: Initial signal variance.
        noise: Initial noise variance (regression only).
        ard: Per-dimension length-scales.
        optimize: Fit hyperparameters by maximising the (approximate) log marginal likelihood.
        max_iter: L-BFGS iterations for hyperparameter fitting.
        normalize_y: Standardise regression targets before fitting (regression only).
        min_noise: Lower bound on the noise variance (regression only).
    """

    kernel: KernelName = "rbf"
    lengthscale: float = 1.0
    outputscale: float = 1.0
    noise: float = 0.1
    ard: bool = False
    optimize: bool = True
    max_iter: int = 100
    normalize_y: bool = True
    min_noise: float = 1e-6


def _as_2d(x: ArrayLike | torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    t = x.detach() if isinstance(x, torch.Tensor) else torch.as_tensor(np.asarray(x))
    t = t.to(dtype)
    if t.dim() == 1:
        t = t.unsqueeze(-1)
    if t.dim() != 2:
        raise DataError(f"inputs must be (N, D) or (N,), got shape {tuple(t.shape)}")
    return t


def _as_1d(y: ArrayLike | torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    t = y.detach() if isinstance(y, torch.Tensor) else torch.as_tensor(np.asarray(y))
    return t.to(dtype).reshape(-1)


def _lbfgs(params: list[nn.Parameter], objective: Any, max_iter: int) -> None:
    """Minimise ``objective()`` over ``params`` with strong-Wolfe L-BFGS, keeping the best finite iterate."""
    opt = torch.optim.LBFGS(params, lr=1.0, max_iter=max_iter, line_search_fn="strong_wolfe")
    best = [float("inf")]
    best_state = [[p.detach().clone() for p in params]]

    def closure() -> torch.Tensor:
        opt.zero_grad()
        loss = objective()
        value = float(loss.detach())
        if math.isfinite(value) and value < best[0]:
            best[0] = value
            best_state[0] = [p.detach().clone() for p in params]
        loss.backward()
        return loss

    try:
        opt.step(closure)
    except DataError:
        pass  # A trial step made the Gram matrix indefinite; fall back to the best iterate seen.
    with torch.no_grad():
        for p, v in zip(params, best_state[0]):
            p.copy_(v)
    if not math.isfinite(best[0]):
        raise TrainingError("hyperparameter optimisation never produced a finite objective")


# --------------------------------------------------------------------------------------------------------- regressor
@register_model("gp_regressor")
class GaussianProcessRegressor(nn.Module):
    """
    Exact GP regression with Gaussian noise (GPML 2006, Algorithm 2.1).

    Example::

        gp = GaussianProcessRegressor(kernel="matern52").fit(x_train, y_train)
        mean, var = gp.predict_dist(x_test)          # predictive mean/variance of y (noise included)
        lower, upper = gp.predict_interval(x_test, alpha=0.05)
    """

    def __init__(
        self,
        kernel: KernelName | StationaryKernel = "rbf",
        lengthscale: float = 1.0,
        outputscale: float = 1.0,
        noise: float = 0.1,
        ard: bool = False,
        optimize: bool = True,
        max_iter: int = 100,
        normalize_y: bool = True,
        min_noise: float = 1e-6,
        dtype: torch.dtype = torch.float64,
    ) -> None:
        """Initialize the regressor (see :class:`GaussianProcessConfig` for the arguments).

        Args:
            kernel: Kernel name or a ready-made kernel module (its ``input_dim`` must match the data).
            lengthscale: Initial length-scale.
            outputscale: Initial signal variance.
            noise: Initial noise variance ``sigma_n^2``.
            ard: Per-dimension length-scales.
            optimize: Maximise the log marginal likelihood in :meth:`fit`.
            max_iter: L-BFGS iterations.
            normalize_y: Standardise targets (the likelihood is then reported for standardised targets).
            min_noise: Lower bound on the noise variance.
            dtype: Computation dtype (float64 recommended).

        Raises:
            ConfigurationError: If ``noise`` is not above ``min_noise``.
        """
        super().__init__()
        if noise <= min_noise:
            raise ConfigurationError(f"noise ({noise}) must exceed min_noise ({min_noise})")
        self.kernel_spec = kernel
        self.kernel: StationaryKernel | None = kernel if isinstance(kernel, StationaryKernel) else None
        self.init = {"lengthscale": lengthscale, "outputscale": outputscale, "ard": ard}
        self.raw_noise = nn.Parameter(inv_softplus(torch.tensor(noise - min_noise, dtype=dtype)))
        self.optimize = optimize
        self.max_iter = max_iter
        self.normalize_y = normalize_y
        self.min_noise = min_noise
        self.dtype = dtype
        self.lml_history_: list[float] = []

    @classmethod
    def from_config(cls, config: GaussianProcessConfig, **kwargs: Any) -> GaussianProcessRegressor:
        """Build from a :class:`GaussianProcessConfig`."""
        return cls(
            kernel=config.kernel,
            lengthscale=config.lengthscale,
            outputscale=config.outputscale,
            noise=config.noise,
            ard=config.ard,
            optimize=config.optimize,
            max_iter=config.max_iter,
            normalize_y=config.normalize_y,
            min_noise=config.min_noise,
            **kwargs,
        )

    @property
    def noise(self) -> torch.Tensor:
        """Noise variance ``sigma_n^2`` (in standardised units when ``normalize_y``)."""
        return positive(self.raw_noise, self.min_noise)

    def _check_fitted(self) -> None:
        if not hasattr(self, "x_train_"):
            raise TrainingError("call fit() before predicting")

    def _lml(self, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Log marginal likelihood (eq. 2.30) with the Cholesky factor and ``alpha = K_y^{-1} y``."""
        assert self.kernel is not None
        n = x.shape[0]
        k = self.kernel(x) + self.noise * torch.eye(n, dtype=x.dtype)
        chol = safe_cholesky(k)
        alpha = torch.cholesky_solve(y.unsqueeze(-1), chol).squeeze(-1)
        lml = -0.5 * (y * alpha).sum() - torch.log(chol.diagonal()).sum() - 0.5 * n * _LOG_2PI
        return lml, chol, alpha

    def log_marginal_likelihood(self) -> float:
        """Log marginal likelihood ``log p(y | X, theta)`` of the training data at the current hyperparameters."""
        self._check_fitted()
        with torch.no_grad():
            return float(self._lml(self.x_train_, self.y_train_)[0])

    def fit(self, x: ArrayLike | torch.Tensor, y: ArrayLike | torch.Tensor) -> GaussianProcessRegressor:
        """Fit hyperparameters (optional) and cache ``L`` and ``alpha`` of Algorithm 2.1.

        Args:
            x: Training inputs (N, D) or (N,).
            y: Training targets (N,).

        Returns:
            ``self``. ``lml_history_`` holds the log marginal likelihood before and after optimisation.

        Raises:
            DataError: If shapes disagree.
        """
        xt, yt = _as_2d(x, self.dtype), _as_1d(y, self.dtype)
        if xt.shape[0] != yt.shape[0]:
            raise DataError(f"x has {xt.shape[0]} rows but y has {yt.shape[0]}")
        if self.kernel is None:
            self.kernel = make_kernel(self.kernel_spec, xt.shape[1], dtype=self.dtype, **self.init)  # type: ignore[arg-type]
        self.y_mean_ = float(yt.mean()) if self.normalize_y else 0.0
        self.y_std_ = float(yt.std()) if self.normalize_y and float(yt.std()) > 0 else 1.0
        self.x_train_ = xt
        self.y_train_ = (yt - self.y_mean_) / self.y_std_
        self.lml_history_ = [self.log_marginal_likelihood()]
        if self.optimize:
            _lbfgs(list(self.parameters()), lambda: -self._lml(self.x_train_, self.y_train_)[0], self.max_iter)
            self.lml_history_.append(self.log_marginal_likelihood())
        with torch.no_grad():
            _, self.chol_, self.alpha_ = self._lml(self.x_train_, self.y_train_)
        return self

    @torch.no_grad()
    def predict_dist(
        self, x: ArrayLike | torch.Tensor, include_noise: bool = True
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Predictive mean and variance (eqs. 2.25-2.26).

        Args:
            x: Test inputs (M, D) or (M,).
            include_noise: Variance of the noisy target ``y*`` (True) or of the latent ``f*`` (False).

        Returns:
            Tuple ``(mean (M,), variance (M,))`` in the original target units.
        """
        self._check_fitted()
        assert self.kernel is not None
        xs = _as_2d(x, self.dtype)
        k_star = self.kernel(self.x_train_, xs)  # (N, M)
        mean = k_star.T @ self.alpha_
        v = torch.linalg.solve_triangular(self.chol_, k_star, upper=False)
        var = (self.kernel.diag(xs) - (v * v).sum(0)).clamp_min(0.0)
        if include_noise:
            var = var + self.noise
        mean = mean * self.y_std_ + self.y_mean_
        var = var * self.y_std_**2
        return mean.numpy(), var.numpy()

    def predict(self, x: ArrayLike | torch.Tensor) -> NDArray[np.float64]:
        """Predictive mean (M,)."""
        return self.predict_dist(x)[0]

    def predict_interval(
        self, x: ArrayLike | torch.Tensor, alpha: float = 0.05
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Central ``1 - alpha`` Gaussian predictive interval for the noisy target.

        Args:
            x: Test inputs.
            alpha: Miscoverage level.

        Returns:
            Tuple ``(lower, upper)``.
        """
        mean, var = self.predict_dist(x, include_noise=True)
        half = norm.ppf(1.0 - alpha / 2.0) * np.sqrt(var)
        return mean - half, mean + half

    @torch.no_grad()
    def sample_posterior(
        self, x: ArrayLike | torch.Tensor, n_samples: int = 1, seed: int | None = None
    ) -> NDArray[np.float64]:
        """Joint posterior samples of the latent function at ``x`` (eq. 2.24), shape (n_samples, M)."""
        self._check_fitted()
        assert self.kernel is not None
        xs = _as_2d(x, self.dtype)
        k_star = self.kernel(self.x_train_, xs)
        mean = k_star.T @ self.alpha_
        v = torch.linalg.solve_triangular(self.chol_, k_star, upper=False)
        cov = self.kernel(xs) - v.T @ v
        chol = safe_cholesky(0.5 * (cov + cov.T), jitter=1e-10)
        gen = torch.Generator().manual_seed(seed) if seed is not None else None
        z = torch.randn(n_samples, xs.shape[0], generator=gen, dtype=self.dtype)
        return ((mean + z @ chol.T) * self.y_std_ + self.y_mean_).numpy()


# -------------------------------------------------------------------------------------------------------- classifier
@register_model("gp_classifier")
class GaussianProcessClassifier(nn.Module):
    """
    Binary GP classification with a logistic likelihood and the Laplace approximation (GPML 2006, Chapter 3).

    Labels may be any two values; ``classes_`` records them in sorted order (the second is the positive class).
    """

    def __init__(
        self,
        kernel: KernelName | StationaryKernel = "rbf",
        lengthscale: float = 1.0,
        outputscale: float = 1.0,
        ard: bool = False,
        optimize: bool = True,
        max_iter: int = 50,
        newton_tol: float = 1e-8,
        newton_max_iter: int = 100,
        n_quadrature: int = 32,
        dtype: torch.dtype = torch.float64,
    ) -> None:
        """Initialize the classifier.

        Args:
            kernel: Kernel name or kernel module.
            lengthscale: Initial length-scale.
            outputscale: Initial signal variance.
            ard: Per-dimension length-scales.
            optimize: Maximise the Laplace-approximate log marginal likelihood (eq. 3.32) in :meth:`fit`.
            max_iter: L-BFGS iterations.
            newton_tol: Stop Algorithm 3.1 when the objective improves by less than this.
            newton_max_iter: Maximum Newton iterations.
            n_quadrature: Gauss-Hermite nodes for the averaged predictive probability (eq. 3.25).
            dtype: Computation dtype.
        """
        super().__init__()
        self.kernel_spec = kernel
        self.kernel: StationaryKernel | None = kernel if isinstance(kernel, StationaryKernel) else None
        self.init = {"lengthscale": lengthscale, "outputscale": outputscale, "ard": ard}
        self.optimize = optimize
        self.max_iter = max_iter
        self.newton_tol = newton_tol
        self.newton_max_iter = newton_max_iter
        self.dtype = dtype
        nodes, weights = np.polynomial.hermite.hermgauss(n_quadrature)
        self._gh_nodes = torch.as_tensor(nodes, dtype=dtype)
        self._gh_weights = torch.as_tensor(weights / math.sqrt(math.pi), dtype=dtype)
        self.lml_history_: list[float] = []

    @staticmethod
    def _log_lik(t: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
        """``sum_i log sigma(y_i f_i)`` for ``y = 2 t - 1`` (eq. 3.15)."""
        return torch.nn.functional.logsigmoid((2.0 * t - 1.0) * f).sum()

    def _newton_objective(self, t: torch.Tensor, a: torch.Tensor, f: torch.Tensor) -> float:
        """``Psi(f) = -a^T f / 2 + log p(t | f)`` with ``f = K a`` (Algorithm 3.1, line 7)."""
        return float(-0.5 * (a * f).sum() + self._log_lik(t, f))

    def _find_mode(self, k: torch.Tensor, t: torch.Tensor, f0: torch.Tensor | None) -> torch.Tensor:
        """Algorithm 3.1: Newton iterations for the posterior mode ``f_hat`` (no autograd)."""
        n = k.shape[0]
        eye = torch.eye(n, dtype=k.dtype)
        f = torch.zeros(n, dtype=k.dtype) if f0 is None else f0.clone()
        prev = -float("inf")
        a_prev = torch.zeros(n, dtype=k.dtype)  # Only read after the first accepted step, when f = K a_prev.
        for _ in range(self.newton_max_iter):
            pi = torch.sigmoid(f)
            w = pi * (1.0 - pi)
            sw = torch.sqrt(w)
            chol = safe_cholesky(eye + sw[:, None] * k * sw[None, :])
            b = w * f + (t - pi)
            c = torch.cholesky_solve((sw * (k @ b)).unsqueeze(-1), chol).squeeze(-1)
            a = b - sw * c
            f_new = k @ a
            obj = self._newton_objective(t, a, f_new)
            halvings = 0
            while obj < prev and halvings < 30:
                # Rare overshoot: halve the step in ``a`` (f = K a stays consistent) until the concave objective
                # improves, then keep iterating Newton from there.
                a = 0.5 * (a + a_prev)
                f_new = k @ a
                obj = self._newton_objective(t, a, f_new)
                halvings += 1
            f = f_new
            a_prev = a
            if abs(obj - prev) < self.newton_tol:
                break
            prev = obj
        return f

    def _approx_lml(self, x: torch.Tensor, t: torch.Tensor, f_hat: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Eq. 3.32 at the mode, differentiable in the kernel hyperparameters (see the module docstring)."""
        assert self.kernel is not None
        k = self.kernel(x)
        n = k.shape[0]
        eye = torch.eye(n, dtype=k.dtype)
        # One Newton step from the detached mode: value = f_hat, gradient = implicit d f_hat / d theta (eq. 5.24).
        pi = torch.sigmoid(f_hat)
        w = pi * (1.0 - pi)
        sw = torch.sqrt(w)
        chol = safe_cholesky(eye + sw[:, None] * k * sw[None, :])
        b = w * f_hat + (t - pi)
        a = b - sw * torch.cholesky_solve((sw * (k @ b)).unsqueeze(-1), chol).squeeze(-1)
        f = k @ a
        # log|B| at the (theta-dependent) mode, then eq. 3.32.
        pi_f = torch.sigmoid(f)
        sw_f = torch.sqrt(pi_f * (1.0 - pi_f))
        chol_f = safe_cholesky(eye + sw_f[:, None] * k * sw_f[None, :])
        lml = -0.5 * (a * f).sum() + self._log_lik(t, f) - torch.log(chol_f.diagonal()).sum()
        return lml, f, a, chol_f, sw_f

    def log_marginal_likelihood(self) -> float:
        """Laplace-approximate ``log q(y | X, theta)`` (eq. 3.32) at the current hyperparameters."""
        if not hasattr(self, "x_train_"):
            raise TrainingError("call fit() first")
        assert self.kernel is not None
        with torch.no_grad():
            f_hat = self._find_mode(self.kernel(self.x_train_), self.t_train_, None)
            return float(self._approx_lml(self.x_train_, self.t_train_, f_hat)[0])

    def fit(self, x: ArrayLike | torch.Tensor, y: ArrayLike | torch.Tensor) -> GaussianProcessClassifier:
        """Fit hyperparameters (optional) and the Laplace approximation.

        Args:
            x: Training inputs (N, D).
            y: Binary labels (N,).

        Returns:
            ``self``.

        Raises:
            DataError: If ``y`` does not contain exactly two classes.
        """
        xt = _as_2d(x, self.dtype)
        y_np = y.detach().cpu().numpy() if isinstance(y, torch.Tensor) else np.asarray(y)
        y_np = y_np.reshape(-1)
        self.classes_ = np.unique(y_np)
        if self.classes_.shape[0] != 2:
            raise DataError(f"binary classification needs exactly two classes, got {self.classes_.tolist()}")
        if self.kernel is None:
            self.kernel = make_kernel(self.kernel_spec, xt.shape[1], dtype=self.dtype, **self.init)  # type: ignore[arg-type]
        self.x_train_ = xt
        self.t_train_ = torch.as_tensor(y_np == self.classes_[1], dtype=self.dtype)
        self.lml_history_ = [self.log_marginal_likelihood()]
        if self.optimize:
            state: dict[str, torch.Tensor | None] = {"f": None}

            def objective() -> torch.Tensor:
                assert self.kernel is not None
                with torch.no_grad():
                    state["f"] = self._find_mode(self.kernel(self.x_train_), self.t_train_, state["f"])
                return -self._approx_lml(self.x_train_, self.t_train_, state["f"])[0]

            _lbfgs(list(self.kernel.parameters()), objective, self.max_iter)
            self.lml_history_.append(self.log_marginal_likelihood())
        with torch.no_grad():
            f_hat = self._find_mode(self.kernel(self.x_train_), self.t_train_, None)
            _, f, _, chol, sw = self._approx_lml(self.x_train_, self.t_train_, f_hat)
        self.f_hat_, self.chol_, self.sqrt_w_ = f, chol, sw
        self.grad_log_lik_ = self.t_train_ - torch.sigmoid(f)
        return self

    @torch.no_grad()
    def predict_latent(self, x: ArrayLike | torch.Tensor) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Laplace posterior mean and variance of the latent ``f*`` (Algorithm 3.2, lines 4-6)."""
        if not hasattr(self, "f_hat_"):
            raise TrainingError("call fit() before predicting")
        assert self.kernel is not None
        xs = _as_2d(x, self.dtype)
        k_star = self.kernel(self.x_train_, xs)
        mean = k_star.T @ self.grad_log_lik_
        v = torch.linalg.solve_triangular(self.chol_, self.sqrt_w_[:, None] * k_star, upper=False)
        var = (self.kernel.diag(xs) - (v * v).sum(0)).clamp_min(0.0)
        return mean.numpy(), var.numpy()

    def predict_proba(self, x: ArrayLike | torch.Tensor) -> NDArray[np.float64]:
        """Averaged predictive probabilities ``[1 - pi*, pi*]`` (eq. 3.25), shape (M, 2)."""
        mean, var = self.predict_latent(x)
        m, v = torch.as_tensor(mean), torch.as_tensor(var)
        z = m[:, None] + torch.sqrt(2.0 * v)[:, None] * self._gh_nodes[None, :]
        p1 = (torch.sigmoid(z) * self._gh_weights).sum(-1).clamp(0.0, 1.0).numpy()
        return np.stack([1.0 - p1, p1], axis=-1)

    def predict(self, x: ArrayLike | torch.Tensor) -> NDArray[Any]:
        """MAP class labels (in the original label values)."""
        return self.classes_[(self.predict_proba(x)[:, 1] > 0.5).astype(int)]
