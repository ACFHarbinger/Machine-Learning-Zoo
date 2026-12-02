"""
State-space models: Kalman filter, Rauch-Tung-Striebel smoother, EM for linear dynamical systems, and the bootstrap
(sampling-importance-resampling) particle filter for nonlinear / non-Gaussian models.

Model (time index ``t = 1..T``, written 0-based in code)::

    x_1     ~ N(mu0, P0)
    x_{t+1} = A x_t + w_t,   w_t ~ N(0, Q)
    y_t     = C x_t + v_t,   v_t ~ N(0, R)

References:
    - "A New Approach to Linear Filtering and Prediction Problems" (J. Basic Eng. 82(1):35-45, 1960,
      DOI 10.1115/1.3662552): predict/update recursion. The covariance update uses the Joseph form
      ``(I - K C) P (I - K C)^T + K R K^T``, which stays symmetric positive semi-definite under round-off.
    - "Maximum likelihood estimates of the parameters of linear dynamic systems" (AIAA J. 3(8), 1965): the
      Rauch-Tung-Striebel fixed-interval smoother.
    - "An approach to time series smoothing and forecasting using the EM algorithm" (J. Time Series Analysis
      3(4):253-264, 1982): EM re-estimation of A, C, Q, R and the initial state from smoothed moments.
    - "Novel approach to nonlinear/non-Gaussian Bayesian state estimation" (IEE Proc. F 140(2):107-113, 1993,
      DOI 10.1049/ip-f-2.1993.0015): the bootstrap filter (predict by sampling the system model, weight by the
      likelihood, resample with replacement).

Everything is batched over sequences, missing observations are supported through a boolean mask, and every inverse
goes through a Cholesky factorisation with escalating jitter.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Literal

import torch
from torch import nn

from ...exceptions import ConfigurationError, DataError
from ...utils.registry import register_model
from ._linalg import inv_softplus, positive, safe_cholesky, symmetrize

__all__ = [
    "BootstrapParticleFilter",
    "KalmanFilter",
    "KalmanFilterResult",
    "KalmanSmootherResult",
    "ParticleFilterResult",
]

_LOG_2PI = math.log(2.0 * math.pi)
_EM_PARAMS = frozenset({"A", "C", "Q", "R", "mu0", "P0"})


@dataclass
class KalmanFilterResult:
    """Output of :meth:`KalmanFilter.filter` (batch dimension always present).

    Attributes:
        filtered_means: ``E[x_t | y_{1:t}]``, shape (B, T, n).
        filtered_covs: ``Cov[x_t | y_{1:t}]``, shape (B, T, n, n).
        predicted_means: ``E[x_t | y_{1:t-1}]``, shape (B, T, n).
        predicted_covs: ``Cov[x_t | y_{1:t-1}]``, shape (B, T, n, n).
        innovations: ``y_t - C E[x_t | y_{1:t-1}]`` (zero where missing), shape (B, T, m).
        innovation_covs: ``C P_{t|t-1} C^T + R``, shape (B, T, m, m).
        nis: Normalised innovation squared ``v^T S^{-1} v`` (zero where missing), shape (B, T).
        log_likelihood: ``log p(y_{1:T})`` from the prediction-error decomposition, shape (B,).
    """

    filtered_means: torch.Tensor
    filtered_covs: torch.Tensor
    predicted_means: torch.Tensor
    predicted_covs: torch.Tensor
    innovations: torch.Tensor
    innovation_covs: torch.Tensor
    nis: torch.Tensor
    log_likelihood: torch.Tensor


@dataclass
class KalmanSmootherResult:
    """Output of :meth:`KalmanFilter.rts_smooth`.

    Attributes:
        smoothed_means: ``E[x_t | y_{1:T}]``, shape (B, T, n).
        smoothed_covs: ``Cov[x_t | y_{1:T}]``, shape (B, T, n, n).
        lag_one_covs: ``Cov[x_{t+1}, x_t | y_{1:T}]`` for ``t = 1..T-1``, shape (B, T-1, n, n).
        filter: The forward-pass result the smoother was built on.
    """

    smoothed_means: torch.Tensor
    smoothed_covs: torch.Tensor
    lag_one_covs: torch.Tensor
    filter: KalmanFilterResult


class _CovarianceParameter(nn.Module):
    """SPD matrix parametrised by a Cholesky factor whose diagonal passes through softplus."""

    def __init__(self, init: torch.Tensor) -> None:
        super().__init__()
        self.raw = nn.Parameter(torch.zeros_like(init))
        self.set(init)

    def factor(self) -> torch.Tensor:
        return torch.tril(self.raw, -1) + torch.diag_embed(positive(self.raw.diagonal()))

    def forward(self) -> torch.Tensor:
        chol = self.factor()
        return chol @ chol.transpose(-1, -2)

    @torch.no_grad()
    def set(self, value: torch.Tensor) -> None:
        chol = safe_cholesky(symmetrize(value.to(self.raw)))
        diag = chol.diagonal().clamp_min(torch.finfo(chol.dtype).tiny)
        self.raw.copy_(torch.tril(chol, -1) + torch.diag_embed(inv_softplus(diag)))


@register_model("kalman_filter")
class KalmanFilter(nn.Module):
    """
    Batched linear-Gaussian state-space model with exact filtering, smoothing and EM learning.

    ``A`` and ``C`` are free parameters; ``Q``, ``R`` and ``P0`` are kept symmetric positive-definite through a
    softplus-diagonal Cholesky parametrisation, so the model can also be trained by gradient ascent on
    :meth:`log_likelihood`. Observations are (B, T, m) or (T, m); ``mask`` (B, T) marks observed steps and may have
    gaps anywhere (missing data).
    """

    def __init__(
        self,
        state_dim: int,
        obs_dim: int,
        transition: torch.Tensor | None = None,
        observation: torch.Tensor | None = None,
        process_noise: torch.Tensor | None = None,
        observation_noise: torch.Tensor | None = None,
        initial_mean: torch.Tensor | None = None,
        initial_cov: torch.Tensor | None = None,
        jitter: float = 1e-9,
        steady_state_tol: float | None = 1e-13,
        dtype: torch.dtype = torch.float64,
    ) -> None:
        """Initialize the model.

        Args:
            state_dim: Latent dimension ``n``.
            obs_dim: Observation dimension ``m``.
            transition: ``A`` (n, n); identity by default.
            observation: ``C`` (m, n); the first ``min(m, n)`` coordinates by default.
            process_noise: ``Q`` (n, n); identity by default.
            observation_noise: ``R`` (m, m); identity by default.
            initial_mean: ``mu0`` (n,); zeros by default.
            initial_cov: ``P0`` (n, n); identity by default.
            jitter: Initial relative jitter for Cholesky factorisations that fail.
            steady_state_tol: The covariance recursion does not depend on the data. Once two consecutive fully
                observed predicted covariances agree to this relative tolerance, the Riccati recursion has reached
                its fixed point, and the cached gain and covariances are reused until a step with missing data. This
                is a pure speed-up (errors of order ``tol``); ``None`` always runs the full recursion.
            dtype: Floating dtype of all parameters (float64 by default).

        Raises:
            ConfigurationError: If a dimension is not positive.
        """
        super().__init__()
        if state_dim < 1 or obs_dim < 1:
            raise ConfigurationError(f"state_dim and obs_dim must be >= 1, got {state_dim}, {obs_dim}")
        self.state_dim = state_dim
        self.obs_dim = obs_dim
        self.jitter = jitter
        self.steady_state_tol = steady_state_tol
        eye_n = torch.eye(state_dim, dtype=dtype)

        def _init(value: torch.Tensor | None, default: torch.Tensor) -> torch.Tensor:
            return value.detach().clone().to(dtype) if value is not None else default

        self.A = nn.Parameter(_init(transition, eye_n.clone()))
        self.C = nn.Parameter(_init(observation, torch.eye(obs_dim, state_dim, dtype=dtype)))
        self._Q = _CovarianceParameter(_init(process_noise, eye_n.clone()))
        self._R = _CovarianceParameter(_init(observation_noise, torch.eye(obs_dim, dtype=dtype)))
        self.mu0 = nn.Parameter(_init(initial_mean, torch.zeros(state_dim, dtype=dtype)))
        self._P0 = _CovarianceParameter(_init(initial_cov, eye_n.clone()))
        self.history_: list[float] = []

    # ------------------------------------------------------------------ parameters
    @property
    def Q(self) -> torch.Tensor:
        """Process-noise covariance (n, n)."""
        return self._Q()

    @property
    def R(self) -> torch.Tensor:
        """Observation-noise covariance (m, m)."""
        return self._R()

    @property
    def P0(self) -> torch.Tensor:
        """Initial-state covariance (n, n)."""
        return self._P0()

    @torch.no_grad()
    def set_parameters(
        self,
        A: torch.Tensor | None = None,
        C: torch.Tensor | None = None,
        Q: torch.Tensor | None = None,
        R: torch.Tensor | None = None,
        mu0: torch.Tensor | None = None,
        P0: torch.Tensor | None = None,
    ) -> None:
        """Overwrite any subset of the model parameters.

        Args:
            A: Transition matrix (n, n).
            C: Observation matrix (m, n).
            Q: Process-noise covariance (n, n).
            R: Observation-noise covariance (m, m).
            mu0: Initial mean (n,).
            P0: Initial covariance (n, n).
        """
        if A is not None:
            self.A.copy_(A)
        if C is not None:
            self.C.copy_(C)
        if mu0 is not None:
            self.mu0.copy_(mu0)
        if Q is not None:
            self._Q.set(Q)
        if R is not None:
            self._R.set(R)
        if P0 is not None:
            self._P0.set(P0)

    # ------------------------------------------------------------------ helpers
    def _prepare(self, y: torch.Tensor, mask: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor, bool]:
        batched = y.dim() == 3
        if not batched:
            y = y.unsqueeze(0)
            mask = mask.unsqueeze(0) if mask is not None else None
        if y.shape[-1] != self.obs_dim:
            raise DataError(f"observations have last dim {y.shape[-1]}, expected obs_dim={self.obs_dim}")
        if mask is None:
            mask = torch.ones(y.shape[:2], dtype=torch.bool, device=y.device)
        else:
            mask = mask.to(device=y.device, dtype=torch.bool)
            if mask.shape != y.shape[:2]:
                raise DataError(f"mask shape {tuple(mask.shape)} does not match observations {tuple(y.shape[:2])}")
            y = y.masked_fill(~mask.unsqueeze(-1), 0.0)
        return y.to(self.A.dtype), mask, batched

    # ------------------------------------------------------------------ inference
    def filter(self, y: torch.Tensor, mask: torch.Tensor | None = None) -> KalmanFilterResult:
        """Run the Kalman filter with Joseph-form covariance updates.

        Args:
            y: Observations (B, T, m) or (T, m).
            mask: Optional (B, T) bool mask, ``True`` where ``y_t`` is observed.

        Returns:
            KalmanFilterResult (batch dimension always present).
        """
        y, mask, _ = self._prepare(y, mask)
        bsz, steps, m = y.shape
        n = self.state_dim
        a, c, q, r = self.A, self.C, self.Q, self.R
        a_t, c_t = a.transpose(-1, -2), c.transpose(-1, -2)
        eye_n = torch.eye(n, dtype=y.dtype, device=y.device)
        mean = self.mu0.expand(bsz, n)
        cov = self.P0.expand(bsz, n, n)
        out: dict[str, list[torch.Tensor]] = {k: [] for k in ("fm", "fc", "pm", "pc", "v", "s", "nis")}
        loglik = y.new_zeros(bsz)
        all_observed = mask.all(0).tolist()
        tol = self.steady_state_tol
        cache: tuple[torch.Tensor, ...] | None = None  # (P_pred, S, chol(S), K, P_filt, log|S|) at the fixed point
        prev_pred_cov: torch.Tensor | None = None
        for t in range(steps):
            if t > 0:
                mean = mean @ a_t
            if cache is not None and all_observed[t]:
                cov, s_cov, s_chol, gain, new_cov, logdet = cache
            else:
                cache = None
                if t > 0:
                    cov = symmetrize(a @ cov @ a_t + q)
                s_cov = symmetrize(c @ cov @ c_t + r)
                s_chol = safe_cholesky(s_cov, self.jitter)
                # K^T = S^{-1} C P  (P symmetric), so K = (S^{-1} C P)^T.
                gain = torch.cholesky_solve(c @ cov, s_chol).transpose(-1, -2)  # (B, n, m)
                ikc = eye_n - gain @ c
                new_cov = symmetrize(ikc @ cov @ ikc.transpose(-1, -2) + gain @ r @ gain.transpose(-1, -2))
                logdet = 2.0 * torch.log(s_chol.diagonal(dim1=-2, dim2=-1)).sum(-1)
                if tol is not None and all_observed[t]:
                    if prev_pred_cov is not None:
                        change = float((cov - prev_pred_cov).detach().abs().max())
                        if change <= tol * float(cov.detach().abs().max()):
                            cache = (cov, s_cov, s_chol, gain, new_cov, logdet)
                    prev_pred_cov = cov
                else:
                    prev_pred_cov = None
            out["pm"].append(mean)
            out["pc"].append(cov)
            innov = y[:, t] - mean @ c_t
            new_mean = mean + (innov.unsqueeze(-2) @ gain.transpose(-1, -2)).squeeze(-2)
            nis = (innov * torch.cholesky_solve(innov.unsqueeze(-1), s_chol).squeeze(-1)).sum(-1)
            step_ll = -0.5 * (nis + logdet + m * _LOG_2PI)
            if all_observed[t]:
                loglik = loglik + step_ll
                mean, cov = new_mean, new_cov
                out["v"].append(innov)
                out["nis"].append(nis)
            else:
                obs = mask[:, t]
                loglik = loglik + torch.where(obs, step_ll, torch.zeros_like(step_ll))
                mean = torch.where(obs[:, None], new_mean, mean)
                cov = torch.where(obs[:, None, None], new_cov, cov)
                out["v"].append(innov * obs[:, None])
                out["nis"].append(nis * obs)
            out["fm"].append(mean)
            out["fc"].append(cov)
            out["s"].append(s_cov)
        return KalmanFilterResult(
            filtered_means=torch.stack(out["fm"], 1),
            filtered_covs=torch.stack(out["fc"], 1),
            predicted_means=torch.stack(out["pm"], 1),
            predicted_covs=torch.stack(out["pc"], 1),
            innovations=torch.stack(out["v"], 1),
            innovation_covs=torch.stack(out["s"], 1),
            nis=torch.stack(out["nis"], 1),
            log_likelihood=loglik,
        )

    def log_likelihood(self, y: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Innovation (prediction-error) log-likelihood ``log p(y_{1:T})``.

        Args:
            y: Observations (B, T, m) or (T, m).
            mask: Optional (B, T) observed-step mask.

        Returns:
            (B,) log-likelihoods, or a scalar tensor for unbatched input.
        """
        ll = self.filter(y, mask).log_likelihood
        return ll if y.dim() == 3 else ll[0]

    def rts_smooth(self, y: torch.Tensor, mask: torch.Tensor | None = None) -> KalmanSmootherResult:
        """Rauch-Tung-Striebel fixed-interval smoother.

        Args:
            y: Observations (B, T, m) or (T, m).
            mask: Optional (B, T) observed-step mask.

        Returns:
            KalmanSmootherResult with smoothed moments and lag-one cross-covariances.
        """
        filt = self.filter(y, mask)
        a = self.A
        tol = self.steady_state_tol
        steps = filt.filtered_means.shape[1]
        means = [filt.filtered_means[:, -1]]
        covs = [filt.filtered_covs[:, -1]]
        lag_one: list[torch.Tensor] = []
        gain: torch.Tensor | None = None
        prev_pf = prev_pp = torch.empty(0)
        converged = False
        for t in range(steps - 2, -1, -1):
            pf, mf = filt.filtered_covs[:, t], filt.filtered_means[:, t]
            pp_next, mp_next = filt.predicted_covs[:, t + 1], filt.predicted_means[:, t + 1]
            # The smoother gain only changes when the filter covariances do (they are constant at steady state).
            same_gain = gain is not None and torch.equal(pf, prev_pf) and torch.equal(pp_next, prev_pp)
            if not same_gain:
                # J_t = P_{t|t} A^T P_{t+1|t}^{-1}  =>  J_t^T = P_{t+1|t}^{-1} A P_{t|t}.
                gain = torch.cholesky_solve(a @ pf, safe_cholesky(pp_next, self.jitter)).transpose(-1, -2)
                prev_pf, prev_pp = pf, pp_next
                converged = False
            assert gain is not None
            ms_next, ps_next = means[-1], covs[-1]
            means.append(mf + ((ms_next - mp_next).unsqueeze(-2) @ gain.transpose(-1, -2)).squeeze(-2))
            if converged:
                covs.append(ps_next)
                lag_one.append(lag_one[-1])
                continue
            new_cov = symmetrize(pf + gain @ (ps_next - pp_next) @ gain.transpose(-1, -2))
            lag_one.append(ps_next @ gain.transpose(-1, -2))  # Cov(x_{t+1}, x_t | y_{1:T}) = P_{t+1|T} J_t^T
            covs.append(new_cov)
            if tol is not None and same_gain:
                converged = float((new_cov - ps_next).detach().abs().max()) <= tol * float(new_cov.detach().abs().max())
        means.reverse()
        covs.reverse()
        lag_one.reverse()
        bsz, n = filt.filtered_means.shape[0], self.state_dim
        lag = torch.stack(lag_one, 1) if lag_one else filt.filtered_covs.new_zeros(bsz, 0, n, n)
        return KalmanSmootherResult(torch.stack(means, 1), torch.stack(covs, 1), lag, filt)

    def forward(self, y: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Filtered state means.

        Args:
            y: Observations (B, T, m) or (T, m).
            mask: Optional (B, T) observed-step mask.

        Returns:
            (B, T, n) filtered means, or (T, n) for unbatched input.
        """
        means = self.filter(y, mask).filtered_means
        return means if y.dim() == 3 else means[0]

    # ------------------------------------------------------------------ learning
    @torch.no_grad()
    def em_fit(
        self,
        y: torch.Tensor,
        mask: torch.Tensor | None = None,
        n_iter: int = 50,
        tol: float = 1e-6,
        learn: Iterable[str] = ("A", "C", "Q", "R", "mu0", "P0"),
    ) -> list[float]:
        """EM re-estimation (Shumway-Stoffer) of any subset of ``A, C, Q, R, mu0, P0``.

        Parameters that are not learned stay fixed and the remaining M-step formulas use their current values, e.g.
        ``Q = mean_t E[(x_{t+1} - A x_t)(x_{t+1} - A x_t)^T]``. Fix ``A`` and ``C`` to make ``Q`` and ``R``
        identifiable (otherwise they are only determined up to a similarity transform of the state).

        Args:
            y: Observations (B, T, m) or (T, m).
            mask: Optional (B, T) observed-step mask (missing data are integrated out).
            n_iter: Maximum number of EM iterations.
            tol: Stop when the total log-likelihood improves by less than ``tol``.
            learn: Names of the parameters to re-estimate.

        Returns:
            Total log-likelihood evaluated in each E-step (parameters before that iteration's M-step).

        Raises:
            ConfigurationError: On an unknown parameter name.
        """
        learn = set(learn)
        unknown = learn - _EM_PARAMS
        if unknown:
            raise ConfigurationError(f"unknown EM parameters {sorted(unknown)}; choose from {sorted(_EM_PARAMS)}")
        y, mask, _ = self._prepare(y, mask)
        bsz, steps, _ = y.shape
        maskf = mask.to(y.dtype)
        history: list[float] = []
        for _ in range(n_iter):
            sm = self.rts_smooth(y, mask)
            history.append(float(sm.filter.log_likelihood.sum()))
            xs, ps = sm.smoothed_means, sm.smoothed_covs
            exx = ps + xs.unsqueeze(-1) * xs.unsqueeze(-2)  # E[x_t x_t^T]  (B, T, n, n)
            a, c = self.A.clone(), self.C.clone()
            if steps > 1 and learn & {"A", "Q"}:
                s00 = exx[:, :-1].sum((0, 1))
                s11 = exx[:, 1:].sum((0, 1))
                s10 = (sm.lag_one_covs + xs[:, 1:].unsqueeze(-1) * xs[:, :-1].unsqueeze(-2)).sum((0, 1))
                if "A" in learn:
                    a = torch.linalg.solve(s00, s10, left=False)  # S10 S00^{-1}
                    self.A.copy_(a)
                if "Q" in learn:
                    q_new = s11 - a @ s10.transpose(-1, -2) - s10 @ a.transpose(-1, -2) + a @ s00 @ a.transpose(-1, -2)
                    self._Q.set(q_new / (bsz * (steps - 1)))
            if learn & {"C", "R"}:
                n_obs = maskf.sum()
                syy = torch.einsum("bt,bti,btj->ij", maskf, y, y)
                syx = torch.einsum("bt,bti,btj->ij", maskf, y, xs)
                sxx = torch.einsum("bt,btij->ij", maskf, exx)
                if "C" in learn:
                    c = torch.linalg.solve(sxx, syx, left=False)  # Syx Sxx^{-1}
                    self.C.copy_(c)
                if "R" in learn:
                    r_new = syy - c @ syx.transpose(-1, -2) - syx @ c.transpose(-1, -2) + c @ sxx @ c.transpose(-1, -2)
                    self._R.set(r_new / n_obs.clamp_min(1.0))
            if "mu0" in learn:
                self.mu0.copy_(xs[:, 0].mean(0))
            if "P0" in learn:
                d0 = xs[:, 0] - self.mu0
                self._P0.set((ps[:, 0] + d0.unsqueeze(-1) * d0.unsqueeze(-2)).mean(0))
            if len(history) > 1 and history[-1] - history[-2] < tol:
                break
        return history

    def fit(
        self,
        y: torch.Tensor,
        mask: torch.Tensor | None = None,
        n_iter: int = 50,
        tol: float = 1e-6,
        learn: Iterable[str] = ("A", "C", "Q", "R", "mu0", "P0"),
    ) -> KalmanFilter:
        """Estimator-style alias of :meth:`em_fit`; the log-likelihood trace is stored in ``history_``.

        Args:
            y: Observations (B, T, m) or (T, m).
            mask: Optional (B, T) observed-step mask.
            n_iter: Maximum number of EM iterations.
            tol: Convergence tolerance on the total log-likelihood.
            learn: Names of the parameters to re-estimate.

        Returns:
            ``self``.
        """
        self.history_ = self.em_fit(y, mask, n_iter=n_iter, tol=tol, learn=learn)
        return self

    @torch.no_grad()
    def predict(self, y: torch.Tensor, mask: torch.Tensor | None = None, smooth: bool = True) -> torch.Tensor:
        """State estimates: RTS-smoothed means (``smooth=True``) or filtered means.

        Args:
            y: Observations (B, T, m) or (T, m).
            mask: Optional (B, T) observed-step mask.
            smooth: Use the fixed-interval smoother instead of the causal filter.

        Returns:
            (B, T, n) state means, or (T, n) for unbatched input.
        """
        return self.predict_dist(y, mask, smooth)[0]

    @torch.no_grad()
    def predict_dist(
        self, y: torch.Tensor, mask: torch.Tensor | None = None, smooth: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gaussian state posteriors ``(means, covariances)``.

        Args:
            y: Observations (B, T, m) or (T, m).
            mask: Optional (B, T) observed-step mask.
            smooth: Use the fixed-interval smoother instead of the causal filter.

        Returns:
            Tuple of means (B, T, n) and covariances (B, T, n, n); the batch dimension is dropped for unbatched input.
        """
        if smooth:
            sm = self.rts_smooth(y, mask)
            means, covs = sm.smoothed_means, sm.smoothed_covs
        else:
            filt = self.filter(y, mask)
            means, covs = filt.filtered_means, filt.filtered_covs
        if y.dim() == 2:
            return means[0], covs[0]
        return means, covs

    @torch.no_grad()
    def sample(
        self, n_steps: int, n_sequences: int = 1, generator: torch.Generator | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Simulate trajectories from the model.

        Args:
            n_steps: Sequence length ``T``.
            n_sequences: Batch size ``B``.
            generator: Optional torch generator.

        Returns:
            Tuple ``(states (B, T, n), observations (B, T, m))``.
        """
        dtype = self.A.dtype
        lq, lr, lp = (safe_cholesky(m, self.jitter) for m in (self.Q, self.R, self.P0))

        def noise(chol: torch.Tensor) -> torch.Tensor:
            z = torch.randn(n_sequences, chol.shape[0], generator=generator, dtype=dtype)
            return z @ chol.transpose(-1, -2)

        x = self.mu0 + noise(lp)
        states, obs = [], []
        for t in range(n_steps):
            if t > 0:
                x = x @ self.A.transpose(-1, -2) + noise(lq)
            states.append(x)
            obs.append(x @ self.C.transpose(-1, -2) + noise(lr))
        return torch.stack(states, 1), torch.stack(obs, 1)


# ---------------------------------------------------------------------------------------------------- particle filter
InitialFn = Callable[[int, torch.Generator], torch.Tensor]
TransitionFn = Callable[[torch.Tensor, int, torch.Generator], torch.Tensor]
LogLikelihoodFn = Callable[[torch.Tensor, torch.Tensor, int], torch.Tensor]


@dataclass
class ParticleFilterResult:
    """Output of :meth:`BootstrapParticleFilter.filter` for one sequence.

    Attributes:
        means: Weighted particle means ``E[x_t | y_{1:t}]``, shape (T, n).
        covs: Weighted particle covariances, shape (T, n, n).
        log_likelihood: Unbiased-in-``p`` estimate ``sum_t log mean_i w_t^i`` of ``log p(y_{1:T})`` (scalar).
        ess: Effective sample size ``1 / sum_i (w_t^i)^2`` after weighting, shape (T,).
        particles: Final (post-resampling) particle cloud, shape (N, n).
    """

    means: torch.Tensor
    covs: torch.Tensor
    log_likelihood: torch.Tensor
    ess: torch.Tensor
    particles: torch.Tensor


@register_model("particle_filter")
class BootstrapParticleFilter:
    """
    Bootstrap (SIR) particle filter.

    The user supplies three callables that define the state-space model:

    - ``initial_fn(n_particles, generator) -> (N, n)`` samples from the prior ``p(x_1)``;
    - ``transition_fn(particles (N, n), t, generator) -> (N, n)`` samples ``x_t ~ p(x_t | x_{t-1})`` (called for
      ``t >= 1``);
    - ``log_likelihood_fn(y_t, particles (N, n), t) -> (N,)`` evaluates ``log p(y_t | x_t)``.

    Each step predicts by sampling the system model, weights each particle by its likelihood, records the weighted
    mean/covariance, and resamples ``N`` particles with replacement (multinomial as in the reference, or systematic).
    With ``ess_threshold < 1`` resampling only happens when the effective sample size drops below
    ``ess_threshold * N`` and the weights are otherwise carried forward.
    """

    def __init__(
        self,
        initial_fn: InitialFn,
        transition_fn: TransitionFn,
        log_likelihood_fn: LogLikelihoodFn,
        n_particles: int = 500,
        resampling: Literal["multinomial", "systematic"] = "multinomial",
        ess_threshold: float = 1.0,
        seed: int | None = None,
        dtype: torch.dtype = torch.float64,
    ) -> None:
        """Initialize the filter.

        Args:
            initial_fn: Prior sampler, see class docstring.
            transition_fn: System-model sampler, see class docstring.
            log_likelihood_fn: Measurement log-density, see class docstring.
            n_particles: Number of particles ``N``.
            resampling: ``"multinomial"`` (the reference's sampling with replacement) or ``"systematic"``.
            ess_threshold: Resample when ``ESS < ess_threshold * N``; ``1.0`` resamples at every step (bootstrap).
            seed: Seed of the internal generator; every call to :meth:`filter` restarts from it.
            dtype: Particle dtype.

        Raises:
            ConfigurationError: If an argument is out of range.
        """
        if n_particles < 1:
            raise ConfigurationError(f"n_particles must be >= 1, got {n_particles}")
        if resampling not in ("multinomial", "systematic"):
            raise ConfigurationError(f"resampling must be 'multinomial' or 'systematic', got {resampling!r}")
        if not 0.0 <= ess_threshold <= 1.0:
            raise ConfigurationError(f"ess_threshold must lie in [0, 1], got {ess_threshold}")
        self.initial_fn = initial_fn
        self.transition_fn = transition_fn
        self.log_likelihood_fn = log_likelihood_fn
        self.n_particles = n_particles
        self.resampling = resampling
        self.ess_threshold = ess_threshold
        self.seed = seed
        self.dtype = dtype
        self.result_: ParticleFilterResult | None = None

    @classmethod
    def from_linear_gaussian(cls, model: KalmanFilter, **kwargs: object) -> BootstrapParticleFilter:
        """Particle filter for the same linear-Gaussian model as a :class:`KalmanFilter` (useful as a check).

        Args:
            model: Linear-Gaussian state-space model.
            **kwargs: Forwarded to the constructor (``n_particles``, ``seed``, ...).

        Returns:
            A particle filter whose callables sample/evaluate ``model``.
        """
        with torch.no_grad():
            a, c = model.A.detach().clone(), model.C.detach().clone()
            mu0 = model.mu0.detach().clone()
            lq, lp = safe_cholesky(model.Q.detach()), safe_cholesky(model.P0.detach())
            r_chol = safe_cholesky(model.R.detach())
        m = c.shape[0]
        log_norm = torch.log(r_chol.diagonal()).sum() + 0.5 * m * _LOG_2PI

        def initial(n: int, gen: torch.Generator) -> torch.Tensor:
            return mu0 + torch.randn(n, mu0.shape[0], generator=gen, dtype=mu0.dtype) @ lp.T

        def transition(x: torch.Tensor, t: int, gen: torch.Generator) -> torch.Tensor:
            return x @ a.T + torch.randn(x.shape, generator=gen, dtype=x.dtype) @ lq.T

        def loglik(y_t: torch.Tensor, x: torch.Tensor, t: int) -> torch.Tensor:
            resid = (y_t - x @ c.T).T  # (m, N)
            z = torch.linalg.solve_triangular(r_chol, resid, upper=False)
            return -0.5 * (z * z).sum(0) - log_norm

        return cls(initial, transition, loglik, **kwargs)  # type: ignore[arg-type]

    def _resample(self, weights: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
        n = weights.shape[0]
        if self.resampling == "multinomial":
            return torch.multinomial(weights, n, replacement=True, generator=gen)
        u0 = torch.rand((), generator=gen, dtype=weights.dtype)
        positions = (u0 + torch.arange(n, dtype=weights.dtype)) / n
        cdf = torch.cumsum(weights, 0)
        cdf[-1] = 1.0
        return torch.searchsorted(cdf, positions).clamp_max(n - 1)

    @torch.no_grad()
    def filter(self, y: torch.Tensor) -> ParticleFilterResult:
        """Run the filter over one observation sequence.

        Args:
            y: Observations (T, m) (or (T,) for scalar observations).

        Returns:
            ParticleFilterResult.

        Raises:
            DataError: If ``y`` is empty or every particle gets zero likelihood.
        """
        if y.shape[0] < 1:
            raise DataError("the observation sequence is empty")
        gen = torch.Generator()
        if self.seed is not None:
            gen.manual_seed(self.seed)
        else:
            gen.seed()
        y = y.to(self.dtype)
        n = self.n_particles
        particles = self.initial_fn(n, gen).to(self.dtype)
        log_w = torch.full((n,), -math.log(n), dtype=self.dtype)
        means, covs, ess_trace = [], [], []
        loglik = torch.zeros((), dtype=self.dtype)
        for t in range(y.shape[0]):
            if t > 0:
                particles = self.transition_fn(particles, t, gen).to(self.dtype)
            log_lik = self.log_likelihood_fn(y[t], particles, t).to(self.dtype)
            joint = log_w + log_lik
            step = torch.logsumexp(joint, 0)
            if not bool(torch.isfinite(step)):
                raise DataError(f"all particles have zero likelihood at step {t}; increase n_particles or noise")
            loglik = loglik + step
            weights = torch.exp(joint - step)
            mean = weights @ particles
            diff = particles - mean
            means.append(mean)
            covs.append((diff * weights.unsqueeze(-1)).T @ diff)
            ess = 1.0 / (weights * weights).sum()
            ess_trace.append(ess)
            if float(ess) < self.ess_threshold * n or self.ess_threshold >= 1.0:
                particles = particles[self._resample(weights, gen)]
                log_w = torch.full((n,), -math.log(n), dtype=self.dtype)
            else:
                log_w = torch.log(weights)
        return ParticleFilterResult(
            means=torch.stack(means),
            covs=torch.stack(covs),
            log_likelihood=loglik,
            ess=torch.stack(ess_trace),
            particles=particles,
        )

    def fit(self, y: torch.Tensor) -> BootstrapParticleFilter:
        """Run the filter and keep the result in ``result_`` (the model itself has no learned parameters).

        Args:
            y: Observations (T, m).

        Returns:
            ``self``.
        """
        self.result_ = self.filter(y)
        return self

    def predict(self, y: torch.Tensor) -> torch.Tensor:
        """Filtered state means (T, n)."""
        return self.filter(y).means

    def predict_dist(self, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Filtered particle means (T, n) and covariances (T, n, n)."""
        res = self.filter(y)
        return res.means, res.covs
