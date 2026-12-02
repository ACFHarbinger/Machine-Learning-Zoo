"""
Hidden Markov Model (HMM) in log space.

Implements the three canonical HMM problems from "A Tutorial on Hidden Markov Models and Selected Applications in
Speech Recognition" (Proc. IEEE 77(2):257-286, 1989, DOI 10.1109/5.18626):

1. Evaluation: the forward recursion gives ``log P(O | lambda)`` (Section III-A, eqs. 19-21).
2. Decoding: the Viterbi recursion gives the single best state path (Section III-B, eqs. 30-35).
3. Learning: Baum-Welch / EM re-estimation (Section III-C, eqs. 37-40, and Section IV-D for Gaussian densities).

Every recursion runs in log space with ``logsumexp`` instead of the paper's scaling coefficients (Section V-A), and
works on batches of variable-length sequences via a left-aligned boolean mask.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch
from torch import nn

from ...exceptions import ConfigurationError, DataError
from ...utils.registry import register_model

__all__ = ["HMMPosterior", "HiddenMarkovModel"]

# Pure-torch implementation: hmmlearn is treated as unavailable in this package (see src/features/regime.py).

_LOG_2PI = math.log(2.0 * math.pi)


@dataclass
class HMMPosterior:
    """Result of the forward-backward pass.

    Attributes:
        log_alpha: Forward log-probabilities ``log alpha_t(i)``, shape (B, T, K).
        log_beta: Backward log-probabilities ``log beta_t(i)``, shape (B, T, K).
        log_likelihood: ``log P(O | lambda)`` per sequence, shape (B,).
        gamma: Posterior state marginals ``P(q_t = i | O)``, zero at padded steps, shape (B, T, K).
        xi: Pairwise posteriors ``P(q_t = i, q_{t+1} = j | O)`` for ``t = 0..T-2``, zero where step ``t+1`` is padded,
            shape (B, T-1, K, K).
    """

    log_alpha: torch.Tensor
    log_beta: torch.Tensor
    log_likelihood: torch.Tensor
    gamma: torch.Tensor
    xi: torch.Tensor


@register_model("hmm")
class HiddenMarkovModel(nn.Module):
    """
    Hidden Markov Model with diagonal-Gaussian or categorical emissions.

    Parameters are stored as unconstrained logits (initial distribution, transition matrix, categorical emission
    table) plus means and log-variances for Gaussian emissions, so the model can be trained either with Baum-Welch
    (``fit``) or with gradient descent on ``log_likelihood``.

    Shapes: Gaussian observations are (B, T, D) float tensors, categorical observations are (B, T) integer tensors.
    Unbatched inputs, (T, D) or (T,), are accepted and treated as a batch of one. ``mask`` is a (B, T) boolean tensor
    that is ``True`` on valid steps; valid steps must be a left-aligned prefix and every sequence needs at least one.
    """

    def __init__(
        self,
        n_states: int,
        n_features: int = 1,
        emission: Literal["gaussian", "categorical"] = "gaussian",
        n_symbols: int = 2,
        min_variance: float = 1e-6,
        seed: int | None = None,
        dtype: torch.dtype = torch.float64,
    ) -> None:
        """Initialize the HMM.

        Args:
            n_states: Number of hidden states ``K``.
            n_features: Observation dimension ``D`` for Gaussian emissions.
            emission: ``"gaussian"`` (diagonal covariance) or ``"categorical"``.
            n_symbols: Alphabet size ``M`` for categorical emissions.
            min_variance: Lower bound on each Gaussian variance in the M-step (constrained maximiser, so EM stays
                monotone).
            seed: Optional seed for the random parameter initialisation.
            dtype: Floating dtype of the parameters (float64 by default for stable EM).

        Raises:
            ConfigurationError: If an argument is out of range.
        """
        super().__init__()
        if n_states < 1:
            raise ConfigurationError(f"n_states must be >= 1, got {n_states}")
        if emission not in ("gaussian", "categorical"):
            raise ConfigurationError(f"emission must be 'gaussian' or 'categorical', got {emission!r}")
        self.n_states = n_states
        self.n_features = n_features
        self.emission = emission
        self.n_symbols = n_symbols
        self.min_variance = min_variance

        gen = torch.Generator().manual_seed(seed) if seed is not None else None
        self.start_logits = nn.Parameter(torch.zeros(n_states))
        # Mildly sticky random transitions break the symmetry between states.
        trans = torch.rand(n_states, n_states, generator=gen) + 2.0 * torch.eye(n_states)
        self.transition_logits = nn.Parameter(torch.log(trans / trans.sum(-1, keepdim=True)))
        if emission == "gaussian":
            if n_features < 1:
                raise ConfigurationError(f"n_features must be >= 1, got {n_features}")
            self.means = nn.Parameter(torch.randn(n_states, n_features, generator=gen))
            self.log_vars = nn.Parameter(torch.zeros(n_states, n_features))
        else:
            if n_symbols < 2:
                raise ConfigurationError(f"n_symbols must be >= 2, got {n_symbols}")
            probs = torch.rand(n_states, n_symbols, generator=gen) + 1.0
            self.emission_logits = nn.Parameter(torch.log(probs / probs.sum(-1, keepdim=True)))
        self.to(dtype)
        self.history_: list[float] = []

    # ------------------------------------------------------------------ parameters
    @property
    def log_start(self) -> torch.Tensor:
        """Log initial distribution ``log pi``, shape (K,)."""
        return torch.log_softmax(self.start_logits, dim=-1)

    @property
    def log_transition(self) -> torch.Tensor:
        """Log transition matrix ``log A`` with rows summing to one, shape (K, K)."""
        return torch.log_softmax(self.transition_logits, dim=-1)

    @property
    def log_emission_table(self) -> torch.Tensor:
        """Log categorical emission table ``log B``, shape (K, M).

        Raises:
            ConfigurationError: If emissions are Gaussian.
        """
        if self.emission != "categorical":
            raise ConfigurationError("log_emission_table is only defined for categorical emissions")
        return torch.log_softmax(self.emission_logits, dim=-1)

    @torch.no_grad()
    def set_parameters(
        self,
        start_probs: torch.Tensor | None = None,
        transition: torch.Tensor | None = None,
        means: torch.Tensor | None = None,
        variances: torch.Tensor | None = None,
        emission_probs: torch.Tensor | None = None,
    ) -> None:
        """Overwrite parameters from probabilities / moments (zeros map to ``-inf`` logits).

        Args:
            start_probs: Initial distribution (K,).
            transition: Row-stochastic transition matrix (K, K).
            means: Gaussian means (K, D).
            variances: Gaussian diagonal variances (K, D).
            emission_probs: Categorical emission table (K, M).
        """
        if start_probs is not None:
            self.start_logits.data = torch.log(start_probs.to(self.start_logits))
        if transition is not None:
            self.transition_logits.data = torch.log(transition.to(self.transition_logits))
        if means is not None:
            self.means.data = means.to(self.means).clone()
        if variances is not None:
            self.log_vars.data = torch.log(variances.to(self.log_vars))
        if emission_probs is not None:
            self.emission_logits.data = torch.log(emission_probs.to(self.emission_logits))

    # ------------------------------------------------------------------ helpers
    def _prepare(self, obs: torch.Tensor, mask: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor, bool]:
        """Add a batch dimension when needed and build/validate the mask."""
        batched = obs.dim() == (3 if self.emission == "gaussian" else 2)
        if not batched:
            obs = obs.unsqueeze(0)
            if mask is not None:
                mask = mask.unsqueeze(0)
        bsz, steps = obs.shape[0], obs.shape[1]
        if steps < 1:
            raise DataError("sequences must contain at least one step")
        if mask is None:
            mask = torch.ones(bsz, steps, dtype=torch.bool, device=obs.device)
        else:
            mask = mask.to(device=obs.device, dtype=torch.bool)
            if mask.shape != (bsz, steps):
                raise DataError(f"mask shape {tuple(mask.shape)} does not match observations {(bsz, steps)}")
            if not bool(mask[:, 0].all()):
                raise DataError("every sequence needs a valid first step (mask must be a left-aligned prefix)")
            # Neutralise padding so garbage values (NaN, -1 labels) never reach the emission densities.
            pad = ~mask if self.emission == "categorical" else ~mask.unsqueeze(-1)
            obs = obs.masked_fill(pad, 0)
        if obs.is_floating_point() and self.emission == "gaussian":
            obs = obs.to(self.start_logits.dtype)
        return obs, mask, batched

    def emission_log_prob(self, obs: torch.Tensor) -> torch.Tensor:
        """Per-state emission log-densities ``log b_j(o_t)``.

        Args:
            obs: (B, T, D) float for Gaussian, (B, T) integer for categorical emissions.

        Returns:
            Tensor of shape (B, T, K).
        """
        if self.emission == "gaussian":
            var = torch.exp(self.log_vars)  # (K, D)
            diff = obs.unsqueeze(-2) - self.means  # (B, T, K, D)
            return -0.5 * ((diff * diff) / var + self.log_vars + _LOG_2PI).sum(-1)
        table = self.log_emission_table  # (K, M)
        return table.t()[obs.long()]  # (B, T, K)

    # ------------------------------------------------------------------ inference
    def _forward_pass(self, log_b: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward recursion (DOI 10.1109/5.18626, eqs. 19-21) in log space; padded steps carry alpha forward unchanged."""
        log_a = self.log_transition
        alphas = [self.log_start + log_b[:, 0]]
        for t in range(1, log_b.shape[1]):
            prev = alphas[-1]
            new = torch.logsumexp(prev.unsqueeze(-1) + log_a, dim=-2) + log_b[:, t]
            alphas.append(torch.where(mask[:, t : t + 1], new, prev))
        log_alpha = torch.stack(alphas, dim=1)
        return log_alpha, torch.logsumexp(log_alpha[:, -1], dim=-1)

    def _backward_pass(self, log_b: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Backward recursion (DOI 10.1109/5.18626, eqs. 24-25) in log space; ``beta = 1`` from the last valid step on."""
        log_a = self.log_transition
        steps = log_b.shape[1]
        betas = [torch.zeros_like(log_b[:, -1])]
        for t in range(steps - 2, -1, -1):
            nxt = betas[-1]
            new = torch.logsumexp(log_a + (log_b[:, t + 1] + nxt).unsqueeze(-2), dim=-1)
            betas.append(torch.where(mask[:, t + 1 : t + 2], new, nxt))
        betas.reverse()
        return torch.stack(betas, dim=1)

    def forward_backward(self, obs: torch.Tensor, mask: torch.Tensor | None = None) -> HMMPosterior:
        """Run the forward-backward algorithm.

        Args:
            obs: Observations, see class docstring.
            mask: Optional (B, T) validity mask.

        Returns:
            HMMPosterior with alpha, beta, log-likelihood, gamma and xi (batch dimension always present).
        """
        obs, mask, _ = self._prepare(obs, mask)
        log_b = self.emission_log_prob(obs)
        log_alpha, loglik = self._forward_pass(log_b, mask)
        log_beta = self._backward_pass(log_b, mask)
        ll = loglik[:, None, None]
        gamma = torch.exp(log_alpha + log_beta - ll) * mask.unsqueeze(-1)
        if obs.shape[1] > 1:
            log_xi = (
                log_alpha[:, :-1].unsqueeze(-1)
                + self.log_transition
                + (log_b[:, 1:] + log_beta[:, 1:]).unsqueeze(-2)
                - ll.unsqueeze(-1)
            )
            xi = torch.exp(log_xi) * mask[:, 1:, None, None]
        else:
            xi = log_b.new_zeros(obs.shape[0], 0, self.n_states, self.n_states)
        return HMMPosterior(log_alpha, log_beta, loglik, gamma, xi)

    def log_likelihood(self, obs: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Evaluate ``log P(O | lambda)`` with the forward recursion.

        Args:
            obs: Observations, see class docstring.
            mask: Optional (B, T) validity mask.

        Returns:
            (B,) log-likelihoods, or a scalar tensor for unbatched input.
        """
        obs, mask, batched = self._prepare(obs, mask)
        _, loglik = self._forward_pass(self.emission_log_prob(obs), mask)
        return loglik if batched else loglik[0]

    def posterior_marginals(self, obs: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Posterior state probabilities ``gamma_t(i) = P(q_t = i | O)`` (DOI 10.1109/5.18626, eq. 27).

        Args:
            obs: Observations, see class docstring.
            mask: Optional (B, T) validity mask.

        Returns:
            (B, T, K) marginals (zero at padded steps), or (T, K) for unbatched input.
        """
        batched = obs.dim() == (3 if self.emission == "gaussian" else 2)
        gamma = self.forward_backward(obs, mask).gamma
        return gamma if batched else gamma[0]

    def viterbi(self, obs: torch.Tensor, mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Most likely state path (DOI 10.1109/5.18626, eqs. 32-35) in log space.

        Args:
            obs: Observations, see class docstring.
            mask: Optional (B, T) validity mask.

        Returns:
            Tuple ``(paths, log_prob)``: (B, T) long paths with ``-1`` at padded steps and (B,) joint log-probability
            ``max_q log P(q, O | lambda)``. Unbatched input drops the batch dimension.
        """
        obs, mask, batched = self._prepare(obs, mask)
        log_b = self.emission_log_prob(obs)
        log_a = self.log_transition
        bsz, steps, k = log_b.shape
        delta = self.log_start + log_b[:, 0]
        backpointers = []
        identity = torch.arange(k, device=obs.device).expand(bsz, k)
        for t in range(1, steps):
            scores = delta.unsqueeze(-1) + log_a  # (B, K_from, K_to)
            best, arg = scores.max(dim=-2)
            valid = mask[:, t : t + 1]
            delta = torch.where(valid, best + log_b[:, t], delta)
            backpointers.append(torch.where(valid, arg, identity))
        log_prob, last = delta.max(dim=-1)
        path = [last]
        for bp in reversed(backpointers):
            last = bp.gather(-1, last.unsqueeze(-1)).squeeze(-1)
            path.append(last)
        path.reverse()
        paths = torch.stack(path, dim=1).masked_fill(~mask, -1)
        if not batched:
            return paths[0], log_prob[0]
        return paths, log_prob

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Posterior state marginals, usable as soft regime features.

        Args:
            x: Observations, see class docstring.
            mask: Optional (B, T) validity mask.

        Returns:
            (B, T, K) posterior marginals (or (T, K) for unbatched input).
        """
        return self.posterior_marginals(x, mask)

    # ------------------------------------------------------------------ learning
    @torch.no_grad()
    def _kmeans_init(self, obs: torch.Tensor, mask: torch.Tensor, gen: torch.Generator | None, iters: int = 20) -> None:
        """Initialise Gaussian means/variances with k-means++ seeding and a few Lloyd steps."""
        data = obs[mask]  # (N, D)
        n = data.shape[0]
        k = self.n_states
        first = int(torch.randint(n, (1,), generator=gen).item())
        centres = [data[first]]
        for _ in range(1, k):
            dist = torch.stack([((data - c) ** 2).sum(-1) for c in centres], dim=0).min(dim=0).values
            probs = dist / dist.sum() if float(dist.sum()) > 0 else torch.full_like(dist, 1.0 / n)
            centres.append(data[int(torch.multinomial(probs.float(), 1, generator=gen).item())])
        mu = torch.stack(centres, dim=0)
        for _ in range(iters):
            assign = torch.cdist(data, mu).argmin(dim=-1)
            for j in range(k):
                members = data[assign == j]
                if members.shape[0] > 0:
                    mu[j] = members.mean(0)
        assign = torch.cdist(data, mu).argmin(dim=-1)
        var = torch.stack(
            [
                data[assign == j].var(0, unbiased=False)
                if int((assign == j).sum()) > 1
                else data.var(0, unbiased=False)
                for j in range(k)
            ]
        ).clamp_min(self.min_variance)
        self.set_parameters(means=mu, variances=var)

    @torch.no_grad()
    def fit(
        self,
        obs: torch.Tensor,
        mask: torch.Tensor | None = None,
        n_iter: int = 100,
        tol: float = 1e-6,
        init: Literal["kmeans", "random", "none"] = "kmeans",
        seed: int | None = None,
    ) -> HiddenMarkovModel:
        """Baum-Welch (EM) re-estimation (DOI 10.1109/5.18626, eqs. 40a-40c; Gaussian M-step from Section IV-D).

        Args:
            obs: Observations, see class docstring.
            mask: Optional (B, T) validity mask.
            n_iter: Maximum number of EM iterations.
            tol: Stop when the total log-likelihood improves by less than ``tol``.
            init: ``"kmeans"`` seeds Gaussian means/variances with k-means++, ``"random"`` picks random data points as
                means, ``"none"`` keeps the current parameters. Ignored for categorical emissions.
            seed: Seed for the initialisation.

        Returns:
            ``self``. ``self.history_`` holds the total log-likelihood ``sum_b log P(O_b | lambda)`` evaluated in the
            E-step of each iteration, i.e. under the parameters *before* that iteration's M-step; it is non-decreasing.
        """
        obs, mask, _ = self._prepare(obs, mask)
        gen = torch.Generator().manual_seed(seed) if seed is not None else None
        if self.emission == "gaussian" and init != "none":
            if init == "kmeans":
                self._kmeans_init(obs, mask, gen)
            elif init == "random":
                data = obs[mask]
                idx = torch.randperm(data.shape[0], generator=gen)[: self.n_states]
                self.set_parameters(means=data[idx], variances=data.var(0, unbiased=False).expand(self.n_states, -1))
            else:
                raise ConfigurationError(f"unknown init {init!r}")
        history: list[float] = []
        maskf = mask.to(obs.dtype if obs.is_floating_point() else self.start_logits.dtype)
        for _ in range(n_iter):
            post = self.forward_backward(obs, mask)
            total = float(post.log_likelihood.sum())
            history.append(total)
            gamma, xi = post.gamma, post.xi
            start = gamma[:, 0].sum(0)
            trans = xi.sum(dim=(0, 1))
            row = trans.sum(-1, keepdim=True)
            # States never left (row mass 0) keep their old transition row.
            tiny = torch.finfo(gamma.dtype).tiny
            trans = torch.where(row > 0, trans / row.clamp_min(tiny), torch.exp(self.log_transition))
            self.set_parameters(start_probs=start / start.sum(), transition=trans)
            occupancy = gamma.sum(dim=(0, 1))  # (K,)
            if self.emission == "gaussian":
                w = gamma * maskf.unsqueeze(-1)
                denom = occupancy.clamp_min(tiny).unsqueeze(-1)
                mu = torch.einsum("btk,btd->kd", w, obs) / denom
                diff = obs.unsqueeze(-2) - mu  # (B, T, K, D)
                var = torch.einsum("btk,btkd->kd", w, diff * diff) / denom
                keep = (occupancy > 0).unsqueeze(-1)
                mu = torch.where(keep, mu, self.means)
                var = torch.where(keep, var, torch.exp(self.log_vars)).clamp_min(self.min_variance)
                self.set_parameters(means=mu, variances=var)
            else:
                onehot = torch.nn.functional.one_hot(obs.long(), self.n_symbols).to(gamma.dtype)
                counts = torch.einsum("btk,btm->km", gamma, onehot)
                emis = torch.where(
                    occupancy.unsqueeze(-1) > 0,
                    counts / occupancy.clamp_min(tiny).unsqueeze(-1),
                    torch.exp(self.log_emission_table),
                )
                self.set_parameters(emission_probs=emis)
            if len(history) > 1 and history[-1] - history[-2] < tol:
                break
        self.history_ = history
        return self

    @torch.no_grad()
    def predict(self, obs: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Viterbi state labels.

        Args:
            obs: Observations, see class docstring.
            mask: Optional (B, T) validity mask.

        Returns:
            (B, T) long state paths (``-1`` at padded steps), or (T,) for unbatched input.
        """
        return self.viterbi(obs, mask)[0]

    @torch.no_grad()
    def predict_proba(self, obs: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Posterior state marginals ``P(q_t = i | O)`` (same as :meth:`posterior_marginals`)."""
        return self.posterior_marginals(obs, mask)

    @torch.no_grad()
    def score(self, obs: torch.Tensor, mask: torch.Tensor | None = None) -> float:
        """Total log-likelihood ``sum_b log P(O_b | lambda)`` of a batch."""
        return float(self.log_likelihood(obs, mask).sum())

    @torch.no_grad()
    def sample(
        self, n_steps: int, n_sequences: int = 1, generator: torch.Generator | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Draw sequences from the model.

        Args:
            n_steps: Sequence length ``T``.
            n_sequences: Number of sequences ``B``.
            generator: Optional torch generator for reproducibility.

        Returns:
            Tuple ``(observations, states)`` with shapes (B, T, D) or (B, T) and (B, T).
        """
        start = torch.exp(self.log_start)
        trans = torch.exp(self.log_transition)
        states = torch.empty(n_sequences, n_steps, dtype=torch.long)
        states[:, 0] = torch.multinomial(start.float(), n_sequences, replacement=True, generator=generator)
        for t in range(1, n_steps):
            states[:, t] = torch.multinomial(trans[states[:, t - 1]].float(), 1, generator=generator).squeeze(-1)
        if self.emission == "gaussian":
            noise = torch.randn(n_sequences, n_steps, self.n_features, generator=generator, dtype=self.means.dtype)
            obs = self.means[states] + noise * torch.exp(0.5 * self.log_vars)[states]
        else:
            probs = torch.exp(self.log_emission_table)[states].reshape(-1, self.n_symbols)
            obs = torch.multinomial(probs.float(), 1, generator=generator).reshape(n_sequences, n_steps)
        return obs, states
