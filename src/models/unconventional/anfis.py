"""ANFIS: Adaptive-Network-based Fuzzy Inference System (first-order Takagi-Sugeno).

Five layers, for ``d`` inputs with ``M_i`` membership functions each and a full grid of ``R = prod_i M_i``
rules (rule ``r`` picks one membership function per input):

1. Membership grades ``mu_{i,m}(x_i)``: Gaussian ``exp(-(x - c)^2 / (2 sigma^2))`` or generalised bell
   ``1 / (1 + |(x - c) / a|^(2b))`` (premise parameters).
2. Firing strengths ``w_r = prod_i mu_{i, m_r(i)}(x_i)`` (product T-norm).
3. Normalisation ``wbar_r = w_r / sum_s w_s``.
4. Rule outputs ``wbar_r * f_r`` with linear consequents ``f_r = p_r . x + q_r``.
5. Sum ``y = sum_r wbar_r f_r``.

Layers 2-3 are computed in log space (``wbar = softmax(sum_i log mu)``) so that far from all centres the
normalised strengths stay finite and still sum to one. Training follows the hybrid rule of the reference: in
the forward pass the premise parameters are fixed and the consequents (``y`` is linear in them) are solved by
least squares; in the backward pass the consequents are fixed and the premise parameters take a gradient step.

Reference:
    ANFIS: Adaptive-Network-based Fuzzy Inference System (1993), IEEE Transactions on Systems, Man, and
    Cybernetics 23(3), DOI 10.1109/21.256541.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from typing import cast

import torch
import torch.nn.functional as F
from torch import nn

from ...exceptions import ConfigurationError, DataError
from ...utils.registry import register_model

__all__ = ["ANFIS"]


@register_model("anfis")
class ANFIS(nn.Module):
    """First-order Takagi-Sugeno ANFIS with grid-partitioned rules (MLP-style constructor and forward).

    Deviation from the reference: :meth:`fit_hybrid` keeps the hybrid scheme (least-squares consequents in the
    forward pass) but updates the premise parameters with one Adam step per epoch instead of steepest descent
    with the paper's heuristic step-size adaptation. Adam plays the role of that adaptive step size.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int = 1,
        n_mfs: int | Sequence[int] = 3,
        mf_type: str = "gaussian",
        input_range: tuple[float, float] | Sequence[tuple[float, float]] = (-1.0, 1.0),
        output_type: str = "prediction",
    ) -> None:
        """Create the network.

        Args:
            input_dim: Number of inputs ``d``.
            output_dim: Number of outputs (each has its own consequents; premises are shared).
            n_mfs: Membership functions per input (one int for all inputs, or one per input).
            mf_type: ``'gaussian'`` or ``'bell'``.
            input_range: ``(low, high)`` used to place the initial membership functions evenly (one pair for all
                inputs or one per input); :meth:`init_from_data` can reset it from data.
            output_type: ``'prediction'`` or ``'embedding'`` (the normalised firing strengths).

        Raises:
            ConfigurationError: On invalid arguments.
        """
        super().__init__()
        if input_dim < 1 or output_dim < 1:
            raise ConfigurationError("input_dim and output_dim must be >= 1.")
        mfs = [int(n_mfs)] * input_dim if isinstance(n_mfs, int) else [int(m) for m in n_mfs]
        if len(mfs) != input_dim or min(mfs) < 1:
            raise ConfigurationError(f"n_mfs must be >= 1 for each of the {input_dim} inputs, got {n_mfs}.")
        if mf_type not in ("gaussian", "bell"):
            raise ConfigurationError(f"mf_type must be 'gaussian' or 'bell', got {mf_type!r}.")
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.n_mfs = mfs
        self.mf_type = mf_type
        self.output_type = output_type
        self.max_mfs = max(mfs)
        self.n_rules = math.prod(mfs)
        # Rule r uses membership function rule_index[r, i] of input i (full grid, last input varies fastest).
        grid = list(itertools.product(*[range(m) for m in mfs]))
        self.register_buffer("rule_index", torch.tensor(grid, dtype=torch.long))
        # Padded membership slots (inputs with fewer MFs) are never referenced by rule_index.
        self.centers = nn.Parameter(torch.zeros(input_dim, self.max_mfs))
        self.log_widths = nn.Parameter(torch.zeros(input_dim, self.max_mfs))
        self.log_shape = nn.Parameter(torch.full((input_dim, self.max_mfs), math.log(2.0)))  # bell exponent b
        self.consequents = nn.Parameter(torch.zeros(self.n_rules, input_dim + 1, output_dim))
        ranges = [tuple(input_range)] * input_dim if not isinstance(input_range[0], (tuple, list)) else input_range
        if len(ranges) != input_dim:
            raise ConfigurationError(f"Expected {input_dim} input ranges, got {len(ranges)}.")
        lows = torch.tensor([float(r[0]) for r in ranges])  # type: ignore[index]
        highs = torch.tensor([float(r[1]) for r in ranges])  # type: ignore[index]
        self._place_mfs(lows, highs)

    @torch.no_grad()
    def _place_mfs(self, lows: torch.Tensor, highs: torch.Tensor) -> None:
        """Evenly spaced centres; widths such that neighbouring membership functions cross at 0.5."""
        for i, m in enumerate(self.n_mfs):
            lo, hi = float(lows[i]), float(highs[i])
            span = max(hi - lo, 1e-6)
            spacing = span / (m - 1) if m > 1 else span
            self.centers[i, :m] = torch.linspace(lo, hi, m) if m > 1 else torch.tensor([(lo + hi) / 2])
            if self.mf_type == "gaussian":
                width = spacing / (2.0 * math.sqrt(2.0 * math.log(2.0)))
            else:
                width = spacing / 2.0  # bell: mu = 0.5 at |x - c| = a
            self.log_widths[i, :] = math.log(width)

    @torch.no_grad()
    def init_from_data(self, x: torch.Tensor) -> None:
        """Re-place the membership functions evenly over the per-input data range of ``x``."""
        self._place_mfs(x.min(dim=0).values, x.max(dim=0).values)

    def log_memberships(self, x: torch.Tensor) -> torch.Tensor:
        """Layer 1 in log space: ``log mu_{i,m}(x_i)``, shape ``(batch, input_dim, max_mfs)``."""
        u = (x.unsqueeze(-1) - self.centers) / torch.exp(self.log_widths)
        if self.mf_type == "gaussian":
            return -0.5 * u * u
        b = torch.exp(self.log_shape)
        # log(1 / (1 + (u^2)^b)) = -softplus(b log u^2); the tiny offset keeps the gradient finite at u = 0.
        return -F.softplus(b * torch.log(u * u + 1e-12))

    def memberships(self, x: torch.Tensor) -> torch.Tensor:
        """Layer 1: membership grades, shape ``(batch, input_dim, max_mfs)``."""
        return torch.exp(self.log_memberships(x))

    def log_firing_strengths(self, x: torch.Tensor) -> torch.Tensor:
        """Layer 2 in log space: ``log w_r = sum_i log mu_{i, m_r(i)}``, shape ``(batch, n_rules)``."""
        logmu = self.log_memberships(x)  # (B, d, M)
        idx = cast(torch.Tensor, self.rule_index)  # (R, d)
        gathered = logmu[:, torch.arange(self.input_dim).unsqueeze(0), idx]  # (B, R, d)
        return gathered.sum(dim=-1)

    def firing_strengths(self, x: torch.Tensor, normalized: bool = True) -> torch.Tensor:
        """Layer 2 (``normalized=False``) or layer 3 (``normalized=True``) output, shape ``(batch, n_rules)``."""
        logw = self.log_firing_strengths(x)
        return torch.softmax(logw, dim=-1) if normalized else torch.exp(logw)

    def _design(self, x: torch.Tensor, wbar: torch.Tensor) -> torch.Tensor:
        """Least-squares design matrix ``wbar_r * [x, 1]``, shape ``(batch, n_rules * (input_dim + 1))``."""
        xa = torch.cat([x, torch.ones_like(x[:, :1])], dim=1)  # (B, d+1)
        return (wbar.unsqueeze(-1) * xa.unsqueeze(1)).reshape(x.shape[0], -1)

    def _predict(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        wbar = self.firing_strengths(x)
        xa = torch.cat([x, torch.ones_like(x[:, :1])], dim=1)
        f = torch.einsum("bd,rdo->bro", xa, self.consequents)  # layer 4 consequents f_r
        return torch.einsum("br,bro->bo", wbar, f), wbar  # layer 5

    def forward(
        self,
        x: torch.Tensor,
        return_embedding: bool | None = None,
        return_sequence: bool = False,
    ) -> torch.Tensor:
        """Run the five layers.

        Args:
            x: ``(batch, input_dim)`` or ``(batch, seq, input_dim)`` (applied per step).
            return_embedding: Return the normalised firing strengths ``(batch, n_rules)`` instead of the
                prediction (``None`` follows ``output_type``).
            return_sequence: For 3-D inputs, return every step instead of the last one.

        Returns:
            ``(batch, output_dim)`` predictions or ``(batch, n_rules)`` embeddings (with a leading sequence axis
            when requested).
        """
        seq_shape = None
        if x.dim() == 3:
            seq_shape = x.shape[:2]
            x = x.reshape(-1, x.shape[-1])
        y, wbar = self._predict(x)
        use_emb = return_embedding if return_embedding is not None else (self.output_type == "embedding")
        out = wbar if use_emb else y
        if seq_shape is not None:
            out = out.reshape(*seq_shape, -1)
            if not return_sequence:
                out = out[:, -1, :]
        return out

    @torch.no_grad()
    def solve_consequents(self, x: torch.Tensor, y: torch.Tensor, ridge: float = 1e-8) -> None:
        """Forward half of the hybrid rule: least-squares consequents for fixed premises.

        Args:
            x: Inputs ``(batch, input_dim)``.
            y: Targets ``(batch, output_dim)``.
            ridge: Tikhonov term for numerical stability.
        """
        A = self._design(x, self.firing_strengths(x)).double()
        gram = A.T @ A + ridge * torch.eye(A.shape[1], dtype=A.dtype)
        sol = torch.linalg.solve(gram, A.T @ y.double())  # (R*(d+1), out)
        self.consequents.copy_(sol.reshape(self.n_rules, self.input_dim + 1, self.output_dim).to(self.consequents))

    def fit_hybrid(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        epochs: int = 100,
        lr: float = 0.01,
        init_from_data: bool = True,
    ) -> list[float]:
        """Hybrid learning: per epoch, least-squares consequents then one Adam step on the premise parameters.

        Args:
            x: Inputs ``(batch, input_dim)``.
            y: Targets ``(batch,)`` or ``(batch, output_dim)``.
            epochs: Number of hybrid epochs.
            lr: Step size for the premise parameters.
            init_from_data: Place the membership functions over the data range first.

        Returns:
            Training RMSE after the least-squares step of every epoch, plus the final RMSE.

        Raises:
            DataError: On shape mismatch.
        """
        if y.dim() == 1:
            y = y.unsqueeze(1)
        if x.dim() != 2 or x.shape[1] != self.input_dim or y.shape != (x.shape[0], self.output_dim):
            raise DataError("Expected x (batch, input_dim) and y (batch, output_dim).")
        if init_from_data:
            self.init_from_data(x)
        premise = [self.centers, self.log_widths] + ([self.log_shape] if self.mf_type == "bell" else [])
        opt = torch.optim.Adam(premise, lr=lr)
        history: list[float] = []
        for _ in range(epochs):
            self.solve_consequents(x, y)
            opt.zero_grad()
            loss = torch.mean((self._predict(x)[0] - y) ** 2)
            history.append(float(loss.detach().sqrt()))
            loss.backward()
            opt.step()
        self.solve_consequents(x, y)
        with torch.no_grad():
            history.append(float(torch.sqrt(torch.mean((self._predict(x)[0] - y) ** 2))))
        return history
