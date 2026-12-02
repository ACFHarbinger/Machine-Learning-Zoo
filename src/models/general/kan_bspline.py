"""Kolmogorov-Arnold Network (KAN) with learnable B-spline edge activations.

A KAN layer with ``n_in`` inputs and ``n_out`` outputs puts a learnable univariate function on every edge::

    phi_ij(x) = w_b[i, j] * silu(x) + w_s[i, j] * sum_g c[i, j, g] * B_g(x)        y_j = sum_i phi_ij(x_i)

``B_g`` are the ``G + k`` B-splines of order ``k`` on a uniform grid of ``G`` intervals over ``grid_range``,
extended by ``k`` knots on each side, evaluated with the Cox-de Boor recursion. Nodes only sum. Two grid
operations follow the reference:

* :meth:`BSplineKANLayer.update_grid` moves the grid to the range (or quantiles) of observed inputs and refits
  the coefficients by least squares so the edge functions are kept.
* *Grid extension* (:meth:`BSplineKAN.extend_grid`) replaces a coarse grid by a finer one, fitting the fine
  coefficients to the coarse spline by least squares, so a trained small model initialises a larger one.

The paper trains with LBFGS; :meth:`BSplineKAN.fit_lbfgs` is a small helper for that.

Reference:
    KAN: Kolmogorov-Arnold Networks (2024), arXiv:2404.19756.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import cast

import torch
import torch.nn.functional as F
from torch import nn

from ...exceptions import ConfigurationError, DataError
from ...utils.registry import register_model

__all__ = ["BSplineKAN", "BSplineKANLayer", "b_spline_basis", "make_extended_grid"]


def make_extended_grid(
    n_in: int, grid_size: int, spline_order: int, low: torch.Tensor | float, high: torch.Tensor | float
) -> torch.Tensor:
    """Uniform knot vectors per input, extended by ``spline_order`` knots on each side.

    Args:
        n_in: Number of inputs (one knot vector each).
        grid_size: Number of grid intervals ``G`` inside ``[low, high]``.
        spline_order: Spline order ``k``.
        low: Lower grid bound, scalar or shape ``(n_in,)``.
        high: Upper grid bound, scalar or shape ``(n_in,)``.

    Returns:
        Knots of shape ``(n_in, G + 2k + 1)``.
    """
    lo = torch.as_tensor(low, dtype=torch.float32).expand(n_in).reshape(n_in, 1)
    hi = torch.as_tensor(high, dtype=torch.float32).expand(n_in).reshape(n_in, 1)
    h = (hi - lo) / grid_size
    steps = torch.arange(-spline_order, grid_size + spline_order + 1, dtype=torch.float32).reshape(1, -1)
    return lo + steps * h


def b_spline_basis(x: torch.Tensor, grid: torch.Tensor, spline_order: int) -> torch.Tensor:
    """Evaluate all B-spline basis functions with the Cox-de Boor recursion.

    ``B_{g,0}(x) = 1[t_g <= x < t_{g+1}]`` and
    ``B_{g,p}(x) = (x - t_g) / (t_{g+p} - t_g) B_{g,p-1}(x) + (t_{g+p+1} - x) / (t_{g+p+1} - t_{g+1}) B_{g+1,p-1}(x)``.

    Args:
        x: Inputs of shape ``(batch, n_in)``.
        grid: Knots of shape ``(n_in, n_knots)``.
        spline_order: Spline order ``k`` (0 = piecewise constant, 3 = cubic).

    Returns:
        Basis values of shape ``(batch, n_in, n_knots - 1 - k)``. On ``[t_k, t_{n_knots-1-k})`` they sum to 1.
    """
    xg = x.unsqueeze(-1)  # (B, n_in, 1)
    t = grid.unsqueeze(0)  # (1, n_in, n_knots)
    basis = ((xg >= t[..., :-1]) & (xg < t[..., 1:])).to(x.dtype)
    for p in range(1, spline_order + 1):
        left = (xg - t[..., : -(p + 1)]) / (t[..., p:-1] - t[..., : -(p + 1)])
        right = (t[..., p + 1 :] - xg) / (t[..., p + 1 :] - t[..., 1:-p])
        basis = left * basis[..., :-1] + right * basis[..., 1:]
    return basis


class BSplineKANLayer(nn.Module):
    """One KAN layer: ``n_in * n_out`` learnable edge functions (SiLU base + B-spline), summed per output."""

    def __init__(
        self,
        n_in: int,
        n_out: int,
        grid_size: int = 5,
        spline_order: int = 3,
        grid_range: tuple[float, float] = (-1.0, 1.0),
        noise_scale: float = 0.1,
        scale_base: float = 1.0,
        scale_spline: float = 1.0,
    ) -> None:
        """Create the layer.

        Args:
            n_in: Number of inputs.
            n_out: Number of outputs.
            grid_size: Grid intervals ``G``.
            spline_order: Spline order ``k``.
            grid_range: Initial ``(low, high)`` grid range for every input.
            noise_scale: Std of the initial spline values (coefficients are fitted to that noise).
            scale_base: Initial scale of the SiLU base branch (multiplied by ``1 / sqrt(n_in)``).
            scale_spline: Initial scale of the spline branch.

        Raises:
            ConfigurationError: On invalid sizes.
        """
        super().__init__()
        if n_in < 1 or n_out < 1 or grid_size < 1 or spline_order < 0:
            raise ConfigurationError("Need n_in, n_out, grid_size >= 1 and spline_order >= 0.")
        if not grid_range[1] > grid_range[0]:
            raise ConfigurationError(f"grid_range must be increasing, got {grid_range}.")
        self.n_in = int(n_in)
        self.n_out = int(n_out)
        self.grid_size = int(grid_size)
        self.spline_order = int(spline_order)
        self.register_buffer("grid", make_extended_grid(n_in, grid_size, spline_order, grid_range[0], grid_range[1]))
        self.coef = nn.Parameter(torch.zeros(n_in, n_out, grid_size + spline_order))
        self.scale_base = nn.Parameter(torch.full((n_in, n_out), scale_base / n_in**0.5))
        self.scale_spline = nn.Parameter(torch.full((n_in, n_out), float(scale_spline)))
        if noise_scale > 0:
            with torch.no_grad():
                pts = self.grid[:, spline_order:-spline_order].T if spline_order > 0 else self.grid.T  # (G+1, n_in)
                noise = (torch.rand(pts.shape[0], n_in, n_out) - 0.5) * noise_scale / grid_size
                self.coef.copy_(self.curve_to_coef(pts, noise, self.grid))

    @property
    def n_basis(self) -> int:
        """Number of B-splines per edge, ``G + k``."""
        return self.grid_size + self.spline_order

    def basis(self, x: torch.Tensor) -> torch.Tensor:
        """B-spline basis of the current grid, shape ``(batch, n_in, G + k)``."""
        return b_spline_basis(x, cast(torch.Tensor, self.grid), self.spline_order)

    def curve_to_coef(self, x: torch.Tensor, values: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
        """Least-squares spline coefficients reproducing ``values`` at ``x`` on ``grid``.

        Args:
            x: Sample points, shape ``(batch, n_in)``.
            values: Target edge values, shape ``(batch, n_in, n_out)``.
            grid: Knots, shape ``(n_in, n_knots)``.

        Returns:
            Coefficients of shape ``(n_in, n_out, n_knots - 1 - k)``.
        """
        B = b_spline_basis(x, grid, self.spline_order).permute(1, 0, 2)  # (n_in, batch, n_basis)
        rhs = values.permute(1, 0, 2)  # (n_in, batch, n_out)
        # Small ridge term keeps the system well posed when a basis function has no samples.
        gram = B.transpose(1, 2) @ B + 1e-8 * torch.eye(B.shape[-1], dtype=B.dtype)
        sol = torch.linalg.solve(gram, B.transpose(1, 2) @ rhs)  # (n_in, n_basis, n_out)
        return sol.permute(0, 2, 1).contiguous()

    def spline(self, x: torch.Tensor) -> torch.Tensor:
        """Spline branch per edge (without ``scale_spline``), shape ``(batch, n_in, n_out)``."""
        return torch.einsum("big,iog->bio", self.basis(x), self.coef)

    def edge_activations(self, x: torch.Tensor) -> torch.Tensor:
        """Values of every edge function ``phi_ij(x_i)``, shape ``(batch, n_in, n_out)``."""
        base = F.silu(x).unsqueeze(-1) * self.scale_base
        return base + self.scale_spline * self.spline(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Sum the edge functions over inputs.

        Args:
            x: Inputs of shape ``(batch, n_in)``.

        Returns:
            Outputs of shape ``(batch, n_out)``.
        """
        return self.edge_activations(x).sum(dim=1)

    @torch.no_grad()
    def update_grid(self, x: torch.Tensor, grid_size: int | None = None, grid_eps: float = 1.0) -> None:
        """Move (and optionally resize) the grid to the observed inputs and refit the coefficients.

        The new grid mixes a uniform grid over ``[min(x), max(x)]`` (weight ``grid_eps``) with a grid at the
        sample quantiles (weight ``1 - grid_eps``). The spline branch is refitted by least squares on ``x``, so
        the layer's function is preserved on the data.

        Args:
            x: Inputs of shape ``(batch, n_in)``; at least ``G + k`` distinct rows are recommended.
            grid_size: New number of intervals (``None`` keeps ``G``). Larger values perform grid extension.
            grid_eps: 1 = uniform grid, 0 = quantile (data-adaptive) grid.

        Raises:
            DataError: If ``x`` has the wrong shape.
        """
        if x.dim() != 2 or x.shape[1] != self.n_in:
            raise DataError(f"Expected inputs of shape (batch, {self.n_in}), got {tuple(x.shape)}.")
        new_g = self.grid_size if grid_size is None else int(grid_size)
        k = self.spline_order
        old_values = self.spline(x)  # (B, n_in, n_out)
        xs = torch.sort(x, dim=0).values
        lo, hi = xs[0], xs[-1]
        span = torch.clamp(hi - lo, min=1e-4)
        hi = lo + span
        uniform = make_extended_grid(self.n_in, new_g, k, lo, hi)
        q_idx = torch.linspace(0, x.shape[0] - 1, new_g + 1).round().long()
        adaptive_core = xs[q_idx].T  # (n_in, G'+1)
        core = grid_eps * uniform[:, k : k + new_g + 1] + (1.0 - grid_eps) * adaptive_core
        h = span.unsqueeze(1) / new_g
        # Repeated sample values give repeated quantile knots, i.e. zero-width intervals that make the
        # Cox-de Boor denominators vanish. Enforce a minimum knot gap so the grid is strictly increasing.
        ramp = torch.arange(new_g + 1, dtype=x.dtype).unsqueeze(0) * (1e-3 * h)
        core = torch.cummax(core - ramp, dim=1).values + ramp
        left = core[:, :1] - h * torch.arange(k, 0, -1, dtype=x.dtype).unsqueeze(0)
        right = core[:, -1:] + h * torch.arange(1, k + 1, dtype=x.dtype).unsqueeze(0)
        new_grid = torch.cat([left, core, right], dim=1)
        new_coef = self.curve_to_coef(x, old_values, new_grid)
        self.grid = new_grid
        self.grid_size = new_g
        self.coef = nn.Parameter(new_coef)


@register_model("kan_bspline")
class BSplineKAN(nn.Module):
    """Kolmogorov-Arnold Network: a stack of :class:`BSplineKANLayer` (MLP-style constructor and forward).

    The last layer is the ``head``; ``backbone`` holds the hidden layers, whose output is the embedding.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: list[int],
        output_dim: int,
        grid_size: int = 5,
        spline_order: int = 3,
        grid_range: tuple[float, float] = (-1.0, 1.0),
        noise_scale: float = 0.1,
        output_type: str = "prediction",
    ) -> None:
        """Create the network.

        Args:
            input_dim: Number of input features.
            hidden_dims: Widths of the hidden KAN layers (may be empty).
            output_dim: Number of outputs.
            grid_size: Grid intervals ``G`` of every layer.
            spline_order: Spline order ``k``.
            grid_range: Initial grid range of every layer.
            noise_scale: Initial spline noise.
            output_type: ``'prediction'`` or ``'embedding'``.
        """
        super().__init__()
        self.output_type = output_type
        self.widths = [int(input_dim), *[int(h) for h in hidden_dims], int(output_dim)]
        layers = [
            BSplineKANLayer(a, b, grid_size, spline_order, grid_range, noise_scale)
            for a, b in zip(self.widths[:-1], self.widths[1:])
        ]
        self.backbone = nn.ModuleList(layers[:-1])
        self.head = layers[-1]

    @property
    def layers(self) -> list[BSplineKANLayer]:
        """All layers in order (hidden layers, then the head)."""
        return [*cast(Sequence[BSplineKANLayer], self.backbone), self.head]

    def _embed(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.backbone:
            x = layer(x)
        return x

    def forward(
        self,
        x: torch.Tensor,
        return_embedding: bool | None = None,
        return_sequence: bool = False,
    ) -> torch.Tensor:
        """Run the network.

        Args:
            x: ``(batch, features)`` or ``(batch, seq, features)`` (applied per step).
            return_embedding: Return the last hidden layer's output instead of the prediction
                (``None`` follows ``output_type``).
            return_sequence: For 3-D inputs, return every step instead of the last one.

        Returns:
            Predictions ``(batch, output_dim)`` or embeddings; with a sequence ``(batch, seq, ...)``.
        """
        seq_shape = None
        if x.dim() == 3:
            seq_shape = x.shape[:2]
            x = x.reshape(-1, x.shape[-1])
        emb = self._embed(x)
        use_emb = return_embedding if return_embedding is not None else (self.output_type == "embedding")
        out = emb if use_emb else self.head(emb)
        if seq_shape is not None:
            out = out.reshape(*seq_shape, -1)
            if not return_sequence:
                out = out[:, -1, :]
        return out

    @torch.no_grad()
    def update_grid(self, x: torch.Tensor, grid_size: int | None = None, grid_eps: float = 1.0) -> None:
        """Update every layer's grid to the activations produced by ``x`` (see :meth:`BSplineKANLayer.update_grid`).

        Args:
            x: Network inputs, shape ``(batch, input_dim)``.
            grid_size: Optional new grid size for every layer.
            grid_eps: 1 = uniform grid, 0 = quantile grid.
        """
        h = x
        for layer in self.layers:
            layer.update_grid(h, grid_size=grid_size, grid_eps=grid_eps)
            h = layer(h)

    def extend_grid(self, x: torch.Tensor, grid_size: int, grid_eps: float = 1.0) -> None:
        """Grid extension: refine every layer to ``grid_size`` intervals while preserving the function on ``x``.

        Args:
            x: Network inputs used as least-squares sample points, shape ``(batch, input_dim)``.
            grid_size: New (normally larger) number of grid intervals.
            grid_eps: 1 = uniform grid, 0 = quantile grid.
        """
        self.update_grid(x, grid_size=grid_size, grid_eps=grid_eps)

    def regularization_loss(
        self, x: torch.Tensor, lambda_l1: float = 1.0, lambda_entropy: float = 2.0
    ) -> torch.Tensor:
        """Sparsification penalty of the reference: L1 norms of edge activations plus their entropy.

        Args:
            x: Network inputs, shape ``(batch, input_dim)``.
            lambda_l1: Weight of the L1 term.
            lambda_entropy: Weight of the entropy term.

        Returns:
            A scalar tensor.
        """
        total = x.new_zeros(())
        h = x
        for layer in self.layers:
            acts = layer.edge_activations(h)
            l1 = acts.abs().mean(dim=0)  # (n_in, n_out)
            s = l1.sum()
            p = l1 / (s + 1e-12)
            total = total + lambda_l1 * s - lambda_entropy * (p * torch.log(p + 1e-12)).sum()
            h = acts.sum(dim=1)
        return total

    def fit_lbfgs(
        self, x: torch.Tensor, y: torch.Tensor, steps: int = 50, lr: float = 1.0, lamb: float = 0.0
    ) -> list[float]:
        """Train with full-batch LBFGS on the mean squared error (plus optional regularisation).

        Args:
            x: Inputs ``(batch, input_dim)``.
            y: Targets ``(batch, output_dim)``.
            steps: LBFGS outer steps.
            lr: LBFGS learning rate.
            lamb: Weight of :meth:`regularization_loss` (0 disables it).

        Returns:
            Training RMSE after every step.
        """
        opt = torch.optim.LBFGS(
            self.parameters(), lr=lr, history_size=10, line_search_fn="strong_wolfe", tolerance_grad=1e-32,
            tolerance_change=1e-32,
        )
        history: list[float] = []

        def closure() -> torch.Tensor:
            opt.zero_grad()
            loss = torch.mean((self(x, return_embedding=False) - y) ** 2)
            if lamb > 0:
                loss = loss + lamb * self.regularization_loss(x)
            loss.backward()
            return loss

        for _ in range(steps):
            opt.step(closure)
            with torch.no_grad():
                history.append(float(torch.sqrt(torch.mean((self(x, return_embedding=False) - y) ** 2))))
        return history
