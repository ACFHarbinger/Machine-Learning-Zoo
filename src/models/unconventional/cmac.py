"""CMAC: Cerebellar Model Articulation Controller (tile coding with an LMS-trained weight table).

The input space ``[low, high]^d`` is covered by ``n_tilings`` overlapping grids (tilings) of ``n_bins`` cells
per dimension; tiling ``t`` is displaced by ``t / n_tilings`` of a cell (``'uniform'``: the same shift along
every dimension, as in the reference; ``'asymmetric'``: shift ``t * (1, 3, 5, ...) / n_tilings`` per
dimension, which avoids diagonal artefacts). An input activates exactly one cell per tiling, i.e. exactly
``n_tilings`` weights, and the output is their sum. Nearby inputs share many cells, which gives local
generalisation; more tilings give a finer effective resolution at the same cell size.

Optionally each tiling's cells are *hashed* into a table of ``hash_size`` entries (the reference's memory
reduction). Every tiling owns its own sub-table, so hashing collisions only happen within a tiling and the
``n_tilings`` active weights are always distinct.

Training is the LMS (Widrow-Hoff) rule ``w_a += lr / n_tilings * (y - y_hat)`` on the active weights ``a``.

Reference:
    A New Approach to Manipulator Control: The Cerebellar Model Articulation Controller (CMAC) (1975),
    Journal of Dynamic Systems, Measurement, and Control 97(3), DOI 10.1115/1.3426922.
"""

from __future__ import annotations

from typing import cast

import numpy as np
import torch
from torch import nn

from ...exceptions import ConfigurationError, DataError
from ...utils.registry import register_model

__all__ = ["CMAC"]


@register_model("cmac")
class CMAC(nn.Module):
    """CMAC function approximator with optional hashing (MLP-style constructor and forward)."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int = 1,
        n_tilings: int = 8,
        n_bins: int = 10,
        input_low: float | list[float] = 0.0,
        input_high: float | list[float] = 1.0,
        offsets: str = "uniform",
        hash_size: int | None = None,
        seed: int = 0,
        output_type: str = "prediction",
    ) -> None:
        """Create the CMAC.

        Args:
            input_dim: Number of inputs ``d``.
            output_dim: Number of outputs.
            n_tilings: Number of offset tilings (= active weights per input).
            n_bins: Cells per dimension of each tiling (the cell width is ``(high - low) / n_bins``).
            input_low: Lower input bound (scalar or per dimension); inputs are clipped to the box.
            input_high: Upper input bound (scalar or per dimension).
            offsets: ``'uniform'`` (diagonal displacement) or ``'asymmetric'`` (odd-number displacement).
            hash_size: Entries per tiling sub-table; ``None`` stores every cell (no hashing).
            seed: Seed of the hash function's random multipliers.
            output_type: ``'prediction'`` or ``'embedding'`` (per-tiling contributions).

        Raises:
            ConfigurationError: On invalid arguments.
        """
        super().__init__()
        if input_dim < 1 or output_dim < 1 or n_tilings < 1 or n_bins < 1:
            raise ConfigurationError("input_dim, output_dim, n_tilings and n_bins must be >= 1.")
        if offsets not in ("uniform", "asymmetric"):
            raise ConfigurationError(f"offsets must be 'uniform' or 'asymmetric', got {offsets!r}.")
        if hash_size is not None and hash_size < 1:
            raise ConfigurationError(f"hash_size must be >= 1, got {hash_size}.")
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.n_tilings = int(n_tilings)
        self.n_bins = int(n_bins)
        self.output_type = output_type
        self.hash_size = hash_size
        low = torch.as_tensor(input_low, dtype=torch.float64).expand(input_dim).clone()
        high = torch.as_tensor(input_high, dtype=torch.float64).expand(input_dim).clone()
        if torch.any(high <= low):
            raise ConfigurationError("input_high must exceed input_low in every dimension.")
        self.register_buffer("low", low)
        self.register_buffer("width", (high - low) / n_bins)
        t = torch.arange(n_tilings, dtype=torch.float64).unsqueeze(1)
        disp = torch.ones(input_dim, dtype=torch.float64) if offsets == "uniform" else 2.0 * torch.arange(input_dim) + 1
        # Offsets in units of a cell, in [0, 1).
        self.register_buffer("offsets", torch.remainder(t * disp.unsqueeze(0) / n_tilings, 1.0))
        # One extra cell per dimension so that shifted tilings still cover the whole box.
        self.cells_per_dim = n_bins + 1
        self.register_buffer("strides", self.cells_per_dim ** torch.arange(input_dim, dtype=torch.long))
        n_cells = self.cells_per_dim**input_dim
        self.table_size = int(hash_size) if hash_size is not None else int(n_cells)
        rng = np.random.default_rng(seed)
        self.register_buffer("hash_mult", torch.from_numpy(rng.integers(1, 2**31 - 1, size=input_dim)).long())
        self.weights = nn.Parameter(torch.zeros(self.n_tilings * self.table_size, output_dim))

    def active_indices(self, x: torch.Tensor) -> torch.Tensor:
        """Indices of the active weights (one per tiling), shape ``(batch, n_tilings)``.

        Args:
            x: Inputs of shape ``(batch, input_dim)``.

        Returns:
            Long tensor; entry ``[b, t]`` lies in tiling ``t``'s sub-table ``[t * table_size, (t + 1) * table_size)``.
        """
        if x.dim() != 2 or x.shape[1] != self.input_dim:
            raise DataError(f"Expected inputs of shape (batch, {self.input_dim}), got {tuple(x.shape)}.")
        low = cast(torch.Tensor, self.low)
        width = cast(torch.Tensor, self.width)
        u = torch.clamp((x.double() - low) / width, 0.0, float(self.n_bins) - 1e-9)  # (B, d) in cell units
        coords = torch.floor(u.unsqueeze(1) + cast(torch.Tensor, self.offsets).unsqueeze(0)).long()  # (B, T, d)
        if self.hash_size is None:
            local = (coords * cast(torch.Tensor, self.strides)).sum(dim=-1)
        else:
            mixed = (coords * cast(torch.Tensor, self.hash_mult)).sum(dim=-1)
            local = torch.remainder(mixed ^ (mixed >> 15), self.hash_size)
        base = torch.arange(self.n_tilings, device=x.device).unsqueeze(0) * self.table_size
        return local + base

    def association(self, x: torch.Tensor) -> torch.Tensor:
        """Binary association vector, shape ``(batch, n_tilings * table_size)`` (dense; for small tables)."""
        idx = self.active_indices(x)
        a = torch.zeros(x.shape[0], self.weights.shape[0], dtype=self.weights.dtype, device=x.device)
        return a.scatter_(1, idx, 1.0)

    def forward(
        self,
        x: torch.Tensor,
        return_embedding: bool | None = None,
        return_sequence: bool = False,
    ) -> torch.Tensor:
        """Sum the active weights.

        Args:
            x: ``(batch, input_dim)`` or ``(batch, seq, input_dim)`` (applied per step).
            return_embedding: Return the per-tiling contributions ``(batch, n_tilings * output_dim)``
                (``None`` follows ``output_type``).
            return_sequence: For 3-D inputs, return every step instead of the last one.

        Returns:
            ``(batch, output_dim)`` predictions or embeddings (with a sequence axis when requested).
        """
        seq_shape = None
        if x.dim() == 3:
            seq_shape = x.shape[:2]
            x = x.reshape(-1, x.shape[-1])
        contrib = self.weights[self.active_indices(x)]  # (B, T, out)
        use_emb = return_embedding if return_embedding is not None else (self.output_type == "embedding")
        out = contrib.reshape(x.shape[0], -1) if use_emb else contrib.sum(dim=1)
        if seq_shape is not None:
            out = out.reshape(*seq_shape, -1)
            if not return_sequence:
                out = out[:, -1, :]
        return out

    @torch.no_grad()
    def fit_lms(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        epochs: int = 10,
        lr: float = 0.5,
        shuffle_seed: int | None = 0,
    ) -> list[float]:
        """Online LMS training: one sample at a time, ``w_a += lr / n_tilings * (y - y_hat)``.

        Args:
            x: Inputs ``(n, input_dim)``.
            y: Targets ``(n,)`` or ``(n, output_dim)``.
            epochs: Passes over the data.
            lr: LMS step size in ``(0, 2)`` (1 = correct the whole error of the current sample).
            shuffle_seed: Seed of the per-epoch sample order; ``None`` keeps the given order.

        Returns:
            Training RMSE after each epoch.

        Raises:
            DataError: On shape mismatch.
        """
        if y.dim() == 1:
            y = y.unsqueeze(1)
        if y.shape != (x.shape[0], self.output_dim):
            raise DataError("Expected y of shape (n,) or (n, output_dim).")
        idx_all = self.active_indices(x)
        w = self.weights.data
        y = y.to(w.dtype)
        gen = torch.Generator().manual_seed(shuffle_seed) if shuffle_seed is not None else None
        step = lr / self.n_tilings
        history: list[float] = []
        for _ in range(epochs):
            order = torch.randperm(x.shape[0], generator=gen) if gen is not None else torch.arange(x.shape[0])
            for i in order.tolist():
                idx = idx_all[i]
                err = y[i] - w[idx].sum(dim=0)
                w[idx] += step * err
            history.append(float(torch.sqrt(torch.mean((w[idx_all].sum(dim=1) - y) ** 2))))
        return history
