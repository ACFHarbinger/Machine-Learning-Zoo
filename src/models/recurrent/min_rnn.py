"""minGRU and minLSTM layers, blocks and sequence models.

Reference: "Were RNNs All We Needed?", 2024, arXiv:2410.01201.

Both drop the hidden-state dependence of the gates and the candidate, so the recurrence is linear in ``h``::

    minGRU:   z_t = sigmoid(W_z x_t),  h~_t = g(W_h x_t),  h_t = (1 - z_t) h_{t-1} + z_t h~_t
    minLSTM:  f_t = sigmoid(W_f x_t),  i_t = sigmoid(W_i x_t),  h~_t = g(W_h x_t),
              f'_t = f_t / (f_t + i_t),  i'_t = i_t / (f_t + i_t),  h_t = f'_t h_{t-1} + i'_t h~_t

with ``g(x) = x + 0.5`` for ``x >= 0`` and ``sigmoid(x)`` otherwise, which keeps ``h`` positive so that the
paper's log-space parallel scan applies: with ``a* = cumsum(log a)``,
``log h = a* + logcumsumexp(log b - a*)`` (:func:`parallel_scan_log`). The gates are computed in log space with
``softplus`` (``log z = -softplus(-k)``, ``log(1 - z) = -softplus(k)``; for minLSTM
``log f' = -softplus(softplus(-f) - softplus(-i))`` and ``log i' = -softplus(softplus(-i) - softplus(-f))``).
``mode="sequential"`` evaluates the same recurrences step by step and is the reference.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from ...utils.registry import register_model
from .seqmix_common import (
    FeedForward,
    MixerSequenceModel,
    PreNormResidualBlock,
    SequenceModelConfig,
    State,
    check_choice,
    resolve_device_dtype,
)

__all__ = [
    "MinGRU",
    "MinGRUConfig",
    "MinGRULayer",
    "MinLSTM",
    "MinLSTMConfig",
    "MinLSTMLayer",
    "MinRNNBlock",
    "g_activation",
    "log_g",
    "parallel_scan_log",
]

_MODES = ("parallel", "sequential")


def g_activation(x: torch.Tensor) -> torch.Tensor:
    """``g(x) = x + 0.5`` for ``x >= 0``, ``sigmoid(x)`` otherwise (continuous, strictly positive)."""
    return torch.where(x >= 0, x + 0.5, torch.sigmoid(x))


def log_g(x: torch.Tensor) -> torch.Tensor:
    """``log g(x)`` computed stably: ``log(relu(x) + 0.5)`` for ``x >= 0``, ``-softplus(-x)`` otherwise."""
    return torch.where(x >= 0, torch.log(F.relu(x) + 0.5), -F.softplus(-x))


def parallel_scan_log(
    log_coeffs: torch.Tensor, log_values: torch.Tensor, log_h0: torch.Tensor | None = None
) -> torch.Tensor:
    """Solve ``h_t = a_t h_{t-1} + b_t`` (all positive) in log space along dim 1.

    Args:
        log_coeffs: ``log a_t`` ``(B, L, D)``.
        log_values: ``log b_t`` ``(B, L, D)``.
        log_h0: Optional ``log h_0`` ``(B, D)``; a zero initial state when ``None``.

    Returns:
        ``h (B, L, D)``.
    """
    a_star = torch.cumsum(log_coeffs, dim=1)
    if log_h0 is not None:
        a_star = F.pad(a_star, (0, 0, 1, 0))
        log_values = torch.cat([log_h0.unsqueeze(1), log_values], dim=1)
    log_h = a_star + torch.logcumsumexp(log_values - a_star, dim=1)
    h = torch.exp(log_h)
    return h[:, 1:] if log_h0 is not None else h


class _MinRNNLayer(nn.Module):
    """Shared plumbing: input projection to gates/candidate, optional output projection, step API."""

    n_proj: int = 2

    def __init__(self, d_model: int, expansion_factor: float = 1.0, mode: str = "parallel") -> None:
        super().__init__()
        self.mode = check_choice("mode", mode, _MODES)
        self.d_model = d_model
        self.dim_inner = max(int(d_model * expansion_factor), 1)
        self.proj = nn.Linear(d_model, self.n_proj * self.dim_inner)
        self.to_out: nn.Module = (
            nn.Linear(self.dim_inner, d_model, bias=False) if self.dim_inner != d_model else nn.Identity()
        )

    def _scan(self, pre: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def _update(self, pre_t: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def hidden(self, x: torch.Tensor, mode: str | None = None) -> torch.Tensor:
        """Return the hidden states ``h (B, L, dim_inner)`` (before the output projection)."""
        mode = check_choice("mode", mode or self.mode, _MODES)
        pre = self.proj(x)
        if mode == "parallel":
            return self._scan(pre)
        h = pre.new_zeros(pre.shape[0], self.dim_inner)
        outs = []
        for t in range(pre.shape[1]):
            h = self._update(pre[:, t], h)
            outs.append(h)
        return torch.stack(outs, dim=1)

    def forward(self, x: torch.Tensor, mode: str | None = None) -> torch.Tensor:
        """Mix ``(B, L, d)`` along time; ``mode`` overrides ``"parallel"`` / ``"sequential"``."""
        return self.to_out(self.hidden(x, mode))

    def init_state(self, batch: int, device: torch.device | None = None, dtype: torch.dtype | None = None) -> State:
        """Return ``(h,)`` zeros ``(B, dim_inner)``."""
        device, dtype = resolve_device_dtype(self, device, dtype)
        return (torch.zeros(batch, self.dim_inner, device=device, dtype=dtype),)

    def step(self, x_t: torch.Tensor, state: State) -> tuple[torch.Tensor, State]:
        """Advance one token: ``x_t (B, d)`` -> ``(y_t (B, d), (h_t,))``. ``h`` must stay non-negative."""
        h = self._update(self.proj(x_t), state[0])
        return self.to_out(h), (h,)


class MinGRULayer(_MinRNNLayer):
    """minGRU token mixer: ``h_t = (1 - z_t) h_{t-1} + z_t g(W_h x_t)`` with ``z_t = sigmoid(W_z x_t)``."""

    n_proj = 2

    def __init__(self, d_model: int, expansion_factor: float = 1.0, mode: str = "parallel") -> None:
        """Initialise the layer.

        Args:
            d_model: Input/output width.
            expansion_factor: Hidden width multiplier (an output projection is added when it is not 1).
            mode: ``"parallel"`` (log-space scan) or ``"sequential"`` (reference loop).
        """
        super().__init__(d_model, expansion_factor, mode)

    def _scan(self, pre: torch.Tensor) -> torch.Tensor:
        hidden, gate = pre.chunk(2, dim=-1)
        log_coeffs = -F.softplus(gate)  # log(1 - z)
        log_z = -F.softplus(-gate)  # log z
        return parallel_scan_log(log_coeffs, log_z + log_g(hidden))

    def _update(self, pre_t: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        hidden, gate = pre_t.chunk(2, dim=-1)
        z = torch.sigmoid(gate)
        return (1 - z) * h + z * g_activation(hidden)


class MinLSTMLayer(_MinRNNLayer):
    """minLSTM token mixer with length-normalised forget/input gates ``f' = f/(f+i)``, ``i' = i/(f+i)``."""

    n_proj = 3

    def __init__(self, d_model: int, expansion_factor: float = 1.0, mode: str = "parallel") -> None:
        """Initialise the layer.

        Args:
            d_model: Input/output width.
            expansion_factor: Hidden width multiplier (an output projection is added when it is not 1).
            mode: ``"parallel"`` (log-space scan) or ``"sequential"`` (reference loop).
        """
        super().__init__(d_model, expansion_factor, mode)

    def _scan(self, pre: torch.Tensor) -> torch.Tensor:
        hidden, f_pre, i_pre = pre.chunk(3, dim=-1)
        diff = F.softplus(-f_pre) - F.softplus(-i_pre)
        log_f = -F.softplus(diff)
        log_i = -F.softplus(-diff)
        return parallel_scan_log(log_f, log_i + log_g(hidden))

    def _update(self, pre_t: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        hidden, f_pre, i_pre = pre_t.chunk(3, dim=-1)
        f = torch.sigmoid(f_pre)
        i = torch.sigmoid(i_pre)
        total = f + i
        return (f / total) * h + (i / total) * g_activation(hidden)


class MinRNNBlock(PreNormResidualBlock):
    """``x + minRNN(LN(x))`` then ``x + MLP(LN(x))``, with ``cell`` = ``"gru"`` or ``"lstm"``."""

    def __init__(
        self,
        d_model: int,
        cell: str = "gru",
        expansion_factor: float = 1.0,
        ffn_mult: int = 4,
        dropout: float = 0.0,
        mode: str = "parallel",
    ) -> None:
        """Initialise the block.

        Args:
            d_model: Residual width.
            cell: ``"gru"`` (minGRU) or ``"lstm"`` (minLSTM).
            expansion_factor: Recurrent width multiplier.
            ffn_mult: MLP width multiplier.
            dropout: Residual-branch dropout.
            mode: ``"parallel"`` or ``"sequential"``.
        """
        check_choice("cell", cell, ("gru", "lstm"))
        layer_cls = MinGRULayer if cell == "gru" else MinLSTMLayer
        super().__init__(
            d_model,
            mixer=layer_cls(d_model, expansion_factor, mode),
            ffn=FeedForward(d_model, ffn_mult * d_model),
            dropout=dropout,
            norm="layer",
        )


@dataclass
class MinGRUConfig(SequenceModelConfig):
    """Config for :class:`MinGRU` (see :class:`SequenceModelConfig` for the shared fields).

    Attributes:
        expansion_factor: Recurrent width multiplier.
        ffn_mult: MLP width multiplier.
        mode: ``"parallel" | "sequential"``.
    """

    expansion_factor: float = 1.0
    ffn_mult: int = 4
    mode: str = "parallel"


@dataclass
class MinLSTMConfig(MinGRUConfig):
    """Config for :class:`MinLSTM` (same fields as :class:`MinGRUConfig`)."""


@register_model("mingru")
class MinGRU(MixerSequenceModel):
    """minGRU sequence model: stacked pre-norm minGRU + MLP blocks behind the LSTM contract."""

    cell = "gru"

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        n_layers: int,
        output_dim: int,
        dropout: float = 0.0,
        output_type: str = "prediction",
        expansion_factor: float = 1.0,
        ffn_mult: int = 4,
        mode: str = "parallel",
    ) -> None:
        """Initialise the model.

        Args:
            input_dim: Features per time step.
            hidden_dim: Residual width.
            n_layers: Number of blocks.
            output_dim: Prediction head width.
            dropout: Residual-branch dropout.
            output_type: ``"prediction"`` or ``"embedding"``.
            expansion_factor: Recurrent width multiplier.
            ffn_mult: MLP width multiplier.
            mode: ``"parallel" | "sequential"``.
        """
        cell = self.cell
        super().__init__(
            input_dim,
            hidden_dim,
            n_layers,
            output_dim,
            dropout,
            output_type,
            block_factory=lambda _i: MinRNNBlock(hidden_dim, cell, expansion_factor, ffn_mult, dropout, mode),
        )


@register_model("minlstm")
class MinLSTM(MinGRU):
    """minLSTM sequence model: stacked pre-norm minLSTM + MLP blocks behind the LSTM contract."""

    cell = "lstm"
