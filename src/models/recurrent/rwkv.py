"""RWKV-4 time-mix / channel-mix blocks and sequence model.

Reference: "RWKV: Reinventing RNNs for the Transformer Era", 2023, arXiv:2305.13048.

Time-mix (token mixer). With token shift ``x'_t = mu * x_t + (1 - mu) * x_{t-1}`` for each of ``r, k, v``::

    wkv_t = (sum_{i<t} e^{-(t-1-i) w + k_i} v_i + e^{u + k_t} v_t)
            / (sum_{i<t} e^{-(t-1-i) w + k_i}     + e^{u + k_t})
    o_t   = W_o (sigmoid(r_t) * wkv_t)

with a learned per-channel decay ``w = exp(time_decay) > 0`` and a current-token bonus ``u = time_first``.
Channel-mix (FFN): ``sigmoid(r'_t) * W_v max(k'_t, 0)^2`` on token-shifted inputs.

The WKV operator is evaluated in a numerically stable log-space form, three ways that agree exactly:

* :func:`wkv_parallel` -- O(L^2) masked softmax over ``log``-weights (parallel training form).
* :func:`wkv_scan` -- the RWKV-4 kernel recurrence over ``(a, b, p)`` with a running maximum exponent ``p``
  (O(L) time, O(1) state).
* :func:`wkv_step` -- one step of that recurrence (O(1) RNN inference).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from ...utils.registry import register_model
from .seqmix_common import (
    MixerSequenceModel,
    PreNormResidualBlock,
    SequenceModelConfig,
    State,
    check_choice,
    resolve_device_dtype,
)

__all__ = [
    "RWKV",
    "RWKVBlock",
    "RWKVChannelMix",
    "RWKVConfig",
    "RWKVTimeMix",
    "wkv_parallel",
    "wkv_scan",
    "wkv_step",
]

_NEG_BIG = -1e38  # initial running-max exponent used by the reference RWKV-4 kernel


def wkv_parallel(w: torch.Tensor, u: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """WKV for a whole sequence as a masked softmax in log space (zero initial state).

    Args:
        w: Positive per-channel decay ``(C,)``.
        u: Per-channel current-token bonus ``(C,)``.
        k: Keys ``(B, L, C)``.
        v: Values ``(B, L, C)``.

    Returns:
        ``wkv`` of shape ``(B, L, C)``. Memory is ``O(B L^2 C)``.
    """
    length = k.shape[1]
    pos = torch.arange(length, device=k.device)
    dist = (pos[:, None] - 1 - pos[None, :]).to(k.dtype)  # (t, i) -> t - 1 - i
    logits = k[:, None, :, :] - dist[None, :, :, None] * w  # (B, t, i, C)
    diag = pos[:, None] == pos[None, :]
    future = pos[None, :] > pos[:, None]
    logits = torch.where(diag[None, :, :, None], (u + k)[:, :, None, :], logits)
    logits = logits.masked_fill(future[None, :, :, None], float("-inf"))
    weights = torch.softmax(logits, dim=2)
    return torch.einsum("btic,bic->btc", weights, v)


def wkv_step(
    w: torch.Tensor,
    u: torch.Tensor,
    k_t: torch.Tensor,
    v_t: torch.Tensor,
    state: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """One step of the stable WKV recurrence.

    The state ``(a, b, p)`` stores numerator ``a * e^p`` and denominator ``b * e^p`` of the decayed history,
    where ``p`` is the running maximum exponent, so no exponential ever overflows.

    Args:
        w: Positive per-channel decay ``(C,)``.
        u: Per-channel bonus ``(C,)``.
        k_t: Key ``(B, C)``.
        v_t: Value ``(B, C)``.
        state: ``(a, b, p)`` each ``(B, C)``.

    Returns:
        ``(wkv_t, new_state)``.
    """
    aa, bb, pp = state
    ww = u + k_t
    p = torch.maximum(pp, ww)
    e1 = torch.exp(pp - p)
    e2 = torch.exp(ww - p)
    out = (e1 * aa + e2 * v_t) / (e1 * bb + e2)
    ww = pp - w
    p = torch.maximum(ww, k_t)
    e1 = torch.exp(ww - p)
    e2 = torch.exp(k_t - p)
    return out, (e1 * aa + e2 * v_t, e1 * bb + e2, p)


def wkv_init_state(
    batch: int, channels: int, device: torch.device, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the empty-history WKV state ``(a=0, b=0, p=-1e38)``."""
    zeros = torch.zeros(batch, channels, device=device, dtype=dtype)
    return zeros, zeros.clone(), torch.full((batch, channels), _NEG_BIG, device=device, dtype=dtype)


def wkv_scan(
    w: torch.Tensor,
    u: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    state: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """WKV over a sequence with the running-max recurrence (vectorised over batch and channels).

    Args:
        w: Positive per-channel decay ``(C,)``.
        u: Per-channel bonus ``(C,)``.
        k: Keys ``(B, L, C)``.
        v: Values ``(B, L, C)``.
        state: Optional initial ``(a, b, p)``; empty history when ``None``.

    Returns:
        ``(wkv (B, L, C), final_state)``.
    """
    if state is None:
        state = wkv_init_state(k.shape[0], k.shape[2], k.device, k.dtype)
    outs = []
    for t in range(k.shape[1]):
        out, state = wkv_step(w, u, k[:, t], v[:, t], state)
        outs.append(out)
    return torch.stack(outs, dim=1), state


def _token_shift(x: torch.Tensor) -> torch.Tensor:
    """Return ``x_{t-1}`` for every ``t`` (zeros at ``t = 0``) for ``x (B, L, C)``."""
    return F.pad(x, (0, 0, 1, -1))


def _layer_ratios(layer_id: int, n_layers: int) -> tuple[float, float]:
    """RWKV-4 depth ratios ``(ratio_0_to_1, ratio_1_to_almost0)`` used by the initialisation."""
    ratio_0_to_1 = layer_id / (n_layers - 1) if n_layers > 1 else 0.0
    ratio_1_to_almost0 = 1.0 - layer_id / n_layers
    return ratio_0_to_1, ratio_1_to_almost0


class RWKVTimeMix(nn.Module):
    """RWKV-4 time-mix: token shift + WKV linear attention with per-channel decay and a bonus.

    Initialisation follows the reference RWKV-4 code: ``time_decay`` spans ``[-5, 3]`` across channels with a
    depth-dependent curve, ``time_first = log(0.3)`` plus a zig-zag, and the token-shift mixing coefficients
    are powers of ``i / C`` that depend on depth.
    """

    def __init__(self, d_model: int, layer_id: int = 0, n_layers: int = 1, mode: str = "auto") -> None:
        """Initialise the time-mix.

        Args:
            d_model: Channel width ``C``.
            layer_id: Index of this layer (affects initialisation only).
            n_layers: Total number of layers (affects initialisation only).
            mode: ``"parallel"`` (masked softmax, O(L^2) memory), ``"scan"`` (running-max recurrence) or
                ``"auto"`` (parallel up to 64 steps, scan beyond).
        """
        super().__init__()
        self.mode = check_choice("mode", mode, ("auto", "parallel", "scan"))
        self.parallel_max_len = 64
        self.d_model = d_model
        ratio_0_to_1, ratio_1_to_almost0 = _layer_ratios(layer_id, n_layers)
        ddd = torch.arange(d_model, dtype=torch.float64) / d_model
        idx = torch.arange(d_model, dtype=torch.float64)
        denom = max(d_model - 1, 1)
        decay_speed = -5.0 + 8.0 * (idx / denom) ** (0.7 + 1.3 * ratio_0_to_1)
        zigzag = torch.tensor([((i + 1) % 3 - 1) * 0.5 for i in range(d_model)], dtype=torch.float64)
        dtype = torch.get_default_dtype()
        self.time_decay = nn.Parameter(decay_speed.to(dtype))
        self.time_first = nn.Parameter((torch.full((d_model,), math.log(0.3), dtype=torch.float64) + zigzag).to(dtype))
        self.time_mix_k = nn.Parameter((ddd**ratio_1_to_almost0).to(dtype))
        self.time_mix_v = nn.Parameter((ddd**ratio_1_to_almost0 + 0.3 * ratio_0_to_1).to(dtype))
        self.time_mix_r = nn.Parameter((ddd ** (0.5 * ratio_1_to_almost0)).to(dtype))
        self.key = nn.Linear(d_model, d_model, bias=False)
        self.value = nn.Linear(d_model, d_model, bias=False)
        self.receptance = nn.Linear(d_model, d_model, bias=False)
        self.output = nn.Linear(d_model, d_model, bias=False)

    def _rkv(self, x: torch.Tensor, x_prev: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        xk = x * self.time_mix_k + x_prev * (1 - self.time_mix_k)
        xv = x * self.time_mix_v + x_prev * (1 - self.time_mix_v)
        xr = x * self.time_mix_r + x_prev * (1 - self.time_mix_r)
        return torch.sigmoid(self.receptance(xr)), self.key(xk), self.value(xv)

    def decay(self) -> torch.Tensor:
        """Return the positive per-channel decay ``w = exp(time_decay)``."""
        return torch.exp(self.time_decay)

    def forward(self, x: torch.Tensor, mode: str | None = None) -> torch.Tensor:
        """Mix ``(B, L, C)`` along time.

        Args:
            x: Input sequence.
            mode: Override the configured WKV evaluation mode.

        Returns:
            ``(B, L, C)``.
        """
        mode = check_choice("mode", mode or self.mode, ("auto", "parallel", "scan"))
        if mode == "auto":
            mode = "parallel" if x.shape[1] <= self.parallel_max_len else "scan"
        r, k, v = self._rkv(x, _token_shift(x))
        if mode == "parallel":
            wkv = wkv_parallel(self.decay(), self.time_first, k, v)
        else:
            wkv, _ = wkv_scan(self.decay(), self.time_first, k, v)
        return self.output(r * wkv)

    def init_state(self, batch: int, device: torch.device | None = None, dtype: torch.dtype | None = None) -> State:
        """Return ``(x_prev, a, b, p)`` for an empty history."""
        device, dtype = resolve_device_dtype(self, device, dtype)
        x_prev = torch.zeros(batch, self.d_model, device=device, dtype=dtype)
        return (x_prev, *wkv_init_state(batch, self.d_model, device, dtype))

    def step(self, x_t: torch.Tensor, state: State) -> tuple[torch.Tensor, State]:
        """Advance one token: ``x_t (B, C)`` -> ``(y_t (B, C), new_state)``."""
        x_prev, aa, bb, pp = state
        r, k, v = self._rkv(x_t, x_prev)
        wkv, (aa, bb, pp) = wkv_step(self.decay(), self.time_first, k, v, (aa, bb, pp))
        return self.output(r * wkv), (x_t, aa, bb, pp)


class RWKVChannelMix(nn.Module):
    """RWKV-4 channel-mix: token shift + squared-ReLU FFN gated by a sigmoid receptance."""

    def __init__(self, d_model: int, layer_id: int = 0, n_layers: int = 1, ffn_mult: int = 4) -> None:
        """Initialise the channel-mix.

        Args:
            d_model: Channel width ``C``.
            layer_id: Index of this layer (affects initialisation only).
            n_layers: Total number of layers (affects initialisation only).
            ffn_mult: Hidden width multiplier (4 in RWKV-4).
        """
        super().__init__()
        self.d_model = d_model
        _, ratio_1_to_almost0 = _layer_ratios(layer_id, n_layers)
        ddd = torch.arange(d_model, dtype=torch.float64) / d_model
        dtype = torch.get_default_dtype()
        self.time_mix_k = nn.Parameter((ddd**ratio_1_to_almost0).to(dtype))
        self.time_mix_r = nn.Parameter((ddd**ratio_1_to_almost0).to(dtype))
        hidden = ffn_mult * d_model
        self.key = nn.Linear(d_model, hidden, bias=False)
        self.receptance = nn.Linear(d_model, d_model, bias=False)
        self.value = nn.Linear(hidden, d_model, bias=False)

    def _mix(self, x: torch.Tensor, x_prev: torch.Tensor) -> torch.Tensor:
        xk = x * self.time_mix_k + x_prev * (1 - self.time_mix_k)
        xr = x * self.time_mix_r + x_prev * (1 - self.time_mix_r)
        k = torch.square(torch.relu(self.key(xk)))
        return torch.sigmoid(self.receptance(xr)) * self.value(k)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply to ``(B, L, C)``."""
        return self._mix(x, _token_shift(x))

    def init_state(self, batch: int, device: torch.device | None = None, dtype: torch.dtype | None = None) -> State:
        """Return ``(x_prev,)`` zeros."""
        device, dtype = resolve_device_dtype(self, device, dtype)
        return (torch.zeros(batch, self.d_model, device=device, dtype=dtype),)

    def step(self, x_t: torch.Tensor, state: State) -> tuple[torch.Tensor, State]:
        """Advance one token: ``x_t (B, C)`` -> ``(y_t, (x_t,))``."""
        return self._mix(x_t, state[0]), (x_t,)


class RWKVBlock(PreNormResidualBlock):
    """RWKV-4 block: ``x + TimeMix(LN(x))`` then ``x + ChannelMix(LN(x))``."""

    def __init__(
        self,
        d_model: int,
        layer_id: int = 0,
        n_layers: int = 1,
        ffn_mult: int = 4,
        dropout: float = 0.0,
        mode: str = "auto",
    ) -> None:
        """Initialise the block.

        Args:
            d_model: Residual width.
            layer_id: Index of this layer (initialisation).
            n_layers: Total number of layers (initialisation).
            ffn_mult: Channel-mix width multiplier.
            dropout: Residual-branch dropout.
            mode: WKV evaluation mode, see :class:`RWKVTimeMix`.
        """
        super().__init__(
            d_model,
            mixer=RWKVTimeMix(d_model, layer_id, n_layers, mode=mode),
            ffn=RWKVChannelMix(d_model, layer_id, n_layers, ffn_mult=ffn_mult),
            dropout=dropout,
            norm="layer",
        )


@dataclass
class RWKVConfig(SequenceModelConfig):
    """Config for :class:`RWKV` (see :class:`SequenceModelConfig` for the shared fields).

    Attributes:
        ffn_mult: Channel-mix width multiplier.
        mode: WKV evaluation mode ``"auto" | "parallel" | "scan"``.
    """

    ffn_mult: int = 4
    mode: str = "auto"


@register_model("rwkv")
class RWKV(MixerSequenceModel):
    """RWKV-4 sequence model: stacked pre-norm time-mix / channel-mix blocks behind the LSTM contract.

    Trains in parallel (``mode="parallel"``) and runs as an O(1)-per-step RNN through :meth:`step`.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        n_layers: int,
        output_dim: int,
        dropout: float = 0.0,
        output_type: str = "prediction",
        ffn_mult: int = 4,
        mode: str = "auto",
    ) -> None:
        """Initialise the model.

        Args:
            input_dim: Features per time step.
            hidden_dim: Channel width.
            n_layers: Number of RWKV blocks.
            output_dim: Prediction head width.
            dropout: Residual-branch dropout.
            output_type: ``"prediction"`` or ``"embedding"``.
            ffn_mult: Channel-mix width multiplier.
            mode: WKV evaluation mode ``"auto" | "parallel" | "scan"``.
        """
        super().__init__(
            input_dim,
            hidden_dim,
            n_layers,
            output_dim,
            dropout,
            output_type,
            block_factory=lambda i: RWKVBlock(hidden_dim, i, n_layers, ffn_mult, dropout, mode),
        )
