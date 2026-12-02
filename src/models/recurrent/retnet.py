"""RetNet multi-scale retention (MSR) and sequence model.

Reference: "Retentive Network: A Successor to Transformer for Large Language Models", 2023, arXiv:2307.08621.

Retention computes ``(Q K^T * D) V`` with the causal decay mask ``D_nm = gamma^(n - m)`` for ``n >= m`` and 0
otherwise. Multi-scale retention gives every head its own ``gamma_h = 1 - 2^(-5 - h)``, normalises each head
with GroupNorm and gates the result: ``MSR(X) = (swish(X W_G) * GroupNorm_h(heads)) W_O``. Following the paper,
values and the gate are ``value_factor = 2`` times wider than queries/keys and the block FFN is ``gelu`` with
an intermediate width of ``2 d``.

Three equivalent forms are implemented (they agree to floating-point precision):

* :func:`retention_parallel` -- ``(Q K^T * D) V``, O(L^2) per head (training).
* :func:`retention_recurrent` -- ``S_n = gamma S_{n-1} + K_n^T V_n``, ``o_n = Q_n S_n`` (O(1) inference).
* :func:`retention_chunkwise` -- parallel inside chunks of length ``B``, recurrent across chunks:
  ``R_i = K_[i]^T (V_[i] * zeta) + gamma^B R_{i-1}`` and
  ``o_[i] = (Q_[i] K_[i]^T * D) V_[i] + (Q_[i] R_{i-1}) * xi`` with ``zeta_j = gamma^(B-j-1)``,
  ``xi_j = gamma^(j+1)``.

Keys are scaled by ``d_k^-1/2``. The optional rotary position (``use_rotary``, the paper's ``e^{i n theta}``
factor, the xPos-style relative rotation whose length decay is carried by ``gamma``) rotates query/key pairs by
absolute position, so ``q_n . k_m`` depends only on ``n - m``. The retention-score normalisations of Section 2.2
(``D`` row-normalisation and ``max(|sum R|, 1)``) only rescale each head row and are cancelled by the per-head
GroupNorm (up to its ``eps``), so they are not applied here; every form therefore returns exactly the same raw
retention. The normalisations also guard against overflow at very long lengths; with ``gamma_h < 1`` the raw
scores stay bounded by ``1 / (1 - gamma_h)`` times the largest ``|q . k|``, so this is a minor deviation.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from ...exceptions import ConfigurationError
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
    "MultiScaleRetention",
    "RetNet",
    "RetNetBlock",
    "RetNetConfig",
    "retention_chunkwise",
    "retention_decays",
    "retention_parallel",
    "retention_recurrent",
]

_MODES = ("parallel", "recurrent", "chunkwise")


def retention_decays(num_heads: int) -> torch.Tensor:
    """Return the per-head decays ``gamma = 1 - 2^(-5 - arange(h))`` in float64."""
    return 1.0 - torch.pow(2.0, -5.0 - torch.arange(num_heads, dtype=torch.float64))


def _decay_mask(gamma: torch.Tensor, length: int) -> torch.Tensor:
    """Return ``D (H, L, L)`` with ``D_nm = gamma^(n-m)`` for ``n >= m`` else 0."""
    pos = torch.arange(length, device=gamma.device)
    diff = pos[:, None] - pos[None, :]
    causal = diff >= 0
    expo = diff.clamp_min(0).to(gamma.dtype)
    mask = torch.exp(expo[None] * torch.log(gamma)[:, None, None])
    return mask * causal[None].to(gamma.dtype)


def retention_parallel(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
    """Parallel retention ``(Q K^T * D) V``.

    Args:
        q: Queries ``(B, H, L, d_k)``.
        k: Keys ``(B, H, L, d_k)`` (already scaled).
        v: Values ``(B, H, L, d_v)``.
        gamma: Per-head decay ``(H,)``.

    Returns:
        ``(B, H, L, d_v)``.
    """
    scores = q @ k.transpose(-1, -2) * _decay_mask(gamma.to(q.dtype), q.shape[2])
    return scores @ v


def retention_recurrent(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gamma: torch.Tensor,
    state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Recurrent retention ``S_n = gamma S_{n-1} + k_n^T v_n``, ``o_n = q_n S_n``.

    Args:
        q: Queries ``(B, H, L, d_k)``.
        k: Keys ``(B, H, L, d_k)``.
        v: Values ``(B, H, L, d_v)``.
        gamma: Per-head decay ``(H,)``.
        state: Optional initial ``S (B, H, d_k, d_v)``.

    Returns:
        ``(output (B, H, L, d_v), final state)``.
    """
    bsz, heads, length, d_k = q.shape
    if state is None:
        state = q.new_zeros(bsz, heads, d_k, v.shape[-1])
    g = gamma.to(q.dtype)[None, :, None, None]
    outs = []
    for n in range(length):
        state = g * state + k[:, :, n, :, None] * v[:, :, n, None, :]
        outs.append(torch.einsum("bhk,bhkv->bhv", q[:, :, n], state))
    return torch.stack(outs, dim=2), state


def retention_chunkwise(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gamma: torch.Tensor,
    chunk_size: int,
    state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunkwise recurrent retention (paper Eq. 7). The last chunk may be shorter than ``chunk_size``.

    Args:
        q: Queries ``(B, H, L, d_k)``.
        k: Keys ``(B, H, L, d_k)``.
        v: Values ``(B, H, L, d_v)``.
        gamma: Per-head decay ``(H,)``.
        chunk_size: Chunk length ``B >= 1``.
        state: Optional initial ``R (B, H, d_k, d_v)``.

    Returns:
        ``(output (B, H, L, d_v), final state)``.
    """
    bsz, heads, length, d_k = q.shape
    if chunk_size < 1:
        raise ConfigurationError(f"chunk_size must be >= 1, got {chunk_size}")
    if state is None:
        state = q.new_zeros(bsz, heads, d_k, v.shape[-1])
    gamma = gamma.to(q.dtype)
    log_gamma = torch.log(gamma)
    outs = []
    for start in range(0, length, chunk_size):
        end = min(start + chunk_size, length)
        size = end - start
        qc, kc, vc = q[:, :, start:end], k[:, :, start:end], v[:, :, start:end]
        idx = torch.arange(size, device=q.device, dtype=q.dtype)
        inner = (qc @ kc.transpose(-1, -2) * _decay_mask(gamma, size)) @ vc
        xi = torch.exp((idx + 1)[None, :] * log_gamma[:, None])[None, :, :, None]  # gamma^(j+1)
        cross = (qc @ state) * xi
        outs.append(inner + cross)
        zeta = torch.exp((size - idx - 1)[None, :] * log_gamma[:, None])[None, :, :, None]  # gamma^(B-j-1)
        state = kc.transpose(-1, -2) @ (vc * zeta) + torch.exp(size * log_gamma)[None, :, None, None] * state
    return torch.cat(outs, dim=2), state


def _rotate_every_two(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


class MultiScaleRetention(nn.Module):
    """Multi-scale retention: per-head decays, GroupNorm over heads and a swish output gate."""

    def __init__(
        self,
        d_model: int,
        num_heads: int = 4,
        value_factor: int = 2,
        use_rotary: bool = True,
        mode: str = "parallel",
        chunk_size: int = 64,
    ) -> None:
        """Initialise MSR.

        Args:
            d_model: Model width ``d``; must be divisible by ``num_heads`` (and ``d / h`` even with rotary).
            num_heads: Number of heads ``h`` (one decay each).
            value_factor: Width multiplier of values and the gate (2 in the paper).
            use_rotary: Rotate queries and keys by absolute position (``e^{i n theta}``).
            mode: ``"parallel"``, ``"recurrent"`` or ``"chunkwise"``.
            chunk_size: Chunk length for ``"chunkwise"``.

        Raises:
            ConfigurationError: On incompatible sizes.
        """
        super().__init__()
        if d_model % num_heads != 0:
            raise ConfigurationError(f"d_model={d_model} must be divisible by num_heads={num_heads}")
        self.mode = check_choice("mode", mode, _MODES)
        self.chunk_size = chunk_size
        self.num_heads = num_heads
        self.d_model = d_model
        self.head_k = d_model // num_heads
        self.head_v = value_factor * self.head_k
        self.use_rotary = use_rotary
        if use_rotary and self.head_k % 2 != 0:
            raise ConfigurationError(f"rotary needs an even head dimension, got {self.head_k}")
        value_dim = value_factor * d_model
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, value_dim, bias=False)
        self.g_proj = nn.Linear(d_model, value_dim, bias=False)
        self.out_proj = nn.Linear(value_dim, d_model, bias=False)
        self.group_norm = nn.GroupNorm(num_heads, value_dim)
        self.register_buffer("gamma", retention_decays(num_heads).to(torch.get_default_dtype()), persistent=False)
        angle = 1.0 / (10000 ** torch.linspace(0, 1, max(self.head_k // 2, 1), dtype=torch.float64))
        angle = angle.unsqueeze(-1).repeat(1, 2).flatten()[: self.head_k]
        self.register_buffer("angle", angle.to(torch.get_default_dtype()), persistent=False)

    def _project(
        self, x: torch.Tensor, offset: int | torch.Tensor = 0
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project ``x (B, L, d)`` to ``q, k (B, H, L, d_k)`` and ``v (B, H, L, d_v)``.

        ``offset`` is the absolute position of the first token: an int shared by the batch, or a ``(B,)`` tensor
        giving each row its own position (used by :meth:`step` so rows may be at different steps).
        """
        bsz, length, _ = x.shape
        q = self.q_proj(x).view(bsz, length, self.num_heads, self.head_k).transpose(1, 2)
        k = self.k_proj(x).view(bsz, length, self.num_heads, self.head_k).transpose(1, 2) * self.head_k**-0.5
        v = self.v_proj(x).view(bsz, length, self.num_heads, self.head_v).transpose(1, 2)
        if self.use_rotary:
            pos = torch.arange(length, device=x.device, dtype=x.dtype)
            if isinstance(offset, torch.Tensor) and offset.dim() > 0:
                pos = pos[None, :] + offset.to(x.dtype)[:, None]  # (B, L)
                phase = pos[:, None, :, None] * self.angle.to(x.dtype)  # (B, 1, L, d_k)
            else:
                phase = (pos + offset)[:, None] * self.angle.to(x.dtype)[None, :]  # (L, d_k)
            sin, cos = torch.sin(phase), torch.cos(phase)
            q = q * cos + _rotate_every_two(q) * sin
            k = k * cos + _rotate_every_two(k) * sin
        return q, k, v

    def _finish(self, o: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """GroupNorm the heads ``o (B, H, L, d_v)``, gate with ``swish(x W_G)`` and project out."""
        bsz, _, length, _ = o.shape
        y = o.transpose(1, 2).reshape(bsz * length, self.num_heads * self.head_v)
        y = self.group_norm(y).view(bsz, length, -1)
        return self.out_proj(F.silu(self.g_proj(x)) * y)

    def retention(self, x: torch.Tensor, mode: str | None = None) -> torch.Tensor:
        """Raw multi-head retention ``(B, H, L, d_v)`` before GroupNorm (useful for checking the forms)."""
        mode = check_choice("mode", mode or self.mode, _MODES)
        q, k, v = self._project(x)
        if mode == "parallel":
            return retention_parallel(q, k, v, self.gamma)
        if mode == "recurrent":
            return retention_recurrent(q, k, v, self.gamma)[0]
        return retention_chunkwise(q, k, v, self.gamma, self.chunk_size)[0]

    def forward(self, x: torch.Tensor, mode: str | None = None) -> torch.Tensor:
        """Apply MSR to ``(B, L, d)``; ``mode`` overrides the configured form."""
        return self._finish(self.retention(x, mode), x)

    def init_state(self, batch: int, device: torch.device | None = None, dtype: torch.dtype | None = None) -> State:
        """Return ``(S (B, H, d_k, d_v), position (B,))`` zeros."""
        device, dtype = resolve_device_dtype(self, device, dtype)
        s = torch.zeros(batch, self.num_heads, self.head_k, self.head_v, device=device, dtype=dtype)
        return s, torch.zeros(batch, device=device, dtype=torch.long)

    def step(self, x_t: torch.Tensor, state: State) -> tuple[torch.Tensor, State]:
        """Advance one token: ``x_t (B, d)`` -> ``(y_t (B, d), new_state)``.

        The rotary phase uses each row's own position from the state, so batch rows need not be in step.
        """
        s, pos = state
        x = x_t.unsqueeze(1)
        q, k, v = self._project(x, offset=pos)
        o, s = retention_recurrent(q, k, v, self.gamma, s)
        return self._finish(o, x).squeeze(1), (s, pos + 1)


class RetNetBlock(PreNormResidualBlock):
    """RetNet layer: ``Y = MSR(LN(X)) + X``; ``X' = FFN(LN(Y)) + Y`` with ``FFN = gelu(X W1) W2``."""

    def __init__(
        self,
        d_model: int,
        num_heads: int = 4,
        value_factor: int = 2,
        ffn_mult: int = 2,
        dropout: float = 0.0,
        use_rotary: bool = True,
        mode: str = "parallel",
        chunk_size: int = 64,
    ) -> None:
        """Initialise the block.

        Args:
            d_model: Residual width.
            num_heads: Retention heads.
            value_factor: Value/gate width multiplier.
            ffn_mult: FFN intermediate width multiplier (2 in the paper).
            dropout: Residual-branch dropout.
            use_rotary: Rotary positions on queries/keys.
            mode: Retention form.
            chunk_size: Chunk length for the chunkwise form.
        """
        super().__init__(
            d_model,
            mixer=MultiScaleRetention(d_model, num_heads, value_factor, use_rotary, mode, chunk_size),
            ffn=FeedForward(d_model, ffn_mult * d_model),
            dropout=dropout,
            norm="layer",
        )


@dataclass
class RetNetConfig(SequenceModelConfig):
    """Config for :class:`RetNet` (see :class:`SequenceModelConfig` for the shared fields).

    Attributes:
        num_heads: Retention heads.
        value_factor: Value/gate width multiplier.
        ffn_mult: FFN width multiplier.
        use_rotary: Rotary positions on queries/keys.
        mode: ``"parallel" | "recurrent" | "chunkwise"``.
        chunk_size: Chunk length for the chunkwise form.
    """

    num_heads: int = 4
    value_factor: int = 2
    ffn_mult: int = 2
    use_rotary: bool = True
    mode: str = "parallel"
    chunk_size: int = 64


@register_model("retnet")
class RetNet(MixerSequenceModel):
    """RetNet sequence model: stacked pre-norm MSR + FFN layers behind the LSTM contract."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        n_layers: int,
        output_dim: int,
        dropout: float = 0.0,
        output_type: str = "prediction",
        num_heads: int = 4,
        value_factor: int = 2,
        ffn_mult: int = 2,
        use_rotary: bool = True,
        mode: str = "parallel",
        chunk_size: int = 64,
    ) -> None:
        """Initialise the model.

        Args:
            input_dim: Features per time step.
            hidden_dim: Model width ``d``.
            n_layers: Number of RetNet layers.
            output_dim: Prediction head width.
            dropout: Residual-branch dropout.
            output_type: ``"prediction"`` or ``"embedding"``.
            num_heads: Retention heads.
            value_factor: Value/gate width multiplier.
            ffn_mult: FFN width multiplier.
            use_rotary: Rotary positions on queries/keys.
            mode: ``"parallel" | "recurrent" | "chunkwise"``.
            chunk_size: Chunk length for the chunkwise form.
        """
        super().__init__(
            input_dim,
            hidden_dim,
            n_layers,
            output_dim,
            dropout,
            output_type,
            block_factory=lambda _i: RetNetBlock(
                hidden_dim, num_heads, value_factor, ffn_mult, dropout, use_rotary, mode, chunk_size
            ),
        )
