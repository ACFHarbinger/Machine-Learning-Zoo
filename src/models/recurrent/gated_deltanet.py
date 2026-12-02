"""Gated DeltaNet token mixer and sequence model.

Reference: "Gated Delta Networks: Improving Mamba2 with Delta Rule", ICLR 2025, arXiv:2412.06464.

Each head keeps a matrix memory updated by the gated delta rule (paper Eq. 10, written here with the state
transposed to ``S (d_k, d_v)``)::

    S_t = alpha_t (I - beta_t k_t k_t^T) S_{t-1} + beta_t k_t v_t^T,      o_t = S_t^T q_t

``alpha_t in (0, 1)`` decays the memory (Mamba2 parameterisation
``alpha_t = exp(-exp(A_log) * softplus(W_a x_t + dt_bias))``), ``beta_t = sigmoid(W_b x_t)`` is the writing
strength. With ``alpha = 1`` this is the DeltaNet rule. As in the paper's token mixer, ``q, k, v`` come from a
linear projection, a short causal depthwise convolution and SiLU; ``q`` and ``k`` are L2-normalised (``q`` is
also scaled by ``d_k^-1/2``); the output goes through a per-head RMSNorm, a ``swish(x W_g)`` gate and an
output projection. Blocks are pre-RMSNorm with a SwiGLU MLP.

Two equivalent evaluation forms:

* :func:`gated_delta_rule_recurrent` -- the naive O(L) recurrence (also the per-step inference form).
* :func:`gated_delta_rule_chunkwise` -- the chunkwise WY/UT form: inside a chunk with cumulative decay
  ``gamma_r = prod_{i<=r} alpha_i`` the pseudo-values solve the unit-lower-triangular system
  ``(I + strictLower(diag(beta) (Gamma * K K^T))) U = diag(beta) V - diag(beta gamma) K S_0``, then
  ``O = diag(gamma) Q S_0 + (Gamma * Q K^T) U`` and ``S_C = gamma_C S_0 + K^T diag(gamma_C / gamma) U``
  (``Gamma_ri = gamma_r / gamma_i`` for ``i <= r``).

In the paper's orientation (``S_t`` of shape ``(d_v, d_k)``) the same update reads
``S_t = alpha_t S_{t-1} (I - beta_t k_t k_t^T) + beta_t v_t k_t^T``; the code stores ``S_t^T``.

Comparison baseline: :class:`CausalLinearAttention` is the ``elu + 1`` causal linear attention of
"Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention", 2020, arXiv:2006.16236, i.e.
the purely additive update ``S_t = S_{t-1} + phi(k_t) v_t^T`` with a normaliser ``z_t = z_{t-1} + phi(k_t)``.
Its cumulative-sum form (:func:`causal_linear_attention_cumsum`) equals the masked quadratic form
(:func:`causal_linear_attention_quadratic`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from ...exceptions import ConfigurationError
from ...utils.registry import register_model
from .seqmix_common import (
    MixerSequenceModel,
    PreNormResidualBlock,
    SequenceModelConfig,
    ShortCausalConv1d,
    State,
    SwiGLU,
    check_choice,
    resolve_device_dtype,
)

__all__ = [
    "CausalLinearAttention",
    "GatedDeltaNet",
    "GatedDeltaNetBlock",
    "GatedDeltaNetConfig",
    "GatedDeltaNetLayer",
    "LinearAttentionBlock",
    "causal_linear_attention_cumsum",
    "causal_linear_attention_quadratic",
    "elu_feature_map",
    "gated_delta_rule_chunkwise",
    "gated_delta_rule_recurrent",
]

_MODES = ("recurrent", "chunkwise")


def gated_delta_rule_recurrent(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_alpha: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Naive recurrent gated delta rule.

    Args:
        q: Queries ``(B, H, L, d_k)`` (already normalised and scaled).
        k: Keys ``(B, H, L, d_k)`` (L2-normalised).
        v: Values ``(B, H, L, d_v)``.
        log_alpha: ``log alpha_t <= 0`` of shape ``(B, H, L)``.
        beta: Writing strength ``(B, H, L)``.
        state: Optional initial memory ``S (B, H, d_k, d_v)``.

    Returns:
        ``(o (B, H, L, d_v), final S)``.
    """
    bsz, heads, length, d_k = q.shape
    if state is None:
        state = q.new_zeros(bsz, heads, d_k, v.shape[-1])
    alpha = torch.exp(log_alpha)
    outs = []
    for t in range(length):
        k_t = k[:, :, t]
        b_t = beta[:, :, t, None, None]
        k_s = torch.einsum("bhk,bhkv->bhv", k_t, state)  # k_t^T S
        state = alpha[:, :, t, None, None] * (state - b_t * k_t[..., None] * k_s[..., None, :])
        state = state + b_t * k_t[..., None] * v[:, :, t, None, :]
        outs.append(torch.einsum("bhk,bhkv->bhv", q[:, :, t], state))
    return torch.stack(outs, dim=2), state


def gated_delta_rule_chunkwise(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_alpha: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 16,
    state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunkwise (WY / UT-transform) gated delta rule, equal to :func:`gated_delta_rule_recurrent`.

    Args:
        q: Queries ``(B, H, L, d_k)``.
        k: Keys ``(B, H, L, d_k)``.
        v: Values ``(B, H, L, d_v)``.
        log_alpha: ``log alpha_t`` ``(B, H, L)``.
        beta: Writing strength ``(B, H, L)``.
        chunk_size: Chunk length ``C >= 1``; the last chunk may be shorter.
        state: Optional initial memory ``S (B, H, d_k, d_v)``.

    Returns:
        ``(o (B, H, L, d_v), final S)``.
    """
    bsz, heads, length, d_k = q.shape
    if chunk_size < 1:
        raise ConfigurationError(f"chunk_size must be >= 1, got {chunk_size}")
    if state is None:
        state = q.new_zeros(bsz, heads, d_k, v.shape[-1])
    outs = []
    for start in range(0, length, chunk_size):
        end = min(start + chunk_size, length)
        size = end - start
        qc, kc, vc = q[:, :, start:end], k[:, :, start:end], v[:, :, start:end]
        bc = beta[:, :, start:end]
        cum = torch.cumsum(log_alpha[:, :, start:end], dim=-1)  # log gamma_r
        incl = torch.ones(size, size, dtype=torch.bool, device=q.device).tril()
        strict = incl.clone().fill_diagonal_(False)
        log_ratio = (cum[..., :, None] - cum[..., None, :]).masked_fill(~incl, float("-inf"))
        big_gamma = torch.exp(log_ratio)  # Gamma_ri = gamma_r / gamma_i for i <= r, else 0
        a_mat = (bc[..., :, None] * big_gamma * (kc @ kc.transpose(-1, -2))) * strict
        eye = torch.eye(size, dtype=q.dtype, device=q.device)
        lhs = eye + a_mat
        gamma = torch.exp(cum)
        u_tilde = torch.linalg.solve_triangular(lhs, bc[..., None] * vc, upper=False, unitriangular=True)
        w_mat = torch.linalg.solve_triangular(lhs, (bc * gamma)[..., None] * kc, upper=False, unitriangular=True)
        u = u_tilde - w_mat @ state
        outs.append(gamma[..., None] * (qc @ state) + (big_gamma * (qc @ kc.transpose(-1, -2))) @ u)
        decay_to_end = torch.exp(cum[..., -1:] - cum)  # gamma_C / gamma_i
        state = torch.exp(cum[..., -1])[..., None, None] * state + (kc * decay_to_end[..., None]).transpose(-1, -2) @ u
    return torch.cat(outs, dim=2), state


class GatedDeltaNetLayer(nn.Module):
    """Gated DeltaNet token mixer ``(B, L, d) -> (B, L, d)`` with a recurrent ``step``."""

    def __init__(
        self,
        d_model: int,
        num_heads: int = 4,
        expand_v: float = 2.0,
        conv_size: int = 4,
        use_gate: bool = True,
        mode: str = "chunkwise",
        chunk_size: int = 16,
        norm_eps: float = 1e-5,
    ) -> None:
        """Initialise the layer.

        Args:
            d_model: Model width; the key width is ``d_model`` split over ``num_heads``.
            num_heads: Number of heads.
            expand_v: Value width multiplier (``value_dim = expand_v * d_model``).
            conv_size: Short causal convolution length on ``q, k, v`` (0 disables it; SiLU still applies).
            use_gate: Apply the ``swish(x W_g)`` output gate.
            mode: ``"chunkwise"`` (WY form) or ``"recurrent"`` (naive loop) for ``forward``.
            chunk_size: Chunk length of the chunkwise form.
            norm_eps: Epsilon of the per-head output RMSNorm.

        Raises:
            ConfigurationError: On incompatible sizes.
        """
        super().__init__()
        value_dim = int(d_model * expand_v)
        if d_model % num_heads != 0 or value_dim % num_heads != 0:
            raise ConfigurationError(
                f"d_model={d_model} and value_dim={value_dim} must be divisible by num_heads={num_heads}"
            )
        if conv_size < 0:
            raise ConfigurationError(f"conv_size must be >= 0, got {conv_size}")
        self.mode = check_choice("mode", mode, _MODES)
        self.chunk_size = chunk_size
        self.num_heads = num_heads
        self.head_k = d_model // num_heads
        self.head_v = value_dim // num_heads
        self.key_dim = d_model
        self.value_dim = value_dim
        self.conv_size = conv_size
        self.use_gate = use_gate
        self.q_proj = nn.Linear(d_model, self.key_dim, bias=False)
        self.k_proj = nn.Linear(d_model, self.key_dim, bias=False)
        self.v_proj = nn.Linear(d_model, value_dim, bias=False)
        self.a_proj = nn.Linear(d_model, num_heads, bias=False)
        self.b_proj = nn.Linear(d_model, num_heads, bias=False)
        # Mamba2 decay parameterisation: A ~ U(0, 16), dt ~ logU(1e-3, 1e-1) stored through inverse softplus.
        a_init = torch.empty(num_heads, dtype=torch.float64).uniform_(0, 16).clamp_min(1e-4)
        dt = torch.exp(torch.rand(num_heads, dtype=torch.float64) * (math.log(0.1) - math.log(1e-3)) + math.log(1e-3))
        dt = dt.clamp_min(1e-4)
        dtype = torch.get_default_dtype()
        self.A_log = nn.Parameter(torch.log(a_init).to(dtype))
        self.dt_bias = nn.Parameter((dt + torch.log(-torch.expm1(-dt))).to(dtype))
        self.q_conv: ShortCausalConv1d | None = None
        self.k_conv: ShortCausalConv1d | None = None
        self.v_conv: ShortCausalConv1d | None = None
        if conv_size > 0:
            self.q_conv = ShortCausalConv1d(self.key_dim, conv_size)
            self.k_conv = ShortCausalConv1d(self.key_dim, conv_size)
            self.v_conv = ShortCausalConv1d(value_dim, conv_size)
        self.g_proj = nn.Linear(d_model, value_dim, bias=False) if use_gate else None
        self.o_norm = nn.RMSNorm(self.head_v, eps=norm_eps)
        self.o_proj = nn.Linear(value_dim, d_model, bias=False)

    def gates(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(log_alpha, beta)`` each ``(..., H)`` for ``x (..., d)``; ``alpha = exp(log_alpha)``."""
        log_alpha = -torch.exp(self.A_log) * F.softplus(self.a_proj(x) + self.dt_bias)
        return log_alpha, torch.sigmoid(self.b_proj(x))

    def _heads(self, x: torch.Tensor, head_dim: int) -> torch.Tensor:
        """``(B, L, H * e) -> (B, H, L, e)``."""
        bsz, length, _ = x.shape
        return x.view(bsz, length, self.num_heads, head_dim).transpose(1, 2)

    def _qk_norm(self, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        q = F.normalize(q, p=2.0, dim=-1) * self.head_k**-0.5
        return q, F.normalize(k, p=2.0, dim=-1)

    def _output(self, o: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Per-head RMSNorm, swish gate and output projection; ``o (B, H, L, d_v)``, ``x (B, L, d)``."""
        bsz, _, length, _ = o.shape
        o = self.o_norm(o.transpose(1, 2))  # (B, L, H, d_v)
        if self.g_proj is not None:
            o = o * F.silu(self.g_proj(x)).view(bsz, length, self.num_heads, self.head_v)
        return self.o_proj(o.reshape(bsz, length, self.value_dim))

    def forward(self, x: torch.Tensor, mode: str | None = None) -> torch.Tensor:
        """Mix ``(B, L, d)`` along time; ``mode`` overrides the configured form."""
        mode = check_choice("mode", mode or self.mode, _MODES)
        q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        if self.q_conv is not None and self.k_conv is not None and self.v_conv is not None:
            q, k, v = self.q_conv(q), self.k_conv(k), self.v_conv(v)
        else:
            q, k, v = F.silu(q), F.silu(k), F.silu(v)
        q, k = self._qk_norm(self._heads(q, self.head_k), self._heads(k, self.head_k))
        v = self._heads(v, self.head_v)
        log_alpha, beta = (g.transpose(1, 2) for g in self.gates(x))  # (B, H, L)
        if mode == "recurrent":
            o, _ = gated_delta_rule_recurrent(q, k, v, log_alpha, beta)
        else:
            o, _ = gated_delta_rule_chunkwise(q, k, v, log_alpha, beta, self.chunk_size)
        return self._output(o, x)

    def init_state(self, batch: int, device: torch.device | None = None, dtype: torch.dtype | None = None) -> State:
        """Return ``(S, q_buf, k_buf, v_buf)``: zero memory and zero convolution histories."""
        device, dtype = resolve_device_dtype(self, device, dtype)
        s = torch.zeros(batch, self.num_heads, self.head_k, self.head_v, device=device, dtype=dtype)
        hist = max(self.conv_size - 1, 0)
        return (
            s,
            torch.zeros(batch, hist, self.key_dim, device=device, dtype=dtype),
            torch.zeros(batch, hist, self.key_dim, device=device, dtype=dtype),
            torch.zeros(batch, hist, self.value_dim, device=device, dtype=dtype),
        )

    def step(self, x_t: torch.Tensor, state: State) -> tuple[torch.Tensor, State]:
        """Advance one token: ``x_t (B, d)`` -> ``(y_t (B, d), new_state)``."""
        s, q_buf, k_buf, v_buf = state
        q, k, v = self.q_proj(x_t), self.k_proj(x_t), self.v_proj(x_t)
        if self.q_conv is not None and self.k_conv is not None and self.v_conv is not None:
            q, q_buf = self.q_conv.step(q, q_buf)
            k, k_buf = self.k_conv.step(k, k_buf)
            v, v_buf = self.v_conv.step(v, v_buf)
        else:
            q, k, v = F.silu(q), F.silu(k), F.silu(v)
        x = x_t.unsqueeze(1)
        q, k = self._qk_norm(self._heads(q.unsqueeze(1), self.head_k), self._heads(k.unsqueeze(1), self.head_k))
        v = self._heads(v.unsqueeze(1), self.head_v)
        log_alpha, beta = (g.transpose(1, 2) for g in self.gates(x))
        o, s = gated_delta_rule_recurrent(q, k, v, log_alpha, beta, s)
        return self._output(o, x).squeeze(1), (s, q_buf, k_buf, v_buf)


class GatedDeltaNetBlock(PreNormResidualBlock):
    """Gated DeltaNet block: ``x + GDN(RMSNorm(x))`` then ``x + SwiGLU(RMSNorm(x))``."""

    def __init__(
        self,
        d_model: int,
        num_heads: int = 4,
        expand_v: float = 2.0,
        conv_size: int = 4,
        ffn_mult: float = 4.0,
        dropout: float = 0.0,
        mode: str = "chunkwise",
        chunk_size: int = 16,
    ) -> None:
        """Initialise the block.

        Args:
            d_model: Residual width.
            num_heads: Number of heads.
            expand_v: Value width multiplier.
            conv_size: Short convolution length (0 disables).
            ffn_mult: SwiGLU hidden width is ``int(2 * ffn_mult * d_model / 3)``.
            dropout: Residual-branch dropout.
            mode: ``"chunkwise"`` or ``"recurrent"``.
            chunk_size: Chunk length of the chunkwise form.
        """
        super().__init__(
            d_model,
            mixer=GatedDeltaNetLayer(d_model, num_heads, expand_v, conv_size, True, mode, chunk_size),
            ffn=SwiGLU(d_model, max(int(2 * ffn_mult * d_model / 3), 1)),
            dropout=dropout,
            norm="rms",
        )


@dataclass
class GatedDeltaNetConfig(SequenceModelConfig):
    """Config for :class:`GatedDeltaNet` (see :class:`SequenceModelConfig` for the shared fields).

    Attributes:
        num_heads: Number of heads.
        expand_v: Value width multiplier.
        conv_size: Short convolution length (0 disables).
        ffn_mult: SwiGLU width multiplier.
        mode: ``"chunkwise" | "recurrent"``.
        chunk_size: Chunk length.
    """

    num_heads: int = 4
    expand_v: float = 2.0
    conv_size: int = 4
    ffn_mult: float = 4.0
    mode: str = "chunkwise"
    chunk_size: int = 16


@register_model("gated_deltanet")
class GatedDeltaNet(MixerSequenceModel):
    """Gated DeltaNet sequence model: stacked pre-RMSNorm GDN + SwiGLU blocks behind the LSTM contract."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        n_layers: int,
        output_dim: int,
        dropout: float = 0.0,
        output_type: str = "prediction",
        num_heads: int = 4,
        expand_v: float = 2.0,
        conv_size: int = 4,
        ffn_mult: float = 4.0,
        mode: str = "chunkwise",
        chunk_size: int = 16,
    ) -> None:
        """Initialise the model.

        Args:
            input_dim: Features per time step.
            hidden_dim: Model width.
            n_layers: Number of blocks.
            output_dim: Prediction head width.
            dropout: Residual-branch dropout.
            output_type: ``"prediction"`` or ``"embedding"``.
            num_heads: Number of heads.
            expand_v: Value width multiplier.
            conv_size: Short convolution length (0 disables).
            ffn_mult: SwiGLU width multiplier.
            mode: ``"chunkwise" | "recurrent"``.
            chunk_size: Chunk length.
        """
        super().__init__(
            input_dim,
            hidden_dim,
            n_layers,
            output_dim,
            dropout,
            output_type,
            block_factory=lambda _i: GatedDeltaNetBlock(
                hidden_dim, num_heads, expand_v, conv_size, ffn_mult, dropout, mode, chunk_size
            ),
            norm="rms",
        )


# ---------------------------------------------------------------------------------------------------------------
# Comparison baseline: elu + 1 causal linear attention (arXiv:2006.16236)
# ---------------------------------------------------------------------------------------------------------------


def elu_feature_map(x: torch.Tensor) -> torch.Tensor:
    """Positive feature map ``phi(x) = elu(x) + 1`` of the linear-attention paper."""
    return F.elu(x) + 1.0


def causal_linear_attention_cumsum(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    """Causal linear attention through prefix sums of ``phi(k) v^T`` (O(L d_k d_v) per head).

    ``o_t = phi(q_t)^T S_t / (phi(q_t)^T z_t + eps)`` with ``S_t = sum_{i<=t} phi(k_i) v_i^T`` and
    ``z_t = sum_{i<=t} phi(k_i)``.

    Args:
        q: Queries ``(B, H, L, d_k)`` (raw, the feature map is applied here).
        k: Keys ``(B, H, L, d_k)``.
        v: Values ``(B, H, L, d_v)``.
        eps: Denominator stabiliser.

    Returns:
        ``(B, H, L, d_v)``.
    """
    phi_q, phi_k = elu_feature_map(q), elu_feature_map(k)
    s = torch.cumsum(phi_k[..., :, None] * v[..., None, :], dim=2)  # (B, H, L, d_k, d_v)
    z = torch.cumsum(phi_k, dim=2)  # (B, H, L, d_k)
    num = torch.einsum("bhlk,bhlkv->bhlv", phi_q, s)
    den = (phi_q * z).sum(-1, keepdim=True)
    return num / (den + eps)


def causal_linear_attention_quadratic(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    """Causal linear attention as a masked ``(L, L)`` similarity matrix (O(L^2), reference form).

    ``A = tril(phi(Q) phi(K)^T)``, ``o = A V / (A 1 + eps)``.

    Args:
        q: Queries ``(B, H, L, d_k)``.
        k: Keys ``(B, H, L, d_k)``.
        v: Values ``(B, H, L, d_v)``.
        eps: Denominator stabiliser.

    Returns:
        ``(B, H, L, d_v)``.
    """
    length = q.shape[2]
    sim = elu_feature_map(q) @ elu_feature_map(k).transpose(-1, -2)
    mask = torch.ones(length, length, dtype=torch.bool, device=q.device).tril()
    sim = sim * mask.to(sim.dtype)
    return (sim @ v) / (sim.sum(-1, keepdim=True) + eps)


class CausalLinearAttention(nn.Module):
    """Multi-head ``elu + 1`` causal linear attention ``(B, L, d) -> (B, L, d)`` with a recurrent ``step``.

    This is the plain baseline of the 2020 paper, not an ablation of :class:`GatedDeltaNetLayer`. It shares the
    block layout (pre-RMSNorm, SwiGLU MLP), the ``q/k/v`` linear projections, an optional short causal convolution
    and an output projection, but it differs in more than the memory update: the convolution has no SiLU, ``q`` and
    ``k`` go through the ``elu + 1`` feature map instead of L2 normalisation, there is no decay ``alpha``, no
    per-head RMSNorm, no swish output gate, and the value width is ``d_model`` rather than ``expand_v * d_model``.
    In a review ablation (same Gated DeltaNet architecture with the delta rule replaced by an additive
    ``beta k v^T`` memory) the delta rule still accounted for most of the associative-recall gap.
    """

    def __init__(self, d_model: int, num_heads: int = 4, conv_size: int = 0, eps: float = 1e-6) -> None:
        """Initialise the layer.

        Args:
            d_model: Model width (split evenly over heads for queries, keys and values).
            num_heads: Number of heads.
            conv_size: Short causal convolution length on ``q, k, v`` (0 disables it).
            eps: Denominator stabiliser.

        Raises:
            ConfigurationError: On incompatible sizes.
        """
        super().__init__()
        if d_model % num_heads != 0:
            raise ConfigurationError(f"d_model={d_model} must be divisible by num_heads={num_heads}")
        if conv_size < 0:
            raise ConfigurationError(f"conv_size must be >= 0, got {conv_size}")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.conv_size = conv_size
        self.eps = eps
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.convs: nn.ModuleList | None = None
        if conv_size > 0:
            self.convs = nn.ModuleList([ShortCausalConv1d(d_model, conv_size, activation=False) for _ in range(3)])

    def _heads(self, x: torch.Tensor) -> torch.Tensor:
        bsz, length, _ = x.shape
        return x.view(bsz, length, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(self, x: torch.Tensor, mode: str = "cumsum") -> torch.Tensor:
        """Mix ``(B, L, d)`` along time.

        Args:
            x: Input sequence.
            mode: ``"cumsum"`` (prefix sums) or ``"quadratic"`` (masked similarity matrix).

        Returns:
            ``(B, L, d)``.
        """
        check_choice("mode", mode, ("cumsum", "quadratic"))
        q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        if self.convs is not None:
            q, k, v = (conv(t) for conv, t in zip(self.convs, (q, k, v), strict=True))
        q, k, v = self._heads(q), self._heads(k), self._heads(v)
        fn = causal_linear_attention_cumsum if mode == "cumsum" else causal_linear_attention_quadratic
        o = fn(q, k, v, self.eps)
        bsz, _, length, _ = o.shape
        return self.o_proj(o.transpose(1, 2).reshape(bsz, length, self.d_model))

    def init_state(self, batch: int, device: torch.device | None = None, dtype: torch.dtype | None = None) -> State:
        """Return ``(S (B, H, d_k, d_v), z (B, H, d_k), q_buf, k_buf, v_buf)`` zeros."""
        device, dtype = resolve_device_dtype(self, device, dtype)
        hist = max(self.conv_size - 1, 0)
        s = torch.zeros(batch, self.num_heads, self.head_dim, self.head_dim, device=device, dtype=dtype)
        z = torch.zeros(batch, self.num_heads, self.head_dim, device=device, dtype=dtype)
        bufs = tuple(torch.zeros(batch, hist, self.d_model, device=device, dtype=dtype) for _ in range(3))
        return (s, z, *bufs)

    def step(self, x_t: torch.Tensor, state: State) -> tuple[torch.Tensor, State]:
        """Advance one token: ``x_t (B, d)`` -> ``(y_t (B, d), new_state)``."""
        s, z, *bufs = state
        qkv = [self.q_proj(x_t), self.k_proj(x_t), self.v_proj(x_t)]
        if self.convs is not None:
            for j, conv in enumerate(self.convs):
                qkv[j], bufs[j] = conv.step(qkv[j], bufs[j])  # type: ignore[operator]
        bsz = x_t.shape[0]
        q, k, v = (t.view(bsz, self.num_heads, self.head_dim) for t in qkv)
        phi_q, phi_k = elu_feature_map(q), elu_feature_map(k)
        s = s + phi_k[..., :, None] * v[..., None, :]
        z = z + phi_k
        o = torch.einsum("bhk,bhkv->bhv", phi_q, s) / ((phi_q * z).sum(-1, keepdim=True) + self.eps)
        return self.o_proj(o.reshape(bsz, self.d_model)), (s, z, *bufs)


class LinearAttentionBlock(PreNormResidualBlock):
    """Baseline block: ``x + LinearAttention(RMSNorm(x))`` then ``x + SwiGLU(RMSNorm(x))``."""

    def __init__(
        self, d_model: int, num_heads: int = 4, conv_size: int = 4, ffn_mult: float = 4.0, dropout: float = 0.0
    ) -> None:
        """Initialise the block (same residual layout as :class:`GatedDeltaNetBlock`).

        Args:
            d_model: Residual width.
            num_heads: Number of heads.
            conv_size: Short convolution length (0 disables).
            ffn_mult: SwiGLU hidden width is ``int(2 * ffn_mult * d_model / 3)``.
            dropout: Residual-branch dropout.
        """
        super().__init__(
            d_model,
            mixer=CausalLinearAttention(d_model, num_heads, conv_size),
            ffn=SwiGLU(d_model, max(int(2 * ffn_mult * d_model / 3), 1)),
            dropout=dropout,
            norm="rms",
        )
