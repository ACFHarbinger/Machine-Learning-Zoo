"""Shared scaffolding for the subquadratic sequence mixers.

The modules ``rwkv``, ``retnet``, ``gated_deltanet`` and ``min_rnn`` each provide a token
mixer that maps ``(B, L, D)`` to ``(B, L, D)`` plus a full sequence model. This module holds the pieces they
share:

* :class:`PreNormResidualBlock` -- ``x + mixer(norm(x))`` followed by ``x + ffn(norm(x))``, with a recurrent
  ``step`` that threads the mixer (and, when it has one, the FFN) state.
* :class:`MixerSequenceModel` -- the :class:`~src.models.base.BaseModel` wrapper that mirrors the LSTM/GRU
  contract of ``recurrent/rnn.py``: ``__init__(input_dim, hidden_dim, n_layers, output_dim, dropout,
  output_type, ...)`` and ``forward(x, return_embedding=None, return_sequence=False)``.
* :class:`FeedForward`, :class:`SwiGLU` and :class:`ShortCausalConv1d` building blocks.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypeVar

import torch
import torch.nn.functional as F
from torch import nn

from ...exceptions import ConfigurationError
from ..base import BaseModel

__all__ = [
    "BlockState",
    "FeedForward",
    "MixerSequenceModel",
    "PreNormResidualBlock",
    "SequenceModelConfig",
    "ShortCausalConv1d",
    "State",
    "SwiGLU",
    "check_choice",
    "make_norm",
    "resolve_device_dtype",
]

State = tuple[torch.Tensor, ...]
"""Recurrent state of one mixer: a flat tuple of tensors whose leading dimension is the batch."""

BlockState = tuple[State, State | None]
"""Recurrent state of one :class:`PreNormResidualBlock`: ``(mixer_state, ffn_state_or_None)``."""

_ModelT = TypeVar("_ModelT", bound="MixerSequenceModel")


def check_choice(name: str, value: str, choices: tuple[str, ...]) -> str:
    """Validate a string option.

    Args:
        name: Parameter name, used in the error message.
        value: Value supplied by the caller.
        choices: Allowed values.

    Returns:
        The validated value.

    Raises:
        ConfigurationError: If ``value`` is not one of ``choices``.
    """
    if value not in choices:
        raise ConfigurationError(f"{name}={value!r} is not supported; choose one of {choices}")
    return value


def make_norm(kind: str, dim: int) -> nn.Module:
    """Build a normalisation layer.

    Args:
        kind: ``"layer"`` for :class:`torch.nn.LayerNorm` or ``"rms"`` for :class:`torch.nn.RMSNorm`.
        dim: Feature dimension.

    Returns:
        The normalisation module.
    """
    check_choice("norm", kind, ("layer", "rms"))
    return nn.LayerNorm(dim) if kind == "layer" else nn.RMSNorm(dim)


def resolve_device_dtype(
    module: nn.Module, device: torch.device | None, dtype: torch.dtype | None
) -> tuple[torch.device, torch.dtype]:
    """Fill in ``device`` / ``dtype`` from the first parameter of ``module`` when not given."""
    ref = next(module.parameters(), None)
    if device is None:
        device = ref.device if ref is not None else torch.device("cpu")
    if dtype is None:
        dtype = ref.dtype if ref is not None else torch.get_default_dtype()
    return device, dtype


class FeedForward(nn.Module):
    """Position-wise MLP ``W2 gelu(W1 x)`` used as the channel mixer of several blocks."""

    def __init__(self, d_model: int, hidden_dim: int, dropout: float = 0.0, bias: bool = True) -> None:
        """Initialise the MLP.

        Args:
            d_model: Input and output width.
            hidden_dim: Intermediate width.
            dropout: Dropout applied after the activation.
            bias: Whether the linear layers carry a bias.
        """
        super().__init__()
        self.fc1 = nn.Linear(d_model, hidden_dim, bias=bias)
        self.fc2 = nn.Linear(hidden_dim, d_model, bias=bias)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the MLP to ``(..., d_model)``."""
        return self.fc2(self.drop(F.gelu(self.fc1(x))))


class SwiGLU(nn.Module):
    """Gated MLP ``W_down (silu(W_gate x) * W_up x)``."""

    def __init__(self, d_model: int, hidden_dim: int) -> None:
        """Initialise the gated MLP.

        Args:
            d_model: Input and output width.
            hidden_dim: Intermediate width.
        """
        super().__init__()
        self.gate_proj = nn.Linear(d_model, hidden_dim, bias=False)
        self.up_proj = nn.Linear(d_model, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the gated MLP to ``(..., d_model)``."""
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class ShortCausalConv1d(nn.Module):
    """Depthwise causal 1-D convolution over the time axis, with a recurrent ``step``.

    ``y_t = sum_j w_j x_{t - (K - 1) + j}`` (zero history before ``t = 0``), optionally followed by SiLU.
    """

    def __init__(self, channels: int, kernel_size: int, activation: bool = True, bias: bool = False) -> None:
        """Initialise the convolution.

        Args:
            channels: Number of channels (one filter per channel).
            kernel_size: Filter length ``K >= 1``.
            activation: Apply SiLU after the convolution.
            bias: Whether the convolution carries a bias.

        Raises:
            ConfigurationError: If ``kernel_size < 1``.
        """
        super().__init__()
        if kernel_size < 1:
            raise ConfigurationError(f"kernel_size must be >= 1, got {kernel_size}")
        self.kernel_size = kernel_size
        self.activation = activation
        self.conv = nn.Conv1d(channels, channels, kernel_size, groups=channels, padding=kernel_size - 1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Convolve ``(B, L, C)`` causally and return ``(B, L, C)``."""
        length = x.shape[1]
        y = self.conv(x.transpose(1, 2))[..., :length].transpose(1, 2)
        return F.silu(y) if self.activation else y

    def init_state(
        self, batch: int, device: torch.device | None = None, dtype: torch.dtype | None = None
    ) -> torch.Tensor:
        """Return the zero history buffer ``(B, K - 1, C)``."""
        device, dtype = resolve_device_dtype(self, device, dtype)
        return torch.zeros(batch, self.kernel_size - 1, self.conv.in_channels, device=device, dtype=dtype)

    def step(self, x_t: torch.Tensor, buffer: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance one token.

        Args:
            x_t: Current input ``(B, C)``.
            buffer: Previous ``K - 1`` inputs ``(B, K - 1, C)``.

        Returns:
            ``(y_t, new_buffer)``.
        """
        window = torch.cat([buffer, x_t.unsqueeze(1)], dim=1)  # (B, K, C)
        y = torch.einsum("bkc,ck->bc", window, self.conv.weight[:, 0, :])
        if self.conv.bias is not None:
            y = y + self.conv.bias
        if self.activation:
            y = F.silu(y)
        return y, window[:, 1:]


class PreNormResidualBlock(nn.Module):
    """Pre-norm residual block ``x <- x + drop(mixer(norm1(x)))``; ``x <- x + drop(ffn(norm2(x)))``.

    The mixer must provide ``forward``, ``step(x_t, state) -> (y_t, state)`` and ``init_state(batch, ...)`` for
    the block's own ``step`` to work. The FFN is optional; when it has a ``step`` method it is treated as
    stateful (RWKV channel-mix uses token shift), otherwise it is applied position-wise.
    """

    def __init__(
        self,
        d_model: int,
        mixer: nn.Module,
        ffn: nn.Module | None = None,
        dropout: float = 0.0,
        norm: str = "layer",
    ) -> None:
        """Initialise the block.

        Args:
            d_model: Residual stream width.
            mixer: Token mixer mapping ``(B, L, d_model)`` to ``(B, L, d_model)``.
            ffn: Optional channel mixer applied after the token mixer.
            dropout: Dropout on both residual branches.
            norm: ``"layer"`` or ``"rms"``.
        """
        super().__init__()
        self.norm1 = make_norm(norm, d_model)
        self.mixer = mixer
        self.norm2 = make_norm(norm, d_model) if ffn is not None else None
        self.ffn = ffn
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the block to ``(B, L, d_model)``."""
        x = x + self.drop(self.mixer(self.norm1(x)))
        if self.ffn is not None and self.norm2 is not None:
            x = x + self.drop(self.ffn(self.norm2(x)))
        return x

    def _ffn_is_stateful(self) -> bool:
        return self.ffn is not None and hasattr(self.ffn, "step")

    def init_state(
        self, batch: int, device: torch.device | None = None, dtype: torch.dtype | None = None
    ) -> BlockState:
        """Return the zero state ``(mixer_state, ffn_state_or_None)`` for ``batch`` sequences."""
        mixer_state: State = self.mixer.init_state(batch, device, dtype)  # type: ignore[operator]
        ffn_state: State | None = None
        if self._ffn_is_stateful():
            ffn_state = self.ffn.init_state(batch, device, dtype)  # type: ignore[union-attr,operator]
        return mixer_state, ffn_state

    def step(self, x_t: torch.Tensor, state: BlockState) -> tuple[torch.Tensor, BlockState]:
        """Advance one token.

        Args:
            x_t: Current residual-stream input ``(B, d_model)``.
            state: State from :meth:`init_state` or a previous ``step``.

        Returns:
            ``(y_t, new_state)``.
        """
        mixer_state, ffn_state = state
        y_t, mixer_state = self.mixer.step(self.norm1(x_t), mixer_state)  # type: ignore[operator]
        x_t = x_t + self.drop(y_t)
        if self.ffn is not None and self.norm2 is not None:
            if self._ffn_is_stateful():
                f_t, ffn_state = self.ffn.step(self.norm2(x_t), ffn_state)  # type: ignore[operator]
            else:
                f_t = self.ffn(self.norm2(x_t))
            x_t = x_t + self.drop(f_t)
        return x_t, (mixer_state, ffn_state)


@dataclass
class SequenceModelConfig:
    """Constructor arguments shared by every sequence model built on :class:`MixerSequenceModel`.

    Method-specific configs subclass this and add their own fields; pass an instance to
    :meth:`MixerSequenceModel.from_config`.

    Attributes:
        input_dim: Features per time step.
        hidden_dim: Residual stream width.
        n_layers: Number of stacked blocks.
        output_dim: Width of the prediction head.
        dropout: Residual-branch dropout.
        output_type: ``"prediction"`` (apply the head) or ``"embedding"`` (return hidden states).
    """

    input_dim: int
    hidden_dim: int
    n_layers: int
    output_dim: int
    dropout: float = 0.0
    output_type: str = "prediction"


class MixerSequenceModel(BaseModel):
    """Stack of pre-norm residual mixer blocks behind the LSTM/GRU model contract.

    ``x (B, L, input_dim) -> Linear -> [block] * n_layers -> norm -> (last step | full sequence) -> fc``.
    Subclasses only decide which block to build.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        n_layers: int,
        output_dim: int,
        dropout: float,
        output_type: str,
        block_factory: Callable[[int], nn.Module],
        norm: str = "layer",
    ) -> None:
        """Initialise the stack.

        Args:
            input_dim: Features per time step.
            hidden_dim: Residual stream width.
            n_layers: Number of blocks.
            output_dim: Width of the prediction head.
            dropout: Residual-branch dropout (handled by the blocks).
            output_type: ``"prediction"`` or ``"embedding"``.
            block_factory: Called with the layer index; returns one block.
            norm: Final normalisation, ``"layer"`` or ``"rms"``.

        Raises:
            ConfigurationError: On non-positive sizes or an unknown ``output_type``.
        """
        super().__init__()
        for arg_name, arg in (
            ("input_dim", input_dim),
            ("hidden_dim", hidden_dim),
            ("n_layers", n_layers),
            ("output_dim", output_dim),
        ):
            if arg < 1:
                raise ConfigurationError(f"{arg_name} must be >= 1, got {arg}")
        if not 0.0 <= dropout < 1.0:
            raise ConfigurationError(f"dropout must be in [0, 1), got {dropout}")
        check_choice("output_type", output_type, ("prediction", "embedding"))
        self.output_type = output_type
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.layers = nn.ModuleList([block_factory(i) for i in range(n_layers)])
        self.norm = make_norm(norm, hidden_dim)
        self.fc = nn.Linear(hidden_dim, output_dim)

    @classmethod
    def from_config(cls: type[_ModelT], cfg: SequenceModelConfig) -> _ModelT:  # noqa: PYI019 (py3.10 has no Self)
        """Build the model from a config dataclass.

        Args:
            cfg: A :class:`SequenceModelConfig` (or method-specific subclass).

        Returns:
            The constructed model.
        """
        kwargs: dict[str, Any] = dataclasses.asdict(cfg)
        return cls(**kwargs)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Return normalised hidden states ``(B, L, hidden_dim)`` for ``x (B, L, input_dim)``."""
        h = self.input_proj(x)
        for layer in self.layers:
            h = layer(h)
        return self.norm(h)

    def _head(self, state: torch.Tensor, return_embedding: bool | None) -> torch.Tensor:
        should_return_embedding = (
            return_embedding if return_embedding is not None else (self.output_type == "embedding")
        )
        if should_return_embedding:
            return state
        return self.fc(state)

    def forward(  # type: ignore[override]
        self,
        x: torch.Tensor,
        return_embedding: bool | None = None,
        return_sequence: bool = False,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input sequence ``(B, L, input_dim)``.
            return_embedding: Override ``output_type``; ``True`` skips the head.
            return_sequence: Return every step ``(B, L, *)`` instead of the last one ``(B, *)``.

        Returns:
            ``(B, output_dim)`` / ``(B, L, output_dim)`` predictions or ``(B, hidden_dim)`` /
            ``(B, L, hidden_dim)`` embeddings.
        """
        h = self.encode(x)
        state = h if return_sequence else h[:, -1, :]
        return self._head(state, return_embedding)

    def init_state(
        self, batch: int, device: torch.device | None = None, dtype: torch.dtype | None = None
    ) -> list[BlockState]:
        """Return the zero recurrent state of every layer for ``batch`` sequences."""
        device, dtype = resolve_device_dtype(self, device, dtype)
        return [layer.init_state(batch, device, dtype) for layer in self.layers]  # type: ignore[operator]

    def step(
        self,
        x_t: torch.Tensor,
        state: list[BlockState],
        return_embedding: bool | None = None,
    ) -> tuple[torch.Tensor, list[BlockState]]:
        """Process one time step in O(1) memory (streaming inference).

        Args:
            x_t: Input at the current step ``(B, input_dim)``.
            state: Per-layer state from :meth:`init_state` or a previous ``step``.
            return_embedding: Override ``output_type``.

        Returns:
            ``(output_t, new_state)`` where ``output_t`` matches ``forward(x)`` at this step.
        """
        h = self.input_proj(x_t)
        new_state: list[BlockState] = []
        for layer, layer_state in zip(self.layers, state, strict=True):
            h, s = layer.step(h, layer_state)  # type: ignore[operator]
            new_state.append(s)
        return self._head(self.norm(h), return_embedding), new_state
