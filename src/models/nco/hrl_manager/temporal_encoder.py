"""Per-node recurrent encoder of a scalar history.

Adapted from WSmart-Route ``logic/src/models/meta/hrl_manager/temporal_encoder.py`` (upstream: fill-level
history of each bin; here any per-node scalar series, e.g. a demand or prize history). Unknown ``rnn_type`` raises
:class:`~src.exceptions.ConfigurationError` (upstream ``ValueError``).

Attributes:
    TemporalEncoder: ``[B, N, H] -> [B, N, hidden_dim]`` (last hidden state of an LSTM or GRU).

Example:
    >>> enc = TemporalEncoder(hidden_dim=8, rnn_type="gru")
    >>> enc(torch.rand(2, 5, 10)).shape
    torch.Size([2, 5, 8])
"""

from __future__ import annotations

import torch
from torch import nn

from ....exceptions import ConfigurationError


class TemporalEncoder(nn.Module):
    """Encode each node's history ``[H]`` with a shared single-layer RNN.

    Attributes:
        rnn_type: ``"lstm"`` or ``"gru"``.
        rnn: The recurrent layer (input size 1, batch first).
    """

    def __init__(self, hidden_dim: int = 64, rnn_type: str = "lstm") -> None:
        """Build the encoder.

        Args:
            hidden_dim: Output embedding size.
            rnn_type: ``"lstm"`` or ``"gru"``.

        Raises:
            ConfigurationError: For another ``rnn_type``.
        """
        super().__init__()
        self.rnn_type = rnn_type.lower()
        self.rnn: nn.Module
        if self.rnn_type == "lstm":
            self.rnn = nn.LSTM(input_size=1, hidden_size=hidden_dim, batch_first=True)
        elif self.rnn_type == "gru":
            self.rnn = nn.GRU(input_size=1, hidden_size=hidden_dim, batch_first=True)
        else:
            raise ConfigurationError(f"Unknown rnn_type: {rnn_type!r} (expected 'lstm' or 'gru')")

    def forward(self, dynamic: torch.Tensor) -> torch.Tensor:
        """Encode the histories (all nodes of the batch in parallel).

        Args:
            dynamic: ``[B, N, H]``.

        Returns:
            ``[B, N, hidden_dim]``.
        """
        batch, nodes, horizon = dynamic.size()
        flat = dynamic.reshape(batch * nodes, horizon, 1)
        if self.rnn_type == "lstm":
            _, (h_n, _) = self.rnn(flat)
        else:
            _, h_n = self.rnn(flat)
        return h_n.squeeze(0).view(batch, nodes, -1)


__all__ = ["TemporalEncoder"]
