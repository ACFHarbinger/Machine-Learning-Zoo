"""LSTM meta-model for reward-weight adjustment.

Adapted from WSmart-Route ``logic/src/models/meta/weight_adjustment_rnn/model.py`` (unchanged algorithm). It reads
a sequence of ``[weights, performance metrics]`` vectors and predicts an additive adjustment of each weight for the
next period; :class:`~src.pipeline.nco.meta.weight_optimizer.RewardWeightOptimizer` drives it.

Attributes:
    WeightAdjustmentRNN: LSTM over the history, MLP on its last output.

Example:
    >>> model = WeightAdjustmentRNN(input_size=5, hidden_size=8, output_size=2)
    >>> delta, (h, c) = model(torch.rand(3, 4, 5))
    >>> delta.shape
    torch.Size([3, 2])
"""

from __future__ import annotations

import torch
from torch import nn

from ...registry import register_model


@register_model("nco_weight_adjustment_rnn")
class WeightAdjustmentRNN(nn.Module):
    """LSTM-based weight adjustment model.

    Attributes:
        hidden_size: LSTM state size.
        num_layers: Stacked LSTM layers.
        lstm: Temporal core (batch first).
        fc: ``Linear -> ReLU -> Linear`` head.
    """

    def __init__(self, input_size: int, hidden_size: int, output_size: int, num_layers: int = 1) -> None:
        """Build the model.

        Args:
            input_size: Features per step (current weights + metrics).
            hidden_size: LSTM state size.
            output_size: Number of weights to adjust.
            num_layers: Stacked LSTM layers.
        """
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers, batch_first=True)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, output_size),
        )
        self.init_weights()

    def init_weights(self) -> None:
        """Xavier-normal weights and zero biases (LSTM and head)."""
        for name, param in self.lstm.named_parameters():
            if "weight" in name:
                nn.init.xavier_normal_(param)
            elif "bias" in name:
                nn.init.constant_(param, 0.0)
        for layer in self.fc:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_normal_(layer.weight)
                nn.init.constant_(layer.bias, 0.0)

    def forward(
        self, x: torch.Tensor, hidden: tuple[torch.Tensor, torch.Tensor] | None = None
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Predict weight adjustments from the history.

        Args:
            x: ``[B, T, input_size]``.
            hidden: Initial ``(h, c)`` states.

        Returns:
            ``(adjustments [B, output_size], (h, c))``.
        """
        lstm_out, hidden = self.lstm(x, hidden)
        return self.fc(lstm_out[:, -1, :]), hidden


__all__ = ["WeightAdjustmentRNN"]
