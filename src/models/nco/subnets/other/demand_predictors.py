"""Recurrent per-node demand forecasters (GRU and LSTM).

Adapted from WSmart-Route ``logic/src/models/subnets/other/gru_fill_predictor.py`` and ``lstm_fill_predictor.py``.
Upstream forecast the next fill level of waste bins; here the same networks forecast the next value of any
per-node demand series (vocabulary only: "fill" became "demand"). Input ``[rows, horizon, input_dim]`` (one row per
node), output the next value ``[rows, 1]``: a recurrent network over the history, its last-step output, then
``Linear -> activation -> Linear``.

Attributes:
    GatedRecurrentUnitDemandPredictor: GRU forecaster.
    LongShortTermMemoryDemandPredictor: LSTM forecaster.
    build_demand_predictor: Build one by name (``"gru"`` or ``"lstm"``).

Example:
    >>> predictor = GatedRecurrentUnitDemandPredictor(hidden_dim=16)
    >>> predictor(torch.rand(40, 5, 1)).shape
    torch.Size([40, 1])
"""

from __future__ import annotations

import torch
from torch import nn

from .....exceptions import ConfigurationError
from ..modules import ActivationFunction


def _predictor_head(
    output_dim: int,
    hidden_dim: int,
    activation: str,
    af_param: float,
    threshold: float,
    replacement_value: float,
    n_params: int,
    uniform_range: list[float] | None,
) -> nn.Sequential:
    """``Linear -> activation -> Linear(1)`` head of the forecasters.

    Args:
        output_dim: Recurrent output dimension.
        hidden_dim: Head hidden dimension.
        activation: Activation name.
        af_param: Activation parameter.
        threshold: Activation clipping threshold.
        replacement_value: Activation clipping replacement value.
        n_params: Activation parameter count.
        uniform_range: Activation bounds.

    Returns:
        The head.
    """
    rng = (uniform_range[0], uniform_range[1]) if uniform_range else None
    return nn.Sequential(
        nn.Linear(output_dim, hidden_dim),
        ActivationFunction(activation, af_param, threshold, replacement_value, n_params, rng),
        nn.Linear(hidden_dim, 1),
    )


class GatedRecurrentUnitDemandPredictor(nn.Module):
    """GRU forecaster of the next demand of a node.

    Attributes:
        hidden_dim: Hidden state dimension.
        num_layers: GRU layers.
        bidirectional: Bidirectional GRU.
        gru: The GRU.
        predictor: Output head.
    """

    def __init__(
        self,
        input_dim: int = 1,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1,
        activation: str = "relu",
        af_param: float = 1.0,
        threshold: float = 6.0,
        replacement_value: float = 6.0,
        n_params: int = 3,
        uniform_range: list[float] | None = None,
        bidirectional: bool = False,
    ) -> None:
        """Build the forecaster.

        Args:
            input_dim: Features per time step.
            hidden_dim: Hidden state dimension.
            num_layers: GRU layers.
            dropout: Dropout between GRU layers.
            activation: Head activation.
            af_param: Activation parameter.
            threshold: Activation clipping threshold.
            replacement_value: Activation clipping replacement value.
            n_params: Activation parameter count.
            uniform_range: Activation bounds (default ``[0.125, 1/3]``).
            bidirectional: Bidirectional GRU.
        """
        super().__init__()
        uniform_range = uniform_range if uniform_range is not None else [0.125, 1 / 3]
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout,
            bidirectional=bidirectional,
        )
        output_dim = hidden_dim * 2 if bidirectional else hidden_dim
        self.predictor = _predictor_head(
            output_dim, hidden_dim, activation, af_param, threshold, replacement_value, n_params, uniform_range
        )

    def forward(self, demand_history: torch.Tensor) -> torch.Tensor:
        """Forecast the next demand.

        Args:
            demand_history: ``[rows, horizon, input_dim]``.

        Returns:
            ``[rows, 1]``.
        """
        output, _ = self.gru(demand_history)
        return self.predictor(output[:, -1, :])

    def init_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """Zero initial hidden state.

        Args:
            batch_size: Rows.
            device: Device.

        Returns:
            ``[num_layers * directions, batch_size, hidden_dim]``.
        """
        directions = 2 if self.bidirectional else 1
        return torch.zeros(self.num_layers * directions, batch_size, self.hidden_dim, device=device)


class LongShortTermMemoryDemandPredictor(nn.Module):
    """LSTM forecaster of the next demand of a node.

    Attributes:
        hidden_dim: Hidden state dimension.
        num_layers: LSTM layers.
        bidirectional: Bidirectional LSTM.
        lstm: The LSTM.
        predictor: Output head.
    """

    def __init__(
        self,
        input_dim: int = 1,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1,
        activation: str = "relu",
        af_param: float = 1.0,
        threshold: float = 6.0,
        replacement_value: float = 6.0,
        n_params: int = 3,
        uniform_range: list[float] | None = None,
        bidirectional: bool = False,
    ) -> None:
        """Build the forecaster.

        Args:
            input_dim: Features per time step.
            hidden_dim: Hidden state dimension.
            num_layers: LSTM layers.
            dropout: Dropout between LSTM layers.
            activation: Head activation.
            af_param: Activation parameter.
            threshold: Activation clipping threshold.
            replacement_value: Activation clipping replacement value.
            n_params: Activation parameter count.
            uniform_range: Activation bounds (default ``[0.125, 1/3]``).
            bidirectional: Bidirectional LSTM.
        """
        super().__init__()
        uniform_range = uniform_range if uniform_range is not None else [0.125, 1 / 3]
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout,
            bidirectional=bidirectional,
        )
        output_dim = hidden_dim * 2 if bidirectional else hidden_dim
        self.predictor = _predictor_head(
            output_dim, hidden_dim, activation, af_param, threshold, replacement_value, n_params, uniform_range
        )

    def forward(self, demand_history: torch.Tensor) -> torch.Tensor:
        """Forecast the next demand.

        Args:
            demand_history: ``[rows, horizon, input_dim]``.

        Returns:
            ``[rows, 1]``.
        """
        output, _ = self.lstm(demand_history)
        return self.predictor(output[:, -1, :])

    def get_embedding(self, demand_history: torch.Tensor) -> torch.Tensor:
        """Last-step LSTM output (the sequence embedding).

        Args:
            demand_history: ``[rows, horizon, input_dim]``.

        Returns:
            ``[rows, hidden_dim * directions]``.
        """
        output, _ = self.lstm(demand_history)
        return output[:, -1, :]


DEMAND_PREDICTORS: dict[str, type[nn.Module]] = {
    "gru": GatedRecurrentUnitDemandPredictor,
    "lstm": LongShortTermMemoryDemandPredictor,
}


def build_demand_predictor(predictor_type: str = "gru", **kwargs: object) -> nn.Module:
    """Build a demand forecaster by name.

    Args:
        predictor_type: ``"gru"`` or ``"lstm"``.
        kwargs: Constructor arguments.

    Returns:
        The forecaster.

    Raises:
        ConfigurationError: For an unknown type.
    """
    if predictor_type not in DEMAND_PREDICTORS:
        raise ConfigurationError(f"unknown demand predictor {predictor_type!r}; known: {sorted(DEMAND_PREDICTORS)}")
    return DEMAND_PREDICTORS[predictor_type](**kwargs)


__all__ = [
    "DEMAND_PREDICTORS",
    "GatedRecurrentUnitDemandPredictor",
    "LongShortTermMemoryDemandPredictor",
    "build_demand_predictor",
]
