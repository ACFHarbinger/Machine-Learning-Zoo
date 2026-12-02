"""Activation function selected by name, with optional output threshold clipping.

Adapted from WSmart-Route ``logic/src/models/subnets/modules/activation_function.py``. The zoo's
``src/models/modules/activation_function.py`` has no configuration-object constructor and different defaults,
so the NCO models use this port.

Attributes:
    ActivationFunction: Named activation module.

Example:
    >>> act = ActivationFunction("relu")  # outputs above 6.0 are clipped to 6.0 (config defaults)
    >>> act = ActivationFunction(activation_config=ActivationConfig(name="gelu", threshold=0.0))
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
from torch import nn

from .....exceptions import ConfigurationError
from .configs import ActivationConfig

_CAPITALISED = {
    "tanh": "Tanh",
    "tanhshrink": "Tanhshrink",
    "sigmoid": "Sigmoid",
    "logsigmoid": "LogSigmoid",
    "softsign": "Softsign",
    "mish": "Mish",
    "hardswish": "Hardswish",
    "hardsigmoid": "Hardsigmoid",
}


class ActivationFunction(nn.Module):
    """Named activation; values above ``threshold`` are replaced by ``replacement_value`` when both are set.

    Supported names: relu, leakyrelu, silu, selu, elu, celu, gelu, gelu_tanh, prelu, rrelu, tanh, tanhshrink,
    sigmoid, logsigmoid, softsign, mish, hardswish, hardsigmoid, hardshrink, hardtanh, glu, threshold, softplus.

    Attributes:
        activation: Underlying torch module.
        apply_threshold: Whether the output clipping is active.
        tval: Clipping threshold.
        rval: Clipping replacement value.
    """

    def __init__(
        self,
        af_name: str | None = None,
        fparam: float | None = None,
        tval: float | None = None,
        rval: float | None = None,
        n_params: int | None = None,
        urange: tuple[float, float] | None = None,
        inplace: bool | None = False,
        activation_config: ActivationConfig | None = None,
    ) -> None:
        """Build the activation (an explicit ``activation_config`` overrides the individual arguments).

        Args:
            af_name: Activation name (default ``"relu"``).
            fparam: Primary parameter (default 1.0).
            tval: Clipping threshold (default 6.0).
            rval: Clipping replacement value (default 6.0).
            n_params: PReLU parameter count (default 3).
            urange: ``(lower, upper)`` bounds (default ``(0.125, 1/3)``).
            inplace: In-place operation where supported.
            activation_config: Full configuration.

        Raises:
            ConfigurationError: For an unknown activation name.
        """
        super().__init__()
        if activation_config is None:
            activation_config = ActivationConfig(
                name=af_name if af_name is not None else "relu",
                param=fparam if fparam is not None else 1.0,
                threshold=tval if tval is not None else 6.0,
                replacement_value=rval if rval is not None else 6.0,
                n_params=n_params if n_params is not None else 3,
                range=list(urange) if urange is not None else [0.125, 1 / 3],
            )
        name = activation_config.name
        fparam = activation_config.param
        tval = activation_config.threshold
        rval = activation_config.replacement_value
        urange_tuple = (
            (activation_config.range[0], activation_config.range[1])
            if activation_config.range and len(activation_config.range) >= 2
            else None
        )
        if tval and rval is None and name != "softplus":
            rval = tval
        self.activation = self._get_activation_module(
            name, fparam, tval, rval, activation_config.n_params, urange_tuple, bool(inplace)
        )
        if isinstance(self.activation, nn.PReLU):
            self.init_parameters()
        self.apply_threshold = bool(tval and rval and not isinstance(self.activation, nn.Threshold))
        self.tval = tval
        self.rval = rval

    @staticmethod
    def _get_activation_module(
        name: str,
        fparam: float | None,
        tval: float | None,
        rval: float | None,
        n_params: int | None,
        urange: tuple[float, float] | None,
        inplace: bool,
    ) -> nn.Module:
        """Instantiate the torch activation.

        Args:
            name: Activation name.
            fparam: Primary parameter.
            tval: Threshold.
            rval: Replacement value.
            n_params: PReLU parameter count.
            urange: Bounds.
            inplace: In-place flag.

        Returns:
            The torch module.

        Raises:
            ConfigurationError: For an unknown name.
        """
        simple: dict[str, Callable[[], nn.Module]] = {
            "relu": lambda: nn.ReLU(inplace=inplace),
            "leakyrelu": lambda: nn.LeakyReLU(inplace=inplace, negative_slope=fparam if fparam is not None else 1e-2),
            "silu": lambda: nn.SiLU(inplace=inplace),
            "selu": lambda: nn.SELU(inplace=inplace),
            "elu": lambda: nn.ELU(inplace=inplace, alpha=fparam if fparam is not None else 1.0),
            "celu": lambda: nn.CELU(inplace=inplace, alpha=fparam if fparam is not None else 1.0),
            "gelu": lambda: nn.GELU(),
            "gelu_tanh": lambda: nn.GELU(approximate="tanh"),
            "prelu": lambda: nn.PReLU(num_parameters=n_params if n_params else 1, init=fparam if fparam else 0.25),
            "rrelu": lambda: nn.RReLU(
                inplace=inplace,
                lower=urange[0] if urange else 1.0 / 8,
                upper=urange[1] if urange else 1.0 / 3,
            ),
        }
        if name in simple:
            return simple[name]()
        if name in _CAPITALISED:
            cls = getattr(nn, _CAPITALISED[name])
            return cls(inplace=inplace) if hasattr(cls, "inplace") else cls()
        if name == "hardshrink":
            return nn.Hardshrink(lambd=fparam if fparam is not None else 0.5)
        if name == "hardtanh":
            return nn.Hardtanh(
                inplace=inplace, min_val=urange[0] if urange else -1.0, max_val=urange[1] if urange else 1.0
            )
        if name == "glu":
            return nn.GLU(dim=int(fparam) if fparam is not None else -1)
        if name == "threshold":
            return nn.Threshold(
                inplace=inplace,
                threshold=tval if tval is not None else 0.0,
                value=rval if rval is not None else 0.0,
            )
        if name == "softplus":
            return nn.Softplus(
                beta=int(fparam) if fparam is not None else 1, threshold=int(tval) if tval is not None else 20
            )
        raise ConfigurationError(f"Unknown activation function: {name}")

    def init_parameters(self) -> None:
        """Uniform ``+-1/sqrt(fan)`` initialisation of the learnable parameters."""
        for param in self.parameters():
            stdv = 1.0 / math.sqrt(param.size(-1))
            param.data.uniform_(-stdv, stdv)

    def forward(self, input: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Apply the activation.

        Args:
            input: Input tensor.
            mask: Unused (uniform module signature).

        Returns:
            Activated tensor.
        """
        out = self.activation(input)
        if self.apply_threshold:
            out = torch.where(out > self.tval, torch.as_tensor(self.rval, dtype=out.dtype, device=out.device), out)
        return out


__all__ = ["ActivationFunction"]
