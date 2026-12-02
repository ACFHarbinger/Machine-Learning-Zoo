"""Neural Controlled Differential Equation (Neural CDE) for irregularly sampled time series.

Reference: "Neural Controlled Differential Equations for Irregular Time Series", 2020, arXiv:2005.08926.

Observations ``(t_i, x_i)`` are turned into a continuous control path ``X(t)`` by interpolation, the hidden state
starts at ``z(t_0) = zeta_theta(X(t_0))`` and evolves by the controlled differential equation::

    dz(t) = f_theta(z(t)) dX(t)     i.e.     dz/dt = f_theta(z(t)) dX/dt(t)

where ``f_theta: R^h -> R^{h x c}`` is an MLP whose last activation is ``tanh`` (as in the paper). A linear
readout of ``z(t_n)`` gives the prediction. Following the paper, time itself is appended to the observations as
an extra channel, so ``X`` is ``c = input_dim + 1`` dimensional and the model sees the sampling times.

Pieces (each usable alone):

* :class:`LinearSpline` -- piecewise-linear interpolation of the knots.
* :class:`HermiteCubicSpline` -- cubic Hermite interpolation whose knot derivatives are backward differences
  (C^1, interpolates the knots exactly, and causal: the piece on ``[t_i, t_{i+1}]`` uses only ``x_{i-1..i+1}``).
  Note: the 2020 paper uses a natural cubic spline (C^2, but non-causal: every piece depends on all knots). The
  backward-difference Hermite spline is the causal alternative recommended by later Neural CDE work ("Neural
  Controlled Differential Equations for Online Prediction Tasks", 2021, arXiv:2106.11028); it is the default here
  because it allows online use. A natural cubic spline is not implemented.
* :class:`RK4Solver` -- classical fixed-step 4th-order Runge-Kutta with per-sample start/end times.
* :class:`CDEVectorField` -- the MLP ``f_theta``.

Both splines store per-interval cubic coefficients ``X(t) = a + b s + c s^2 + d s^3`` with ``s = t - t_i``,
support per-sample knot times ``(B, L)`` (so every series may be sampled at its own irregular times) and expose
``derivative(t, piece=i)`` so the solver integrates each knot interval with that interval's polynomial only.
No ``torchcde`` / ``torchdiffeq`` dependency.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import nn

from ...exceptions import ConfigurationError, DataError
from ...utils.registry import register_model
from ..base import BaseModel
from .seqmix_common import check_choice

__all__ = [
    "CDEVectorField",
    "HermiteCubicSpline",
    "LinearSpline",
    "NeuralCDE",
    "NeuralCDEConfig",
    "RK4Solver",
    "make_spline",
]


def _broadcast_times(times: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    """Return knot times as ``(B, L)`` for ``values (B, L, C)``, validating shape and strict monotonicity."""
    if values.dim() != 3:
        raise DataError(f"values must be (B, L, C), got shape {tuple(values.shape)}")
    bsz, length, _ = values.shape
    if length < 2:
        raise DataError(f"a spline needs at least 2 knots, got {length}")
    if times.dim() == 1:
        times = times.unsqueeze(0).expand(bsz, length)
    if times.shape != (bsz, length):
        raise DataError(f"times must be (L,) or (B, L) = {(bsz, length)}, got {tuple(times.shape)}")
    if not bool((times[:, 1:] > times[:, :-1]).all()):
        raise DataError("knot times must be strictly increasing along each series")
    return times.to(values.dtype)


class _CubicPiecewise:
    """Per-interval cubic ``a + b s + c s^2 + d s^3`` (``s = t - t_i``) with batched evaluation."""

    times: torch.Tensor  # (B, L)
    a: torch.Tensor  # (B, L - 1, C)
    b: torch.Tensor
    c: torch.Tensor
    d: torch.Tensor

    @property
    def n_pieces(self) -> int:
        """Number of knot intervals ``L - 1``."""
        return self.times.shape[1] - 1

    @property
    def t_start(self) -> torch.Tensor:
        """First knot time per series ``(B,)``."""
        return self.times[:, 0]

    @property
    def t_end(self) -> torch.Tensor:
        """Last knot time per series ``(B,)``."""
        return self.times[:, -1]

    def _locate(self, t: torch.Tensor, piece: int | None) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(index (B, M), s (B, M))`` for query times ``t`` of shape ``(B,)`` or ``(B, M)``."""
        t = t.to(self.times.dtype)
        if t.dim() == 0:
            t = t.expand(self.times.shape[0])
        if t.dim() == 1:
            t = t.unsqueeze(1)
        if piece is None:
            idx = torch.searchsorted(self.times.contiguous(), t.contiguous(), right=True) - 1
            idx = idx.clamp(0, self.n_pieces - 1)
        else:
            idx = torch.full_like(t, piece, dtype=torch.long)
        s = t - self.times.gather(1, idx)
        return idx, s

    def _gather(self, coeff: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        return coeff.gather(1, idx.unsqueeze(-1).expand(-1, -1, coeff.shape[-1]))

    def evaluate(self, t: torch.Tensor, piece: int | None = None) -> torch.Tensor:
        """Evaluate ``X(t)``.

        Args:
            t: Query times ``(B,)`` or ``(B, M)`` (a scalar is broadcast over the batch).
            piece: Force the polynomial of interval ``piece`` instead of locating ``t``.

        Returns:
            ``(B, C)`` for ``(B,)`` queries, else ``(B, M, C)``.
        """
        squeeze = t.dim() <= 1
        idx, s = self._locate(t, piece)
        s = s.unsqueeze(-1)
        a, b, c, d = (self._gather(x, idx) for x in (self.a, self.b, self.c, self.d))
        out = a + s * (b + s * (c + s * d))
        return out.squeeze(1) if squeeze else out

    def derivative(self, t: torch.Tensor, piece: int | None = None) -> torch.Tensor:
        """Evaluate ``dX/dt(t)``; same arguments and shapes as :meth:`evaluate`."""
        squeeze = t.dim() <= 1
        idx, s = self._locate(t, piece)
        s = s.unsqueeze(-1)
        b, c, d = (self._gather(x, idx) for x in (self.b, self.c, self.d))
        out = b + s * (2 * c + 3 * s * d)
        return out.squeeze(1) if squeeze else out


class LinearSpline(_CubicPiecewise):
    """Piecewise-linear interpolation of ``(times, values)``; ``dX/dt`` is constant on each interval."""

    def __init__(self, times: torch.Tensor, values: torch.Tensor) -> None:
        """Fit the spline.

        Args:
            times: Strictly increasing knot times ``(L,)`` or per-series ``(B, L)``.
            values: Observations ``(B, L, C)``.

        Raises:
            DataError: On bad shapes or non-increasing times.
        """
        self.times = _broadcast_times(times, values)
        dt = (self.times[:, 1:] - self.times[:, :-1]).unsqueeze(-1)
        self.a = values[:, :-1]
        self.b = (values[:, 1:] - values[:, :-1]) / dt
        self.c = torch.zeros_like(self.a)
        self.d = torch.zeros_like(self.a)


class HermiteCubicSpline(_CubicPiecewise):
    """Cubic Hermite interpolation with backward-difference knot derivatives.

    At knot ``i >= 1`` the derivative is ``m_i = (x_i - x_{i-1}) / (t_i - t_{i-1})`` and ``m_0 = m_1``. On
    ``[t_i, t_{i+1}]`` with ``h = t_{i+1} - t_i`` and ``delta = (x_{i+1} - x_i) / h`` the standard Hermite
    coefficients are ``a = x_i``, ``b = m_i``, ``c = (3 delta - 2 m_i - m_{i+1}) / h`` and
    ``d = (m_i + m_{i+1} - 2 delta) / h^2``. Since ``m_{i+1} = delta`` this simplifies to
    ``c = 2 (delta - m_i) / h`` and ``d = (m_i - delta) / h^2``.
    """

    def __init__(self, times: torch.Tensor, values: torch.Tensor) -> None:
        """Fit the spline.

        Args:
            times: Strictly increasing knot times ``(L,)`` or per-series ``(B, L)``.
            values: Observations ``(B, L, C)``.

        Raises:
            DataError: On bad shapes or non-increasing times.
        """
        self.times = _broadcast_times(times, values)
        h = (self.times[:, 1:] - self.times[:, :-1]).unsqueeze(-1)  # (B, L-1, 1)
        delta = (values[:, 1:] - values[:, :-1]) / h  # slope of each interval
        m = torch.cat([delta[:, :1], delta], dim=1)  # m_0 = m_1, m_i = backward difference
        m_i, m_next = m[:, :-1], m[:, 1:]
        self.a = values[:, :-1]
        self.b = m_i
        self.c = (3 * delta - 2 * m_i - m_next) / h
        self.d = (m_i + m_next - 2 * delta) / h**2


def make_spline(kind: str, times: torch.Tensor, values: torch.Tensor) -> LinearSpline | HermiteCubicSpline:
    """Build a ``"linear"`` or ``"hermite"`` spline of ``values (B, L, C)`` at ``times``."""
    check_choice("interpolation", kind, ("linear", "hermite"))
    return LinearSpline(times, values) if kind == "linear" else HermiteCubicSpline(times, values)


class RK4Solver:
    """Classical fixed-step RK4 for ``dz/dt = f(t, z)`` with per-sample time spans."""

    def __init__(self, n_steps: int = 1) -> None:
        """Initialise the solver.

        Args:
            n_steps: RK4 steps per call to :meth:`integrate`.

        Raises:
            ConfigurationError: If ``n_steps < 1``.
        """
        if n_steps < 1:
            raise ConfigurationError(f"n_steps must be >= 1, got {n_steps}")
        self.n_steps = n_steps

    @staticmethod
    def step(
        func: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        t: torch.Tensor,
        z: torch.Tensor,
        h: torch.Tensor,
    ) -> torch.Tensor:
        """One RK4 step.

        Args:
            func: Vector field ``f(t (B,), z (B, H)) -> (B, H)``.
            t: Current time per sample ``(B,)``.
            z: Current state ``(B, H)``.
            h: Step size per sample ``(B,)``.

        Returns:
            ``z(t + h)`` estimate ``(B, H)``.
        """
        hh = h.unsqueeze(-1)
        k1 = func(t, z)
        k2 = func(t + h / 2, z + hh / 2 * k1)
        k3 = func(t + h / 2, z + hh / 2 * k2)
        k4 = func(t + h, z + hh * k3)
        return z + hh / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

    def integrate(
        self,
        func: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        z0: torch.Tensor,
        t0: torch.Tensor,
        t1: torch.Tensor,
    ) -> torch.Tensor:
        """Integrate from ``t0`` to ``t1`` (each ``(B,)``) in ``n_steps`` equal steps; returns ``z(t1)``."""
        h = (t1 - t0) / self.n_steps
        z, t = z0, t0
        for _ in range(self.n_steps):
            z = self.step(func, t, z, h)
            t = t + h
        return z


class CDEVectorField(nn.Module):
    """``f_theta: R^h -> R^{h x c}``: MLP with ReLU hidden layers and a final ``tanh``."""

    def __init__(self, hidden_dim: int, input_channels: int, width: int, n_layers: int) -> None:
        """Initialise the vector field.

        Args:
            hidden_dim: CDE state size ``h``.
            input_channels: Control-path channels ``c``.
            width: Hidden width of the MLP.
            n_layers: Number of hidden layers (``>= 1``).
        """
        super().__init__()
        self.hidden_dim = hidden_dim
        self.input_channels = input_channels
        layers: list[nn.Module] = [nn.Linear(hidden_dim, width), nn.ReLU()]
        for _ in range(n_layers - 1):
            layers += [nn.Linear(width, width), nn.ReLU()]
        layers += [nn.Linear(width, hidden_dim * input_channels), nn.Tanh()]
        self.net = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Return the matrix ``f_theta(z)`` of shape ``(B, h, c)`` for ``z (B, h)``."""
        return self.net(z).view(z.shape[0], self.hidden_dim, self.input_channels)


@dataclass
class NeuralCDEConfig:
    """Constructor arguments of :class:`NeuralCDE`.

    Attributes:
        input_dim: Observed channels per time step (time is appended when ``include_time``).
        hidden_dim: CDE state size.
        n_layers: Hidden layers of ``f_theta``.
        output_dim: Readout width.
        output_type: ``"prediction"`` or ``"embedding"``.
        vector_field_width: Hidden width of ``f_theta``.
        interpolation: ``"hermite"`` (cubic Hermite, backward differences) or ``"linear"``.
        include_time: Append the observation time as a channel (as in the paper).
        rk4_steps: RK4 steps per knot interval.
    """

    input_dim: int
    hidden_dim: int
    n_layers: int
    output_dim: int
    output_type: str = "prediction"
    vector_field_width: int = 64
    interpolation: str = "hermite"
    include_time: bool = True
    rk4_steps: int = 1


@register_model("neural_cde")
class NeuralCDE(BaseModel):
    """Neural CDE sequence model behind the LSTM/GRU contract, with optional irregular sampling times."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        n_layers: int,
        output_dim: int,
        output_type: str = "prediction",
        vector_field_width: int = 64,
        interpolation: str = "hermite",
        include_time: bool = True,
        rk4_steps: int = 1,
    ) -> None:
        """Initialise the model.

        Args:
            input_dim: Observed channels per time step.
            hidden_dim: CDE state size ``h``.
            n_layers: Hidden layers of the vector-field MLP (``>= 1``).
            output_dim: Readout width.
            output_type: ``"prediction"`` or ``"embedding"``.
            vector_field_width: Hidden width of the vector-field MLP.
            interpolation: ``"hermite"`` or ``"linear"`` control path.
            include_time: Append time as a channel of ``X``.
            rk4_steps: RK4 steps per knot interval.

        Raises:
            ConfigurationError: On non-positive sizes or unknown options.
        """
        super().__init__()
        for arg_name, arg in (
            ("input_dim", input_dim),
            ("hidden_dim", hidden_dim),
            ("n_layers", n_layers),
            ("output_dim", output_dim),
            ("vector_field_width", vector_field_width),
        ):
            if arg < 1:
                raise ConfigurationError(f"{arg_name} must be >= 1, got {arg}")
        self.output_type = check_choice("output_type", output_type, ("prediction", "embedding"))
        self.interpolation = check_choice("interpolation", interpolation, ("linear", "hermite"))
        self.include_time = include_time
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.input_channels = input_dim + int(include_time)
        self.solver = RK4Solver(rk4_steps)
        self.initial = nn.Linear(self.input_channels, hidden_dim)
        self.func = CDEVectorField(hidden_dim, self.input_channels, vector_field_width, n_layers)
        self.fc = nn.Linear(hidden_dim, output_dim)

    @classmethod
    def from_config(cls, cfg: NeuralCDEConfig) -> NeuralCDE:
        """Build the model from a :class:`NeuralCDEConfig`."""
        return cls(**vars(cfg))

    def control_path(self, x: torch.Tensor, times: torch.Tensor | None = None) -> LinearSpline | HermiteCubicSpline:
        """Build the control path ``X`` from observations.

        Args:
            x: Observations ``(B, L, input_dim)``.
            times: Observation times ``(L,)`` or ``(B, L)``; ``0, 1, ..., L-1`` when ``None``.

        Returns:
            The fitted spline over ``c = input_dim (+1)`` channels.
        """
        bsz, length, _ = x.shape
        if times is None:
            times = torch.arange(length, device=x.device, dtype=x.dtype)
        if times.dim() == 1:
            times = times.unsqueeze(0).expand(bsz, length)
        times = times.to(device=x.device, dtype=x.dtype)
        values = torch.cat([times.unsqueeze(-1), x], dim=-1) if self.include_time else x
        return make_spline(self.interpolation, times, values)

    def encode(self, x: torch.Tensor, times: torch.Tensor | None = None) -> torch.Tensor:
        """Solve the CDE and return ``z`` at every observation time, ``(B, L, hidden_dim)``."""
        path = self.control_path(x, times)
        z = self.initial(path.evaluate(path.t_start))
        states = [z]
        for i in range(path.n_pieces):

            def field(t: torch.Tensor, z_: torch.Tensor, piece: int = i) -> torch.Tensor:
                dxdt = path.derivative(t, piece=piece)  # (B, c)
                return torch.einsum("bhc,bc->bh", self.func(z_), dxdt)

            z = self.solver.integrate(field, z, path.times[:, i], path.times[:, i + 1])
            states.append(z)
        return torch.stack(states, dim=1)

    def forward(
        self,
        x: torch.Tensor,
        return_embedding: bool | None = None,
        return_sequence: bool = False,
        times: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Observations ``(B, L, input_dim)`` with ``L >= 2``.
            return_embedding: Override ``output_type``; ``True`` skips the readout.
            return_sequence: Return ``z`` / predictions at every observation time ``(B, L, *)``.
            times: Observation times ``(L,)`` or per-series ``(B, L)`` (strictly increasing).

        Returns:
            ``(B, output_dim)`` / ``(B, L, output_dim)`` or the matching ``hidden_dim`` embeddings.
        """
        z = self.encode(x, times)
        state = z if return_sequence else z[:, -1]
        should_return_embedding = (
            return_embedding if return_embedding is not None else (self.output_type == "embedding")
        )
        if should_return_embedding:
            return state
        return self.fc(state)
