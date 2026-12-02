"""Sparsely-gated mixture-of-experts layer with noisy top-k gating.

Adapted from WSmart-Route ``logic/src/models/subnets/modules/moe_layer.py`` ("Outrageously Large Neural Networks:
The Sparsely-Gated Mixture-of-Experts Layer", 2017, arXiv:1701.06538). Every input row is routed to its ``k`` best
experts out of ``num_experts``; the output is the gate-weighted sum of those experts' outputs.

Kept from upstream: the softmax is applied to the (noisy) gate logits *before* the top-k selection and the ``k``
kept gates are renormalised; the load estimate of the balancing loss uses the clean logits against thresholds
taken from those softmaxed values. Interface change: upstream computed the load-balancing loss and discarded it;
here it is kept in :attr:`MoE.aux_loss` (scaled by ``loss_coef``, default 0) so a caller can add it to its loss.
Nothing in the port adds it automatically, which matches upstream training. With ``loss_coef == 0`` the stored
value is detached; with a nonzero coefficient it stays attached to the autograd graph until the next forward pass.
Pickling and ``copy.deepcopy`` (rollout baselines, EMA copies, snapshots) always see a detached ``aux_loss``, so a
module that has just run a training forward can still be copied.

Attributes:
    MoE: Mixture-of-experts layer.

Example:
    >>> moe = MoE(input_size=16, output_size=16, num_experts=4, k=2)
    >>> moe(torch.randn(2, 10, 16)).shape
    torch.Size([2, 10, 16])
"""

from __future__ import annotations

from typing import Any, cast

import torch
from torch import nn
from torch.distributions.normal import Normal

from .....exceptions import ConfigurationError
from .moe_dispatcher import SparseDispatcher


class MoE(nn.Module):
    """Mixture of experts with noisy top-k gating.

    Attributes:
        noisy_gating: Add learned Gaussian noise to the gate logits in training.
        num_experts: Number of experts.
        output_size: Output dimension.
        input_size: Input dimension.
        k: Experts used per row.
        experts: The experts.
        w_gate: Gate weights ``[input_size, num_experts]`` (zero-initialised, as upstream).
        w_noise: Noise-scale weights ``[input_size, num_experts]``.
        aux_loss: Load-balancing loss of the last forward pass (``loss_coef`` times the squared coefficients of
            variation of expert importance and load). Attached to the graph only when ``loss_coef != 0``.
    """

    mean: torch.Tensor
    std: torch.Tensor

    def __init__(
        self,
        input_size: int,
        output_size: int,
        num_neurons: list[int] | None = None,
        experts: nn.ModuleList | list[nn.Module] | None = None,
        hidden_act: str = "ReLU",
        out_bias: bool = True,
        num_experts: int = 4,
        k: int = 2,
        noisy_gating: bool = True,
        **kwargs: Any,
    ) -> None:
        """Build the layer.

        Args:
            input_size: Input dimension.
            output_size: Output dimension.
            num_neurons: Hidden widths of MLP experts (None or empty: each expert is one linear map).
            experts: Pre-built experts (overrides ``num_neurons``).
            hidden_act: ``torch.nn`` activation class name of the MLP experts.
            out_bias: Bias in the last linear map of each expert.
            num_experts: Number of experts.
            k: Experts per row.
            noisy_gating: Noisy gating in training.
            kwargs: Ignored.

        Raises:
            ConfigurationError: If ``k > num_experts`` or ``hidden_act`` is not a ``torch.nn`` class.
        """
        super().__init__()
        if k > num_experts:
            raise ConfigurationError(f"MoE: k ({k}) must not exceed num_experts ({num_experts})")
        self.noisy_gating = noisy_gating
        self.num_experts = num_experts
        self.output_size = output_size
        self.input_size = input_size
        self.k = k

        if experts is not None:
            self.experts = experts if isinstance(experts, nn.ModuleList) else nn.ModuleList(experts)
        elif num_neurons:
            act_cls = getattr(nn, hidden_act, None)
            if act_cls is None:
                raise ConfigurationError(f"MoE: unknown activation {hidden_act!r} (a torch.nn class name)")

            def build_mlp(dims: list[int]) -> nn.Sequential:
                layers: list[nn.Module] = []
                in_dim = input_size
                for hidden in dims:
                    layers.append(nn.Linear(in_dim, hidden))
                    layers.append(act_cls())
                    in_dim = hidden
                layers.append(nn.Linear(in_dim, output_size, bias=out_bias))
                return nn.Sequential(*layers)

            self.experts = nn.ModuleList([build_mlp(list(num_neurons)) for _ in range(num_experts)])
        else:
            self.experts = nn.ModuleList(
                [nn.Linear(input_size, output_size, bias=out_bias) for _ in range(num_experts)]
            )

        self.w_gate = nn.Parameter(torch.zeros(input_size, num_experts), requires_grad=True)
        self.w_noise = nn.Parameter(torch.zeros(input_size, num_experts), requires_grad=True)
        self.softplus = nn.Softplus()
        self.softmax = nn.Softmax(-1)
        self.register_buffer("mean", torch.tensor([0.0]))
        self.register_buffer("std", torch.tensor([1.0]))
        self.aux_loss: torch.Tensor = torch.zeros(())

    def __getstate__(self) -> dict[str, Any]:
        """State for pickling and ``copy.deepcopy`` with :attr:`aux_loss` detached from the autograd graph.

        Returns:
            A shallow copy of ``__dict__``.
        """
        state = self.__dict__.copy()
        aux_loss = state.get("aux_loss")
        if isinstance(aux_loss, torch.Tensor):
            state["aux_loss"] = aux_loss.detach()
        return state

    @staticmethod
    def cv_squared(x: torch.Tensor) -> torch.Tensor:
        """Squared coefficient of variation (0 for a single value).

        Args:
            x: Non-negative values ``[n]``.

        Returns:
            Scalar tensor.
        """
        eps = 1e-10
        if x.shape[0] == 1:
            return torch.zeros((), device=x.device, dtype=torch.float32)
        return x.float().var() / (x.float().mean() ** 2 + eps)

    @staticmethod
    def _gates_to_load(gates: torch.Tensor) -> torch.Tensor:
        """Rows routed to each expert.

        Args:
            gates: ``[B, num_experts]``.

        Returns:
            ``[num_experts]``.
        """
        return (gates > 0).sum(0)

    def _prob_in_top_k(
        self,
        clean_values: torch.Tensor,
        noisy_values: torch.Tensor,
        noise_stddev: torch.Tensor,
        noisy_top_values: torch.Tensor,
    ) -> torch.Tensor:
        """Differentiable probability that each expert is in the top k under the gating noise.

        Args:
            clean_values: Clean logits ``[B, num_experts]``.
            noisy_values: Noisy logits ``[B, num_experts]``.
            noise_stddev: Noise standard deviations ``[B, num_experts]``.
            noisy_top_values: The ``k + 1`` largest gate values ``[B, k + 1]``.

        Returns:
            ``[B, num_experts]``.
        """
        batch = clean_values.size(0)
        m = noisy_top_values.size(1)
        top_values_flat = noisy_top_values.flatten()
        threshold_positions_if_in = torch.arange(batch, device=clean_values.device) * m + self.k
        threshold_if_in = torch.unsqueeze(torch.gather(top_values_flat, 0, threshold_positions_if_in), 1)
        is_in = torch.gt(noisy_values, threshold_if_in)
        threshold_positions_if_out = threshold_positions_if_in - 1
        threshold_if_out = torch.unsqueeze(torch.gather(top_values_flat, 0, threshold_positions_if_out), 1)
        normal = Normal(self.mean, self.std)
        prob_if_in = normal.cdf((clean_values - threshold_if_in) / noise_stddev)
        prob_if_out = normal.cdf((clean_values - threshold_if_out) / noise_stddev)
        return torch.where(is_in, prob_if_in, prob_if_out)

    def noisy_top_k_gating(
        self, x: torch.Tensor, train: bool, noise_epsilon: float = 1e-2
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sparse gates of every row.

        Args:
            x: ``[B, input_size]``.
            train: Add the gating noise (when ``noisy_gating``).
            noise_epsilon: Minimum noise standard deviation.

        Returns:
            ``(gates [B, num_experts], load [num_experts])``.
        """
        clean_logits = x @ self.w_gate
        noisy_logits: torch.Tensor | None = None
        noise_stddev: torch.Tensor | None = None
        if self.noisy_gating and train:
            raw_noise_stddev = x @ self.w_noise
            noise_stddev = self.softplus(raw_noise_stddev) + noise_epsilon
            noisy_logits = clean_logits + torch.randn_like(clean_logits) * noise_stddev
            logits = noisy_logits
        else:
            logits = clean_logits

        logits = self.softmax(logits)
        top_logits, top_indices = logits.topk(min(self.k + 1, self.num_experts), dim=-1)
        top_k_logits = top_logits[:, : self.k]
        top_k_indices = top_indices[:, : self.k]
        top_k_gates = top_k_logits / (top_k_logits.sum(1, keepdim=True) + 1e-6)
        gates = torch.zeros_like(logits).scatter(-1, top_k_indices, top_k_gates)

        if self.noisy_gating and self.k < self.num_experts and train:
            load = self._prob_in_top_k(
                clean_logits, cast(torch.Tensor, noisy_logits), cast(torch.Tensor, noise_stddev), top_logits
            ).sum(0)
        else:
            load = self._gates_to_load(gates)
        return gates, load

    def forward(self, x: torch.Tensor, loss_coef: float = 0.0) -> torch.Tensor:
        """Route every row of ``x`` through its top-k experts.

        Args:
            x: ``[..., input_size]``.
            loss_coef: Scale of the load-balancing loss stored in :attr:`aux_loss`.

        Returns:
            ``[..., output_size]``.
        """
        output_shape = [*x.shape[:-1], self.output_size]
        flat = x.reshape(-1, self.input_size)
        gates, load = self.noisy_top_k_gating(flat, self.training)
        importance = gates.sum(0)
        aux_loss = (self.cv_squared(importance) + self.cv_squared(load)) * loss_coef
        # Keep the graph only when a caller may back-propagate the loss; a graph tensor on the module would otherwise
        # pin the last forward's graph in memory and break copy.deepcopy.
        self.aux_loss = aux_loss if loss_coef != 0 else aux_loss.detach()
        dispatcher = SparseDispatcher(self.num_experts, gates)
        expert_inputs = dispatcher.dispatch(flat)
        expert_outputs = [self.experts[i](expert_inputs[i]) for i in range(self.num_experts)]
        return dispatcher.combine(expert_outputs).to(x.dtype).reshape(output_shape)


__all__ = ["MoE"]
