"""
Slot Attention: iterative competitive binding of set elements to ``K`` exchangeable slots.

Each iteration normalises the attention logits with a softmax over the *slots* (so slots compete
for every input), renormalises the weights over the inputs into a weighted mean, and updates every
slot with a shared GRU followed by a residual MLP::

    attn   = softmax_K(k(inputs) q(slots)^T / sqrt(D)) + eps
    updates = (attn / sum_N attn)^T v(inputs)
    slots  = GRU(updates, slots);  slots = slots + MLP(LN(slots))

Initial slots are sampled from a learned diagonal Gaussian, so the slots are exchangeable; given the
initial slots the module is permutation-invariant over inputs and permutation-equivariant over slots.

``SlotSetAutoEncoder`` wraps the module for unordered point sets: a per-point MLP encoder, Slot
Attention, and a per-slot Gaussian-component decoder whose mixture weights play the role of the
paper's alpha masks. It is trained by the negative log-likelihood of the points under that mixture.

Reference:
    Object-Centric Learning with Slot Attention, 2020, arXiv:2006.15055 (NeurIPS 2020).
"""

from __future__ import annotations

import math
from typing import cast

import torch
from torch import nn

from ...utils.registry import register_model
from ..base import BaseModel

__all__ = ["SlotAttention", "SlotSetAutoEncoder"]


@register_model("slot_attention")
class SlotAttention(BaseModel):
    """Slot Attention module.

    Attributes:
        num_slots: Number of slots ``K``.
        num_iterations: Number of attention/GRU iterations ``T``.
        slot_dim: Slot feature size.
        eps: Constant added to the attention before renormalising over inputs.
        output_type: Kept for interface uniformity; the module always returns slots.
    """

    def __init__(
        self,
        input_dim: int,
        num_slots: int = 4,
        slot_dim: int = 64,
        num_iterations: int = 3,
        mlp_hidden_dim: int = 128,
        eps: float = 1e-8,
        output_type: str = "embedding",
    ) -> None:
        """Initialise the module.

        Args:
            input_dim: Feature size of each input element.
            num_slots: Number of slots ``K``.
            slot_dim: Slot feature size ``D``.
            num_iterations: Number of iterations ``T`` (the paper uses 3).
            mlp_hidden_dim: Hidden size of the residual slot MLP.
            eps: Attention epsilon for numerical stability.
            output_type: Interface attribute; slots are always returned.
        """
        super().__init__()
        self.num_slots = num_slots
        self.num_iterations = num_iterations
        self.slot_dim = slot_dim
        self.eps = eps
        self.output_type = output_type
        self.scale = 1.0 / math.sqrt(slot_dim)

        self.norm_inputs = nn.LayerNorm(input_dim)
        self.norm_slots = nn.LayerNorm(slot_dim)
        self.norm_mlp = nn.LayerNorm(slot_dim)
        self.project_q = nn.Linear(slot_dim, slot_dim, bias=False)
        self.project_k = nn.Linear(input_dim, slot_dim, bias=False)
        self.project_v = nn.Linear(input_dim, slot_dim, bias=False)
        self.gru = nn.GRUCell(slot_dim, slot_dim)
        self.mlp = nn.Sequential(nn.Linear(slot_dim, mlp_hidden_dim), nn.ReLU(), nn.Linear(mlp_hidden_dim, slot_dim))

        self.slots_mu = nn.Parameter(torch.empty(1, 1, slot_dim))
        self.slots_log_sigma = nn.Parameter(torch.empty(1, 1, slot_dim))
        nn.init.xavier_uniform_(self.slots_mu)
        nn.init.xavier_uniform_(self.slots_log_sigma)

    def sample_slots(
        self, batch_size: int, num_slots: int | None = None, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        """Draw initial slots from the learned Gaussian.

        Args:
            batch_size: Batch size ``B``.
            num_slots: Number of slots (defaults to ``self.num_slots``).
            generator: Optional random generator for reproducible sampling.

        Returns:
            Tensor of shape ``(B, K, slot_dim)``.
        """
        k = num_slots or self.num_slots
        noise = torch.randn(
            batch_size, k, self.slot_dim, generator=generator, device=self.slots_mu.device, dtype=self.slots_mu.dtype
        )
        return self.slots_mu + self.slots_log_sigma.exp() * noise

    def forward(  # type: ignore[override]
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        slots_init: torch.Tensor | None = None,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Bind the inputs to slots.

        Args:
            x: Input sets ``(B, N, input_dim)``.
            mask: Optional boolean mask ``(B, N)``; ``True`` marks real elements.
            slots_init: Optional initial slots ``(B, K, slot_dim)``; sampled when omitted.
            return_attention: Also return the final attention ``(B, N, K)`` (softmax over slots).

        Returns:
            Slots ``(B, K, slot_dim)``, plus the attention when ``return_attention`` is set.
        """
        b = x.size(0)
        inputs = self.norm_inputs(x)
        k = self.project_k(inputs)
        v = self.project_v(inputs)
        slots = slots_init if slots_init is not None else self.sample_slots(b)
        valid = None if mask is None else mask.to(dtype=x.dtype).unsqueeze(-1)
        attn = x.new_zeros(b, x.size(1), slots.size(1))
        for _ in range(self.num_iterations):
            slots_prev = slots
            q = self.project_q(self.norm_slots(slots))
            logits = self.scale * torch.einsum("bnd,bkd->bnk", k, q)
            attn = logits.softmax(dim=-1) + self.eps
            if valid is not None:
                attn = attn * valid
            weights = attn / attn.sum(dim=1, keepdim=True).clamp_min(self.eps)
            updates = torch.einsum("bnk,bnd->bkd", weights, v)
            slots = self.gru(updates.reshape(-1, self.slot_dim), slots_prev.reshape(-1, self.slot_dim))
            slots = slots.reshape(b, -1, self.slot_dim)
            slots = slots + self.mlp(self.norm_mlp(slots))
        if return_attention:
            return slots, attn
        return slots


@register_model("slot_set_autoencoder")
class SlotSetAutoEncoder(BaseModel):
    """Slot Attention autoencoder for unordered point sets with a Gaussian-mixture decoder.

    Every slot decodes to one diagonal Gaussian component and a mixture logit; the set is
    reconstructed as the mixture, which is the point-set analogue of the paper's per-slot
    reconstructions combined by softmax alpha masks.

    Attributes:
        slot_attention: The wrapped ``SlotAttention`` module.
        output_type: Interface attribute; ``forward`` returns a dict of decoder outputs.
    """

    def __init__(
        self,
        point_dim: int = 2,
        num_slots: int = 3,
        hidden_dim: int = 64,
        slot_dim: int = 64,
        num_iterations: int = 3,
        output_type: str = "embedding",
    ) -> None:
        """Initialise the autoencoder.

        Args:
            point_dim: Dimensionality of each point.
            num_slots: Number of slots ``K``.
            hidden_dim: Width of the encoder and decoder MLPs.
            slot_dim: Slot feature size.
            num_iterations: Slot Attention iterations.
            output_type: Interface attribute.
        """
        super().__init__()
        self.point_dim = point_dim
        self.output_type = output_type
        self.encoder = nn.Sequential(
            nn.Linear(point_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.slot_attention = SlotAttention(
            hidden_dim, num_slots, slot_dim, num_iterations, mlp_hidden_dim=2 * slot_dim
        )
        self.decoder = nn.Sequential(
            nn.Linear(slot_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 2 * point_dim + 1)
        )

    def forward(  # type: ignore[override]
        self, x: torch.Tensor, mask: torch.Tensor | None = None, slots_init: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor]:
        """Encode a point set into slots and decode each slot to a mixture component.

        Args:
            x: Point sets ``(B, N, point_dim)``.
            mask: Optional boolean mask ``(B, N)``; ``True`` marks real points.
            slots_init: Optional initial slots.

        Returns:
            Dict with ``slots (B, K, D)``, ``attn (B, N, K)``, ``means (B, K, point_dim)``,
            ``log_stds (B, K, point_dim)`` and ``logits (B, K)``.
        """
        slots, attn = cast(
            tuple[torch.Tensor, torch.Tensor],
            self.slot_attention(self.encoder(x), mask, slots_init=slots_init, return_attention=True),
        )
        out = self.decoder(slots)
        d = self.point_dim
        return {
            "slots": slots,
            "attn": attn,
            "means": out[..., :d],
            "log_stds": out[..., d : 2 * d].clamp(-5.0, 3.0),
            "logits": out[..., 2 * d],
        }

    def loss(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Mean negative log-likelihood of the points under the decoded mixture.

        Args:
            x: Point sets ``(B, N, point_dim)``.
            mask: Optional boolean mask ``(B, N)``; ``True`` marks real points.

        Returns:
            Scalar loss.
        """
        out = self.forward(x, mask)
        means, log_stds = out["means"].unsqueeze(1), out["log_stds"].unsqueeze(1)  # (B, 1, K, d)
        z = (x.unsqueeze(2) - means) / log_stds.exp()
        comp = -0.5 * (z**2).sum(-1) - log_stds.sum(-1) - 0.5 * self.point_dim * math.log(2 * math.pi)
        log_mix = out["logits"].log_softmax(dim=-1).unsqueeze(1)
        ll = torch.logsumexp(comp + log_mix, dim=-1)  # (B, N)
        if mask is None:
            return -ll.mean()
        m = mask.to(dtype=x.dtype)
        return -(ll * m).sum() / m.sum().clamp_min(1.0)
