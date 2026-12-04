"""Vector-Quantised Variational AutoEncoder (VQ-VAE).

Implements "Neural Discrete Representation Learning" (2017, arXiv:1711.00937). The encoder output
``z_e(x)`` is replaced by its nearest codebook vector ``e_k`` (``k = argmin_j ||z_e - e_j||``), the
decoder reconstructs from the quantised latents ``z_q`` and gradients reach the encoder through the
straight-through estimator ``z_q = z_e + sg[e_k - z_e]``. The objective (Eq. 3) is

    log p(x | z_q) + || sg[z_e] - e ||^2 + beta || z_e - sg[e] ||^2,    beta = 0.25,

i.e. reconstruction + codebook loss + commitment loss. Optionally (paper Appendix A.1) the codebook
is updated by exponential moving averages of cluster sizes and assigned-vector sums (decay 0.99,
Laplace-smoothed counts) instead of the codebook loss.

The MLP encoder/decoder follow the :class:`~src.models.autoencoders.ae.AutoEncoder` constructor
(``input_dim``, ``hidden_dims``) and ``forward`` returns the reconstruction; ``encode``, ``quantize``,
``decode`` and :meth:`VQVAE.loss` expose the parts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, cast

import torch
from torch import nn
from torch.nn import functional as F

from ...exceptions import ConfigurationError
from ...utils.registry import register_model

__all__ = ["VQVAE", "VQOutput", "VectorQuantizer", "vqvae_loss"]


@dataclass
class VQOutput:
    """Result of a vector-quantisation step.

    Attributes:
        quantized: Straight-through quantised latents (forward value equals codebook rows).
        indices: Selected codebook indices, shape ``latents.shape[:-1]``.
        codebook_loss: ``||sg[z_e] - e||^2`` (zero when the codebook is EMA-updated).
        commitment_loss: ``||z_e - sg[e]||^2`` (unweighted).
        loss: ``codebook_loss + commitment_cost * commitment_loss``.
        perplexity: ``exp(H(p))`` of the average code-usage distribution in the batch.
    """

    quantized: torch.Tensor
    indices: torch.Tensor
    codebook_loss: torch.Tensor
    commitment_loss: torch.Tensor
    loss: torch.Tensor
    perplexity: torch.Tensor


class VectorQuantizer(nn.Module):
    """Nearest-neighbour codebook with straight-through gradients and optional EMA updates."""

    ema_cluster_size: torch.Tensor
    ema_weight: torch.Tensor

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        commitment_cost: float = 0.25,
        use_ema: bool = False,
        decay: float = 0.99,
        epsilon: float = 1e-5,
    ) -> None:
        """Create the codebook.

        Args:
            num_embeddings: Codebook size ``K``.
            embedding_dim: Code width ``D``.
            commitment_cost: Commitment weight ``beta`` (paper: 0.25).
            use_ema: Update the codebook with exponential moving averages instead of the codebook loss.
                As in the paper's Appendix A.1 (no bias correction, no dead-code revival), a code that is
                never assigned has its EMA weight divided by a smoothed count near ``epsilon``, so it jumps
                far from the data after the first update and stays unused. Expect some dead codes.
            decay: EMA decay ``gamma`` (paper: 0.99).
            epsilon: Laplace smoothing constant for the EMA cluster sizes.

        Raises:
            ConfigurationError: On non-positive sizes or a decay outside ``[0, 1)``.
        """
        super().__init__()
        if num_embeddings < 1 or embedding_dim < 1:
            raise ConfigurationError("num_embeddings and embedding_dim must be positive.")
        if not 0.0 <= decay < 1.0:
            raise ConfigurationError("decay must lie in [0, 1).")
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.commitment_cost = commitment_cost
        self.use_ema = use_ema
        self.decay = decay
        self.epsilon = epsilon
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.embedding.weight.data.uniform_(-1.0 / num_embeddings, 1.0 / num_embeddings)
        if use_ema:
            self.embedding.weight.requires_grad_(False)
        self.register_buffer("ema_cluster_size", torch.zeros(num_embeddings))
        self.register_buffer("ema_weight", self.embedding.weight.data.clone())

    @property
    def codebook(self) -> torch.Tensor:
        """The ``(K, D)`` codebook matrix."""
        return self.embedding.weight

    def nearest(self, latents: torch.Tensor) -> torch.Tensor:
        """Return the index of the nearest code (squared Euclidean distance) for each latent vector."""
        flat = latents.reshape(-1, self.embedding_dim)
        w = self.embedding.weight
        dist = flat.pow(2).sum(1, keepdim=True) - 2.0 * flat @ w.t() + w.pow(2).sum(1).unsqueeze(0)
        return dist.argmin(dim=1).reshape(latents.shape[:-1])

    def forward(self, latents: torch.Tensor) -> VQOutput:
        """Quantise encoder outputs whose last dimension is ``embedding_dim``.

        Args:
            latents: Encoder outputs ``z_e`` of shape ``(..., D)``.

        Returns:
            A :class:`VQOutput`. In training mode with ``use_ema`` the codebook is updated in place.
        """
        indices = self.nearest(latents)
        flat = latents.reshape(-1, self.embedding_dim)
        one_hot = F.one_hot(indices.reshape(-1), self.num_embeddings).to(flat.dtype)

        if self.use_ema and self.training:
            with torch.no_grad():
                self.ema_cluster_size.mul_(self.decay).add_(one_hot.sum(0), alpha=1.0 - self.decay)
                n = self.ema_cluster_size.sum()
                smoothed = (self.ema_cluster_size + self.epsilon) / (n + self.num_embeddings * self.epsilon) * n
                self.ema_weight.mul_(self.decay).add_(one_hot.t() @ flat.detach(), alpha=1.0 - self.decay)
                self.embedding.weight.data.copy_(self.ema_weight / smoothed.unsqueeze(1))

        codes = self.embedding(indices)
        commitment = F.mse_loss(latents, codes.detach())
        if self.use_ema:
            codebook_loss = torch.zeros((), device=latents.device, dtype=latents.dtype)
        else:
            codebook_loss = F.mse_loss(codes, latents.detach())
        # Straight-through estimator: the forward value is exactly the code (x - x == 0 in floating
        # point), the gradient w.r.t. ``latents`` is the identity and the decoder does not train codes.
        quantized = codes.detach() + (latents - latents.detach())
        avg_probs = one_hot.mean(0)
        perplexity = torch.exp(-(avg_probs * torch.log(avg_probs + 1e-10)).sum())
        return VQOutput(
            quantized=quantized,
            indices=indices,
            codebook_loss=codebook_loss,
            commitment_loss=commitment,
            loss=codebook_loss + self.commitment_cost * commitment,
            perplexity=perplexity,
        )


@register_model("vqvae")
class VQVAE(nn.Module):
    """MLP VQ-VAE: encoder -> ``num_latents`` vectors -> nearest codes -> decoder."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: list[int],
        embedding_dim: int,
        num_embeddings: int,
        num_latents: int = 1,
        commitment_cost: float = 0.25,
        use_ema: bool = False,
        decay: float = 0.99,
        epsilon: float = 1e-5,
    ) -> None:
        """Build encoder, quantiser and decoder.

        Args:
            input_dim: Input feature size.
            hidden_dims: Hidden widths of the encoder (mirrored by the decoder), as in ``AutoEncoder``.
            embedding_dim: Width ``D`` of each latent/code vector.
            num_embeddings: Codebook size ``K``.
            num_latents: Number of discrete latents per input.
            commitment_cost: Commitment weight ``beta``.
            use_ema: Use EMA codebook updates.
            decay: EMA decay.
            epsilon: EMA Laplace smoothing constant.

        Raises:
            ConfigurationError: If ``num_latents`` is not positive.
        """
        super().__init__()
        if num_latents < 1:
            raise ConfigurationError("num_latents must be positive.")
        self.input_dim = input_dim
        self.embedding_dim = embedding_dim
        self.num_latents = num_latents

        enc: list[nn.Module] = []
        last = input_dim
        for h in hidden_dims:
            enc += [nn.Linear(last, h), nn.ReLU()]
            last = h
        enc.append(nn.Linear(last, num_latents * embedding_dim))
        self.encoder = nn.Sequential(*enc)

        dec: list[nn.Module] = []
        last = num_latents * embedding_dim
        for h in reversed(hidden_dims):
            dec += [nn.Linear(last, h), nn.ReLU()]
            last = h
        dec.append(nn.Linear(last, input_dim))
        self.decoder = nn.Sequential(*dec)

        self.quantizer = VectorQuantizer(num_embeddings, embedding_dim, commitment_cost, use_ema, decay, epsilon)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode ``(B, input_dim)`` inputs to continuous latents ``z_e`` of shape ``(B, num_latents, D)``."""
        return cast(torch.Tensor, self.encoder(x)).reshape(x.shape[0], self.num_latents, self.embedding_dim)

    def quantize(self, z_e: torch.Tensor) -> VQOutput:
        """Quantise latents with the codebook (see :class:`VectorQuantizer`)."""
        return cast(VQOutput, self.quantizer(z_e))

    def decode(self, z_q: torch.Tensor) -> torch.Tensor:
        """Decode ``(B, num_latents, D)`` quantised latents to ``(B, input_dim)``."""
        return cast(torch.Tensor, self.decoder(z_q.reshape(z_q.shape[0], -1)))

    def decode_indices(self, indices: torch.Tensor) -> torch.Tensor:
        """Decode integer code indices of shape ``(B, num_latents)``."""
        return self.decode(self.quantizer.embedding(indices))

    def forward_full(self, x: torch.Tensor) -> tuple[torch.Tensor, VQOutput, torch.Tensor]:
        """Run the whole model, returning ``(reconstruction, vq_output, z_e)``."""
        z_e = self.encode(x)
        vq = self.quantize(z_e)
        return self.decode(vq.quantized), vq, z_e

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the reconstruction of ``x`` (same convention as ``AutoEncoder``)."""
        return self.forward_full(x)[0]

    def loss(
        self, x: torch.Tensor, reconstruction_loss: Literal["mse", "l1"] = "mse"
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute the VQ-VAE objective on a batch (see :func:`vqvae_loss`)."""
        recon, vq, _ = self.forward_full(x)
        return vqvae_loss(recon, x, vq, reconstruction_loss=reconstruction_loss)


def vqvae_loss(
    reconstruction: torch.Tensor,
    target: torch.Tensor,
    vq: VQOutput,
    reconstruction_loss: Literal["mse", "l1"] = "mse",
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """VQ-VAE loss = reconstruction + codebook loss + beta * commitment loss (Eq. 3).

    Args:
        reconstruction: Decoder output.
        target: Original input.
        vq: Output of the quantiser for this batch.
        reconstruction_loss: ``"mse"`` or ``"l1"``.

    Returns:
        ``(total_loss, parts)`` with ``reconstruction_loss``, ``codebook_loss``, ``commitment_loss``
        and ``perplexity``.

    Raises:
        ConfigurationError: On an unknown reconstruction loss.
    """
    if reconstruction_loss == "mse":
        recon = F.mse_loss(reconstruction, target)
    elif reconstruction_loss == "l1":
        recon = F.l1_loss(reconstruction, target)
    else:
        raise ConfigurationError(f"Unknown reconstruction loss: {reconstruction_loss}")
    total = recon + vq.loss
    return total, {
        "total_loss": total,
        "reconstruction_loss": recon,
        "codebook_loss": vq.codebook_loss,
        "commitment_loss": vq.commitment_loss,
        "perplexity": vq.perplexity,
    }
