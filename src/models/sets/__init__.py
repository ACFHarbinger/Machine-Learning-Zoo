"""
Set, latent-bottleneck and symmetry-aware architectures.

- Deep Sets (sum-decomposition invariant model + permutation-equivariant layer)
- Set Transformer (MAB / SAB / ISAB / PMA)
- Slot Attention (+ a point-set slot autoencoder)
- Perceiver (latent-array cross-attention with Fourier position features)
- Conditional Neural Process (CNP)
- E(n)-Equivariant Graph Neural Network (EGNN) on dense adjacency

Set models take ``x`` of shape ``(B, N, D)`` plus an optional boolean ``mask`` of shape ``(B, N)``
where ``True`` marks real elements.
"""

from .deep_sets import DeepSets, PermEquivariant, masked_pool
from .egnn import EGCL, EGNN
from .neural_process import CNP, gaussian_nll
from .perceiver import CrossAttentionBlock, LatentSelfAttentionBlock, Perceiver, fourier_encode
from .set_transformer import ISAB, MAB, PMA, SAB, SetTransformer
from .slot_attention import SlotAttention, SlotSetAutoEncoder

__all__ = [
    "CNP",
    "EGCL",
    "EGNN",
    "ISAB",
    "MAB",
    "PMA",
    "SAB",
    "CrossAttentionBlock",
    "DeepSets",
    "LatentSelfAttentionBlock",
    "Perceiver",
    "PermEquivariant",
    "SetTransformer",
    "SlotAttention",
    "SlotSetAutoEncoder",
    "fourier_encode",
    "gaussian_nll",
    "masked_pool",
]
