from __future__ import annotations

from dataclasses import dataclass

from .base import BaseConfig

__all__ = [
    "DeepSetsConfig",
    "FlowMatchingConfig",
    "GaussianProcessConfig",
    "LSTMConfig",
    "ModelConfig",
    "NCSNConfig",
    "PerceiverConfig",
    "SetTransformerConfig",
    "VQVAEConfig",
]


@dataclass
class ModelConfig(BaseConfig):
    name: str = "base"
    seq_len: int = 30
    pred_len: int = 1
    embedding_dim: int = 128
    hidden_dim: int = 128
    dropout: float = 0.1
    output_type: str = "embedding"


@dataclass
class LSTMConfig(ModelConfig):
    name: str = "LSTM"
    n_encode_layers: int = 2
    return_sequence: bool = False
    seq_len: int = 30


@dataclass
class DeepSetsConfig(ModelConfig):
    """Hydra group for Deep Sets (``src.models.sets``)."""

    name: str = "deep_sets"
    input_dim: int = 8
    output_dim: int = 1
    hidden_dim: int = 32
    phi_layers: int = 2
    rho_layers: int = 2
    pool: str = "sum"


@dataclass
class SetTransformerConfig(ModelConfig):
    """Hydra group for Set Transformer."""

    name: str = "set_transformer"
    input_dim: int = 8
    output_dim: int = 1
    hidden_dim: int = 32
    num_heads: int = 4
    num_inds: int = 8


@dataclass
class PerceiverConfig(ModelConfig):
    """Hydra group for Perceiver."""

    name: str = "perceiver"
    input_dim: int = 8
    output_dim: int = 1
    latent_dim: int = 16
    num_latents: int = 8
    depth: int = 1


@dataclass
class FlowMatchingConfig(ModelConfig):
    """Hydra group for Conditional Flow Matching."""

    name: str = "conditional_flow_matching"
    data_dim: int = 2
    hidden_dim: int = 32
    num_layers: int = 2
    time_embed_dim: int = 8


@dataclass
class NCSNConfig(ModelConfig):
    """Hydra group for Noise-Conditional Score Networks."""

    name: str = "ncsn"
    data_dim: int = 2
    hidden_dim: int = 32


@dataclass
class VQVAEConfig(ModelConfig):
    """Hydra group for VQ-VAE."""

    name: str = "vqvae"
    input_dim: int = 8
    hidden_dim: int = 32
    codebook_size: int = 16


@dataclass
class GaussianProcessConfig(ModelConfig):
    """Hydra group for exact Gaussian-process regression."""

    name: str = "gp_regressor"
    kernel: str = "rbf"
