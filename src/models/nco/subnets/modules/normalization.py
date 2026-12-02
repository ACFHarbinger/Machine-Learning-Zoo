"""Normalization layer selected by name, reshaping graph/sequence inputs for the 1-D torch layers.

Adapted from WSmart-Route ``logic/src/models/subnets/modules/normalization.py``. The zoo's
``src/models/modules/normalization.py`` lacks the configuration-object constructor, the single-row batch-norm
path and the 4-D instance/group path, so the NCO models use this port.

Attributes:
    Normalization: Batch / layer / instance / group / local-response normalization over the last dimension.

Example:
    >>> norm = Normalization(128, "batch")
    >>> norm(torch.randn(4, 10, 128)).shape
    torch.Size([4, 10, 128])
"""

from __future__ import annotations

import math

import torch
from torch import nn

from .....exceptions import ConfigurationError
from .configs import NormalizationConfig


class Normalization(nn.Module):
    """Normalization over the last (feature) dimension of ``[..., embed_dim]`` inputs.

    Attributes:
        normalizer: Underlying torch layer.
    """

    normalizer: nn.Module

    def __init__(
        self,
        embed_dim: int,
        norm_name: str | None = None,
        eps_alpha: float | None = None,
        learn_affine: bool | None = None,
        track_stats: bool | None = None,
        mbval: float | None = None,
        n_groups: int | None = None,
        kval: float | None = None,
        bias: bool | None = True,
        norm_config: NormalizationConfig | None = None,
    ) -> None:
        """Build the layer (an explicit ``norm_config`` overrides the individual arguments).

        Args:
            embed_dim: Feature dimension.
            norm_name: ``"batch"`` (default), ``"layer"``, ``"instance"``, ``"group"``, ``"local_response"``.
            eps_alpha: Epsilon (alpha for local response), default 1e-5.
            learn_affine: Learn gain and bias (default True).
            track_stats: Track running statistics (default False).
            mbval: Momentum (beta for local response), default 0.1.
            n_groups: Group count (default 3; falls back to 1 when it does not divide ``embed_dim``).
            kval: ``k`` of local response normalization (default 1.0).
            bias: Layer-norm bias.
            norm_config: Full configuration.

        Raises:
            ConfigurationError: For an unknown normalization name.
        """
        super().__init__()
        if norm_config is None:
            norm_config = NormalizationConfig(
                norm_type=norm_name if norm_name is not None else "batch",
                epsilon=eps_alpha if eps_alpha is not None else 1e-05,
                learn_affine=learn_affine if learn_affine is not None else True,
                track_stats=track_stats if track_stats is not None else False,
                momentum=mbval if mbval is not None else 0.1,
                n_groups=n_groups if n_groups is not None else 3,
                k_lrnorm=kval if kval is not None else 1.0,
            )
        name = norm_config.norm_type
        eps = norm_config.epsilon
        affine = norm_config.learn_affine
        if name == "instance":
            self.normalizer = nn.InstanceNorm1d(
                embed_dim,
                eps=eps,
                affine=affine,
                track_running_stats=norm_config.track_stats,
                momentum=norm_config.momentum,
            )
        elif name == "batch":
            self.normalizer = nn.BatchNorm1d(
                embed_dim,
                eps=eps,
                affine=affine,
                track_running_stats=norm_config.track_stats,
                momentum=norm_config.momentum,
            )
        elif name == "layer":
            self.normalizer = nn.LayerNorm(
                embed_dim, eps=eps, elementwise_affine=affine, bias=bias if bias is not None else True
            )
        elif name == "group":
            groups = norm_config.n_groups
            if groups is None or embed_dim % groups != 0:
                groups = 1
            self.normalizer = nn.GroupNorm(num_groups=groups, num_channels=embed_dim, eps=eps, affine=affine)
        elif name == "local_response":
            self.normalizer = nn.LocalResponseNorm(
                embed_dim, alpha=eps, beta=norm_config.momentum, k=norm_config.k_lrnorm
            )
        else:
            raise ConfigurationError(f"Unknown normalization method: {name}")
        if affine:
            self.init_parameters()

    def init_parameters(self) -> None:
        """Uniform ``+-1/sqrt(fan)`` initialisation of the affine parameters."""
        for param in self.parameters():
            if param.dim() > 0:
                stdv = 1.0 / math.sqrt(param.size(-1))
                param.data.uniform_(-stdv, stdv)

    def forward(self, input: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Normalize.

        Args:
            input: Tensor ``[..., embed_dim]``.
            mask: Unused (uniform module signature).

        Returns:
            Normalized tensor of the input shape.
        """
        if isinstance(self.normalizer, nn.BatchNorm1d):
            flat = input.reshape(-1, input.size(-1))
            if flat.size(0) == 1 and not self.normalizer.track_running_stats:
                # Batch statistics of a single row are undefined: apply the affine map only.
                if self.normalizer.affine and self.normalizer.weight is not None and self.normalizer.bias is not None:
                    return (flat * self.normalizer.weight + self.normalizer.bias).view(*input.size())
                return flat.view(*input.size())
            return self.normalizer(flat).view(*input.size())
        if isinstance(self.normalizer, (nn.InstanceNorm1d, nn.GroupNorm)):
            shape = input.shape
            if input.dim() > 3:
                curr = input.reshape(shape[0], -1, shape[-1]).permute(0, 2, 1)
                return self.normalizer(curr).permute(0, 2, 1).reshape(*shape)
            if input.dim() == 3:
                return self.normalizer(input.permute(0, 2, 1)).permute(0, 2, 1)
            return self.normalizer(input)
        return self.normalizer(input)


__all__ = ["Normalization"]
