"""Symmetry augmentation of routing states (dihedral x8 and random rotations / reflections).

Adapted from WSmart-Route ``logic/src/data/processor/transforms.py`` (``StateAugmentation``,
``dihedral_8_augmentation``, ``symmetric_augmentation``, ``symmetric_transform``, ``get_augment_function``). The
dihedral augmentation is the instance augmentation of "POMO: Policy Optimization with Multiple Optima for
Reinforcement Learning" (2020, arXiv:2010.16011); the random rotation / reflection is the problem symmetricity
transform of "Sym-NCO: Leveraging Symmetricity for Neural Combinatorial Optimization" (2022, arXiv:2205.13209).
Both preserve every Euclidean distance (``1 - x`` keeps the unit square, rotations may leave it), so tour lengths
and the routing rewards are unchanged.

Layout: :class:`StateAugmentation` repeats every instance ``A`` times with ``repeat_interleave`` (row ``b * A + a``
is copy ``a`` of instance ``b``), the layout of :func:`~src.models.nco.common.decoding.batchify`, so policy outputs
reshape to ``[B, A, ...]``.

Differences from upstream:

* **Ordering fix of the dihedral augmentation.** Upstream applied ``dihedral_8_augmentation_wrapper(reduce=True)`` to
  the interleaved batch: it kept the first ``B`` rows (the 8 copies of the first ``B / 8`` instances) and stacked the
  8 transforms block by block, so every augmented row came from the first instances and the ``[B, A]`` reshape
  mixed instances. Here copy ``a`` of instance ``b`` is transform ``a`` of instance ``b``.
* ``feats`` defaults to ``("locs", "depot")``: after ``env.reset`` the depot is ``locs[:, 0]`` and also ``depot``,
  which the zoo's init embeddings read; both must move together.
* The random transform draws from a seeded generator owned by the augmentation (upstream built a fresh
  unseeded generator on every call). The angles are drawn on the generator's device (CPU) and moved to the data's
  device, so CUDA batches work.
* ``normalize`` uses one min-max scaling (from ``locs``) for every key; upstream normalised ``locs`` only.

Attributes:
    dihedral_8_transform: Transform ``k`` (0..7) of the dihedral group of the unit square.
    dihedral_8_augmentation: Interleaved dihedral augmentation.
    symmetric_transform: Rotation by ``phi`` about ``(offset, offset)``, reflected when ``phi > 2 pi``.
    symmetric_augmentation: Interleaved random rotation / reflection augmentation.
    get_augment_function: Name -> function.
    StateAugmentation: Augment a TensorDict ``[B] -> [B * A]``.

Example:
    >>> aug = StateAugmentation(num_augment=8, augment_fn="dihedral8")
    >>> td_aug = aug(env.reset(instances))  # [B * 8]
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any, cast

import torch
from tensordict import TensorDictBase

from ...exceptions import ConfigurationError
from ...models.nco.common.decoding import batchify

AugmentFn = Callable[..., torch.Tensor]


def dihedral_8_transform(xy: torch.Tensor, k: int) -> torch.Tensor:
    """Transform ``k`` of the 8 symmetries of the unit square.

    Args:
        xy: Coordinates ``[..., 2]``.
        k: Transform index (0 is the identity).

    Returns:
        Transformed coordinates (same shape).

    Raises:
        ConfigurationError: If ``k`` is not in ``0..7``.
    """
    x, y = xy[..., :1], xy[..., 1:2]
    pairs = [
        (x, y),
        (1 - x, y),
        (x, 1 - y),
        (1 - x, 1 - y),
        (y, x),
        (1 - y, x),
        (y, 1 - x),
        (1 - y, 1 - x),
    ]
    if not 0 <= k < 8:
        raise ConfigurationError(f"dihedral transform index must be in 0..7, got {k}")
    return torch.cat(pairs[k], dim=-1)


def dihedral_8_augmentation(xy: torch.Tensor, num_augment: int = 8, **kwargs: Any) -> torch.Tensor:
    """Dihedral augmentation of an interleaved batch: row ``r`` gets transform ``r mod num_augment``.

    Args:
        xy: Interleaved coordinates ``[B * num_augment, ..., 2]``.
        num_augment: Copies per instance (at most 8).
        kwargs: Ignored (uniform signature).

    Returns:
        Augmented coordinates (same shape).

    Raises:
        ConfigurationError: If ``num_augment`` is not in ``1..8`` or does not divide the batch.
    """
    if not 1 <= num_augment <= 8:
        raise ConfigurationError(f"dihedral8 augmentation supports 1..8 copies, got {num_augment}")
    if xy.size(0) % num_augment != 0:
        raise ConfigurationError(f"batch of {xy.size(0)} rows is not a multiple of num_augment={num_augment}")
    rows = torch.arange(xy.size(0), device=xy.device) % num_augment
    out = xy.clone()
    for k in range(num_augment):
        sel = rows == k
        out[sel] = dihedral_8_transform(xy[sel], k)
    return out


def symmetric_transform(x: torch.Tensor, y: torch.Tensor, phi: torch.Tensor, offset: float = 0.5) -> torch.Tensor:
    """Rotate by ``phi`` about ``(offset, offset)``; swap the axes (a reflection) where ``phi > 2 pi``.

    Args:
        x: x coordinates ``[B, ..., 1]``.
        y: y coordinates ``[B, ..., 1]``.
        phi: Angles broadcastable to ``x`` (drawn in ``[0, 4 pi)``).
        offset: Centre of the transform.

    Returns:
        Coordinates ``[B, ..., 2]``.
    """
    x, y = x - offset, y - offset
    x_prime = torch.cos(phi) * x - torch.sin(phi) * y
    y_prime = torch.sin(phi) * x + torch.cos(phi) * y
    xy = torch.cat((x_prime, y_prime), dim=-1)
    xy = torch.where(phi > 2 * math.pi, xy.flip(-1), xy)
    return xy + offset


def symmetric_augmentation(
    xy: torch.Tensor,
    num_augment: int = 8,
    first_augment: bool = False,
    generator: torch.Generator | None = None,
    **kwargs: Any,
) -> torch.Tensor:
    """Random rotation / reflection of every row of an interleaved batch.

    Args:
        xy: Interleaved coordinates ``[B * num_augment, ..., 2]``.
        num_augment: Copies per instance.
        first_augment: Keep copy 0 of every instance unchanged.
        generator: Generator of the angles.
        kwargs: Ignored.

    Returns:
        Augmented coordinates (same shape).
    """
    total = xy.size(0)
    # Draw on the generator's own device (a CPU generator cannot fill a CUDA tensor), then move to the data.
    draw_device = generator.device if generator is not None else xy.device
    phi = torch.rand(total, device=draw_device, generator=generator).to(xy.device) * 4 * math.pi
    if first_augment:
        phi[torch.arange(0, total, num_augment, device=xy.device)] = 0.0
    shape = (total,) + (1,) * (xy.dim() - 1)
    return symmetric_transform(xy[..., :1], xy[..., 1:2], phi.view(shape))


def get_augment_function(augment_fn: str | AugmentFn) -> AugmentFn:
    """Augmentation function by name (``"dihedral8"`` or ``"symmetric"``) or the callable itself.

    Args:
        augment_fn: Name or callable ``(xy, num_augment=..., generator=...) -> xy``.

    Returns:
        The function.

    Raises:
        ConfigurationError: For an unknown name.
    """
    if callable(augment_fn):
        return augment_fn
    if augment_fn == "dihedral8":
        return dihedral_8_augmentation
    if augment_fn == "symmetric":
        return symmetric_augmentation
    raise ConfigurationError(f"Unknown augment_fn: {augment_fn!r}; use 'dihedral8', 'symmetric' or a callable")


class StateAugmentation:
    """Augment a batch ``[B]`` into ``[B * num_augment]`` symmetric copies.

    Attributes:
        augmentation: The coordinate augmentation function.
        feats: Augmented keys (``[B, ..., 2]`` coordinates).
        num_augment: Copies per instance.
        normalize: Min-max normalise the augmented coordinates (upstream option; breaks distance invariance).
        first_aug_identity: Keep copy 0 of every instance unchanged.
        generator: Seeded generator of the random transforms.
    """

    def __init__(
        self,
        num_augment: int = 8,
        augment_fn: str | AugmentFn = "symmetric",
        first_aug_identity: bool = True,
        normalize: bool = False,
        feats: Sequence[str] | None = None,
        seed: int = 0,
    ) -> None:
        """Configure the augmentation.

        Args:
            num_augment: Copies per instance.
            augment_fn: ``"dihedral8"``, ``"symmetric"`` or a callable.
            first_aug_identity: Keep copy 0 unchanged.
            normalize: Min-max normalise the augmented coordinates.
            feats: Coordinate keys to transform (default ``("locs", "depot")``; missing keys are skipped).
            seed: Seed of the random transforms.

        Raises:
            ConfigurationError: If ``num_augment < 1``.
        """
        if num_augment < 1:
            raise ConfigurationError(f"num_augment must be >= 1, got {num_augment}")
        self.augmentation = get_augment_function(augment_fn)
        self.feats = tuple(feats) if feats is not None else ("locs", "depot")
        self.num_augment = num_augment
        self.normalize = normalize
        self.first_aug_identity = first_aug_identity
        self.generator = torch.Generator().manual_seed(seed)

    def __call__(self, td: TensorDictBase) -> TensorDictBase:
        """Augment a batch.

        One angle per row is drawn and shared by every key of the row, so ``locs`` and ``depot`` move together.
        With ``normalize`` the min-max scaling is computed once (over the first present key, ``locs`` by default)
        and applied to every key, so ``depot`` stays equal to ``locs[:, 0]``.

        Args:
            td: Instances or reset states ``[B]``.

        Returns:
            Augmented copy ``[B * num_augment]`` (row ``b * A + a`` is copy ``a`` of instance ``b``).
        """
        td_aug = cast(TensorDictBase, batchify(td, self.num_augment))
        state = self.generator.get_state()
        scale: tuple[torch.Tensor, torch.Tensor] | None = None
        for feat in self.feats:
            if feat not in td_aug:
                continue
            value = cast(torch.Tensor, td_aug[feat])
            self.generator.set_state(state)  # the same transform for every key of a row
            aug = self.augmentation(
                value, num_augment=self.num_augment, first_augment=self.first_aug_identity, generator=self.generator
            )
            if self.normalize:
                if scale is None:
                    scale = (aug.min(), aug.max())
                lo, hi = scale
                aug = (aug - lo) / (hi - lo + 1e-8)
            if self.first_aug_identity:
                first = torch.arange(0, value.size(0), self.num_augment, device=value.device)
                aug[first] = value[first]
            td_aug[feat] = aug
        return td_aug


__all__ = [
    "StateAugmentation",
    "dihedral_8_augmentation",
    "dihedral_8_transform",
    "get_augment_function",
    "symmetric_augmentation",
    "symmetric_transform",
]
