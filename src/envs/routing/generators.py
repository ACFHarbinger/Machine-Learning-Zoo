"""Instance generators of the NCO routing problems.

Adapted from WSmart-Route ``logic/src/envs/base/generator.py``. A generator draws a batch of problem
instances as a :class:`~tensordict.TensorDict`. Every draw goes through the generator's private
``torch.Generator`` (``self.generator``), so ``seed=`` makes instance generation reproducible without touching
the global torch RNG.

Attributes:
    Generator: Abstract base class of the instance generators.
    RoutingGenerator: Customer locations plus one depot, shared by the routing problems.

Example:
    >>> gen = RoutingGenerator(num_loc=10, seed=0)
    >>> td = gen(batch_size=4)
    >>> td["locs"].shape, td["depot"].shape
    (torch.Size([4, 10, 2]), torch.Size([4, 2]))
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import torch
from tensordict import TensorDict

from ...exceptions import ConfigurationError

BatchSize = int | Sequence[int]


def _as_batch_tuple(batch_size: BatchSize) -> tuple[int, ...]:
    """Normalise an ``int`` or sequence batch size to a tuple.

    Args:
        batch_size: Number of instances or a batch shape.

    Returns:
        Batch shape as a tuple of ints.
    """
    return (int(batch_size),) if isinstance(batch_size, int) else tuple(int(b) for b in batch_size)


class Generator(ABC):
    """Abstract base class of the problem instance generators.

    Attributes:
        num_loc: Number of customer locations (the depot is not counted).
        min_loc: Lower coordinate bound.
        max_loc: Upper coordinate bound.
        loc_distribution: ``"uniform"``, ``"normal"``, ``"clustered"`` or a callable
            ``(batch_shape, num_loc) -> Tensor[*batch, num_loc, 2]``.
        device: Device of the generated tensors.
        rng: NumPy generator (seeded with ``seed`` when given).
        generator: Torch generator used for every draw (seeded with ``seed`` when given).
    """

    def __init__(
        self,
        num_loc: int = 50,
        min_loc: float = 0.0,
        max_loc: float = 1.0,
        loc_distribution: str | Callable[..., torch.Tensor] = "uniform",
        device: str | torch.device = "cpu",
        rng: np.random.Generator | None = None,
        generator: torch.Generator | None = None,
        seed: int | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialise the generator.

        Args:
            num_loc: Number of customer locations (excluding the depot).
            min_loc: Minimum coordinate value.
            max_loc: Maximum coordinate value.
            loc_distribution: Location distribution name or callable.
            device: Device to place tensors on.
            rng: Optional NumPy generator.
            generator: Optional torch generator. Ignored when ``seed`` is given.
            seed: Seed of both private RNGs. ``None`` keeps torch's default generator seed.
            kwargs: Extra options kept in :attr:`kwargs` (e.g. ``num_clusters``).
        """
        self.num_loc = num_loc
        self.min_loc = min_loc
        self.max_loc = max_loc
        self.loc_distribution = loc_distribution
        self.device = torch.device(device)
        self.bins = kwargs.get("bins")
        self._kwargs = kwargs
        self.seed = seed
        self.rng = np.random.default_rng(seed) if rng is None or seed is not None else rng
        if seed is not None:
            self.generator = torch.Generator(device=self.device).manual_seed(int(seed))
        else:
            self.generator = generator if generator is not None else torch.Generator(device=self.device)
        self._init_kwargs: dict[str, Any] = {
            "num_loc": num_loc,
            "min_loc": min_loc,
            "max_loc": max_loc,
            "loc_distribution": loc_distribution,
            "seed": seed,
            **kwargs,
        }

    @property
    def kwargs(self) -> dict[str, Any]:
        """Extra keyword arguments the generator was built with.

        Returns:
            The extra keyword arguments.
        """
        return self._kwargs

    def manual_seed(self, seed: int) -> None:
        """Re-seed both private RNGs.

        Args:
            seed: New seed.
        """
        self.seed = seed
        self.generator = torch.Generator(device=self.device).manual_seed(int(seed))
        self.rng = np.random.default_rng(seed)

    def to(self, device: str | torch.device) -> Generator:
        """Return a new generator of the same class and parameters on ``device``.

        The upstream implementation rebuilt the arguments with one ``hasattr`` branch per problem; this port
        rebuilds from the recorded constructor arguments instead, so subclasses need no change.

        Args:
            device: Target device.

        Returns:
            A new generator on ``device``.
        """
        return self.__class__(**{**self._init_kwargs, "device": device})

    def _record_init(self, **kwargs: Any) -> None:
        """Record subclass constructor arguments so :meth:`to` can rebuild the generator.

        Args:
            kwargs: Subclass constructor arguments.
        """
        self._init_kwargs.update(kwargs)

    @abstractmethod
    def _generate(self, batch_size: tuple[int, ...]) -> TensorDict:
        """Generate a batch of problem instances.

        Args:
            batch_size: Batch shape.

        Returns:
            TensorDict holding the instances.
        """
        raise NotImplementedError

    def __call__(self, batch_size: BatchSize = 1) -> TensorDict:
        """Generate a batch of problem instances.

        Args:
            batch_size: Number of instances or batch shape.

        Returns:
            TensorDict holding the instances, on :attr:`device`.
        """
        td = self._generate(_as_batch_tuple(batch_size))
        return td.to(self.device)

    def _generate_locations(self, batch_size: tuple[int, ...], num_loc: int | None = None) -> torch.Tensor:
        """Draw coordinates from :attr:`loc_distribution`.

        Args:
            batch_size: Batch shape.
            num_loc: Number of locations (defaults to :attr:`num_loc`).

        Returns:
            Coordinates ``[*batch, num_loc, 2]``.

        Raises:
            ConfigurationError: On an unknown distribution name.
        """
        num_loc = num_loc or self.num_loc
        if callable(self.loc_distribution):
            return self.loc_distribution(batch_size, num_loc)
        if self.loc_distribution == "uniform":
            return self._uniform_locations(batch_size, num_loc)
        if self.loc_distribution == "normal":
            return self._normal_locations(batch_size, num_loc)
        if self.loc_distribution == "clustered":
            return self._clustered_locations(batch_size, num_loc)
        raise ConfigurationError(f"Unknown location distribution: {self.loc_distribution}")

    def _uniform_locations(self, batch_size: tuple[int, ...], num_loc: int) -> torch.Tensor:
        """Uniform coordinates in ``[min_loc, max_loc)``.

        Args:
            batch_size: Batch shape.
            num_loc: Number of locations.

        Returns:
            Coordinates ``[*batch, num_loc, 2]``.
        """
        return (
            torch.rand(*batch_size, num_loc, 2, device=self.device, generator=self.generator)
            * (self.max_loc - self.min_loc)
            + self.min_loc
        )

    def _normal_locations(self, batch_size: tuple[int, ...], num_loc: int) -> torch.Tensor:
        """Normal coordinates centred in the box and clipped to its bounds.

        Args:
            batch_size: Batch shape.
            num_loc: Number of locations.

        Returns:
            Coordinates ``[*batch, num_loc, 2]``.
        """
        center = (self.max_loc + self.min_loc) / 2
        std = (self.max_loc - self.min_loc) / 6  # about 99.7 % inside the bounds
        locs = torch.randn(*batch_size, num_loc, 2, device=self.device, generator=self.generator) * std + center
        return torch.clamp(locs, self.min_loc, self.max_loc)

    def _clustered_locations(self, batch_size: tuple[int, ...], num_loc: int, num_clusters: int = 3) -> torch.Tensor:
        """Gaussian-mixture coordinates around uniform cluster centres.

        Args:
            batch_size: Batch shape.
            num_loc: Number of locations.
            num_clusters: Number of clusters (overridden by the ``num_clusters`` kwarg).

        Returns:
            Coordinates ``[*batch, num_loc, 2]``.
        """
        num_clusters = int(self._kwargs.get("num_clusters", num_clusters))
        centers = self._uniform_locations(batch_size, num_clusters)
        assignments = torch.randint(
            0, num_clusters, (*batch_size, num_loc), device=self.device, generator=self.generator
        )
        std = (self.max_loc - self.min_loc) / 10
        offsets = torch.randn(*batch_size, num_loc, 2, device=self.device, generator=self.generator) * std
        indices = assignments.unsqueeze(-1).expand(*batch_size, num_loc, 2)
        locs = torch.gather(centers, -2, indices) + offsets
        return torch.clamp(locs, self.min_loc, self.max_loc)


class RoutingGenerator(Generator):
    """Customer locations plus one depot, shared by the routing problems.

    Attributes:
        depot_type: ``"random"`` (drawn like a customer), ``"center"`` or ``"corner"`` (``min_loc``).
    """

    def __init__(
        self,
        num_loc: int = 50,
        min_loc: float = 0.0,
        max_loc: float = 1.0,
        loc_distribution: str | Callable[..., torch.Tensor] = "uniform",
        depot_type: str = "random",
        device: str | torch.device = "cpu",
        **kwargs: Any,
    ) -> None:
        """Initialise the routing generator.

        Args:
            num_loc: Number of customers.
            min_loc: Minimum coordinate value.
            max_loc: Maximum coordinate value.
            loc_distribution: Location distribution.
            depot_type: Depot placement.
            device: Device of the generated tensors.
            kwargs: Forwarded to :class:`Generator` (``seed``, ``rng``, ``generator`` ...).
        """
        super().__init__(
            num_loc=num_loc,
            min_loc=min_loc,
            max_loc=max_loc,
            loc_distribution=loc_distribution,
            device=device,
            **kwargs,
        )
        self.depot_type = depot_type
        self._record_init(depot_type=depot_type)

    def _generate(self, batch_size: tuple[int, ...]) -> TensorDict:
        """Draw customer locations and a depot.

        Args:
            batch_size: Batch shape.

        Returns:
            TensorDict with ``locs`` ``[*B, num_loc, 2]`` and ``depot`` ``[*B, 2]``.
        """
        locs = self._generate_locations(batch_size, self.num_loc)
        depot = self._generate_depot(batch_size)
        return TensorDict({"locs": locs, "depot": depot}, batch_size=list(batch_size), device=self.device)

    def _generate_depot(self, batch_size: tuple[int, ...]) -> torch.Tensor:
        """Depot coordinates for :attr:`depot_type`.

        Args:
            batch_size: Batch shape.

        Returns:
            Depot coordinates ``[*B, 2]``.

        Raises:
            ConfigurationError: On an unknown depot type.
        """
        if self.depot_type == "random":
            return self._generate_locations(batch_size, 1).squeeze(-2)
        if self.depot_type == "center":
            return torch.full((*batch_size, 2), (self.max_loc + self.min_loc) / 2, device=self.device)
        if self.depot_type == "corner":
            return torch.full((*batch_size, 2), self.min_loc, device=self.device)
        raise ConfigurationError(f"Unknown depot type: {self.depot_type}")


__all__ = ["Generator", "RoutingGenerator"]
