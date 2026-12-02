"""Hyperdimensional computing / Vector Symbolic Architectures (MAP, BSC and HRR) with a prototype classifier.

Data are represented by random high-dimensional vectors (hypervectors) that are composed with three
operations: *binding* (associates two vectors; result is dissimilar to both), *bundling* (superposition;
result is similar to every input) and *permutation* (a cyclic shift that protects order). Two models are
implemented:

* **MAP** (Multiply-Add-Permute), bipolar ``{-1, +1}`` vectors: bind = element-wise multiply (self-inverse),
  bundle = sign of the sum (ties broken by a fixed random vector), permute = roll.
* **BSC** (Binary Spatter Codes), binary ``{0, 1}`` vectors (``uint8``): bind = XOR (self-inverse),
  bundle = bit-wise majority (ties broken by a fixed random vector), similarity = ``1 - 2 * Hamming / D``
  (the cosine of the equivalent bipolar vectors, so all backends share the ``[-1, 1]`` scale).
* **HRR** (Holographic Reduced Representations), real vectors with i.i.d. ``N(0, 1/D)`` components:
  bind = circular convolution computed with the FFT, unbind = binding with the involution
  ``a*[i] = a[-i mod D]`` (the approximate inverse), bundle = sum rescaled to unit norm, permute = roll.

On top of the backends: an item memory (symbol -> random hypervector), a thermometer level encoder for
scalars, a record encoder ``bundle_i bind(ID_i, Level(x_i))`` for feature vectors, an n-gram encoder for
symbol sequences, and a single-pass cosine prototype classifier with optional perceptron-style
retraining epochs. Pure numpy.

Reference:
    A Survey on Hyperdimensional Computing aka Vector Symbolic Architectures, Part I: Models and Data
    Transformations (2022), ACM Computing Surveys 55(6), arXiv:2111.06077.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Sequence
from typing import Any, Protocol

import numpy as np
import torch

from ...exceptions import ConfigurationError, DataError
from ...utils.registry import register_model
from ..mac.base import ClassicalModel
from ._utils import SeedLike, as_generator, check_2d, child_generator, to_numpy

__all__ = [
    "BSCBackend",
    "HDCBackend",
    "HDCClassifierModel",
    "HDClassifier",
    "HRRBackend",
    "ItemMemory",
    "LevelEncoder",
    "MAPBackend",
    "NGramEncoder",
    "RecordEncoder",
    "cosine_similarity",
    "make_backend",
]


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine similarity between the rows of ``a`` and the rows of ``b``.

    Args:
        a: Array of shape ``(D,)`` or ``(n, D)``.
        b: Array of shape ``(D,)`` or ``(m, D)``.

    Returns:
        Similarities of shape ``(n, m)`` (leading 1-D inputs are squeezed away).
    """
    a2 = np.atleast_2d(np.asarray(a, dtype=np.float64))
    b2 = np.atleast_2d(np.asarray(b, dtype=np.float64))
    na = np.linalg.norm(a2, axis=1, keepdims=True)
    nb = np.linalg.norm(b2, axis=1, keepdims=True)
    sims = (a2 @ b2.T) / np.maximum(na * nb.T, 1e-12)
    if np.ndim(a) == 1 and np.ndim(b) == 1:
        return sims[0, 0]
    if np.ndim(a) == 1:
        return sims[0]
    if np.ndim(b) == 1:
        return sims[:, 0]
    return sims


class HDCBackend:
    """Common interface of a VSA model; subclasses implement the operations for one vector type."""

    name = "base"

    def __init__(self, dim: int = 10000, seed: SeedLike = None) -> None:
        """Create the backend.

        Args:
            dim: Hypervector dimensionality ``D``.
            seed: Integer seed or generator used for :meth:`random` and any fixed internal vectors.

        Raises:
            ConfigurationError: If ``dim < 2``.
        """
        if dim < 2:
            raise ConfigurationError(f"dim must be >= 2, got {dim}.")
        self.dim = int(dim)
        self.rng = as_generator(seed)

    def random(self, n: int, rng: np.random.Generator | None = None) -> np.ndarray:
        """Draw ``n`` random hypervectors, shape ``(n, D)``."""
        raise NotImplementedError

    def bind(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Bind (associate) ``a`` and ``b`` element-wise over the last axis (broadcasting)."""
        raise NotImplementedError

    def unbind(self, composite: np.ndarray, key: np.ndarray) -> np.ndarray:
        """Release ``key`` from ``composite`` (exact for MAP, approximate for HRR)."""
        raise NotImplementedError

    def bundle(self, hvs: np.ndarray, axis: int = 0, normalize: bool = True) -> np.ndarray:
        """Superpose hypervectors along ``axis``; ``normalize=False`` keeps the raw sum."""
        raise NotImplementedError

    def normalize(self, acc: np.ndarray) -> np.ndarray:
        """Map a raw bundle (sum) back to the backend's vector space."""
        raise NotImplementedError

    def permute(self, a: np.ndarray, shift: int = 1) -> np.ndarray:
        """Cyclically shift the components of ``a`` by ``shift`` positions (last axis)."""
        return np.roll(a, shift, axis=-1)

    def similarity(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Cosine similarity of the accumulator views (see :func:`cosine_similarity`)."""
        return cosine_similarity(self.to_accumulator(a), self.to_accumulator(b))

    def to_accumulator(self, hvs: np.ndarray) -> np.ndarray:
        """Real-valued view of hypervectors in which bundling is a plain sum (identity for MAP and HRR)."""
        return np.asarray(hvs)

    def flip(self, base: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Invert the components of ``base`` where ``mask`` is True (used by the level encoder)."""
        return (base * np.where(mask, -1.0, 1.0)).astype(base.dtype)

    def identity(self) -> np.ndarray:
        """Identity element of :meth:`bind`, shape ``(D,)``."""
        return np.ones(self.dim, dtype=np.float32)


class MAPBackend(HDCBackend):
    """Multiply-Add-Permute with bipolar ``{-1, +1}`` hypervectors (stored as ``float32``)."""

    name = "map"

    def __init__(self, dim: int = 10000, seed: SeedLike = None) -> None:
        """Create the MAP backend; a fixed random tie-breaker vector makes ``sign`` deterministic.

        Args:
            dim: Hypervector dimensionality ``D``.
            seed: Integer seed or generator.
        """
        super().__init__(dim, seed)
        self.tie_breaker = self.random(1)[0]

    def random(self, n: int, rng: np.random.Generator | None = None) -> np.ndarray:
        """Draw ``n`` random bipolar hypervectors, shape ``(n, D)``."""
        g = self.rng if rng is None else rng
        return (2 * g.integers(0, 2, size=(n, self.dim)) - 1).astype(np.float32)

    def bind(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Element-wise multiplication."""
        return a * b

    def unbind(self, composite: np.ndarray, key: np.ndarray) -> np.ndarray:
        """Multiplication again (bipolar binding is its own inverse)."""
        return composite * key

    def normalize(self, acc: np.ndarray) -> np.ndarray:
        """Sign of the sum; zero components take the tie-breaker's value."""
        out = np.sign(acc).astype(np.float32)
        ties = out == 0
        if np.any(ties):
            out = np.where(ties, np.broadcast_to(self.tie_breaker, out.shape), out)
        return out

    def bundle(self, hvs: np.ndarray, axis: int = 0, normalize: bool = True) -> np.ndarray:
        """Sign-sum (``normalize=True``) or integer sum (``normalize=False``, the MAP-I variant)."""
        acc = np.sum(hvs, axis=axis, dtype=np.float32)
        return self.normalize(acc) if normalize else acc


class BSCBackend(HDCBackend):
    """Binary Spatter Codes: ``{0, 1}`` hypervectors (``uint8``), XOR binding, majority bundling.

    Bit ``0`` corresponds to bipolar ``+1`` and bit ``1`` to ``-1``, so XOR is exactly bipolar multiplication
    and the bipolar view (:meth:`to_accumulator`) is used for sums and similarities.
    """

    name = "bsc"

    def __init__(self, dim: int = 10000, seed: SeedLike = None) -> None:
        """Create the BSC backend; a fixed random tie-breaker vector makes the majority deterministic.

        Args:
            dim: Hypervector dimensionality ``D``.
            seed: Integer seed or generator.
        """
        super().__init__(dim, seed)
        self.tie_breaker = self.random(1)[0]

    def random(self, n: int, rng: np.random.Generator | None = None) -> np.ndarray:
        """Draw ``n`` random binary hypervectors, shape ``(n, D)``, dtype ``uint8``."""
        g = self.rng if rng is None else rng
        return g.integers(0, 2, size=(n, self.dim)).astype(np.uint8)

    def bind(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Element-wise XOR."""
        return np.bitwise_xor(a, b)

    def unbind(self, composite: np.ndarray, key: np.ndarray) -> np.ndarray:
        """XOR again (binary binding is its own inverse)."""
        return np.bitwise_xor(composite, key)

    def to_accumulator(self, hvs: np.ndarray) -> np.ndarray:
        """Bipolar view ``1 - 2 b`` of binary vectors; real arrays (raw bundles) are returned unchanged."""
        arr = np.asarray(hvs)
        if arr.dtype == np.uint8 or arr.dtype == np.bool_:
            return 1.0 - 2.0 * arr.astype(np.float32)
        return arr

    def normalize(self, acc: np.ndarray) -> np.ndarray:
        """Majority vote: bit 1 where the bipolar sum is negative; zero sums take the tie-breaker's bit."""
        out = (acc < 0).astype(np.uint8)
        ties = acc == 0
        if np.any(ties):
            out = np.where(ties, np.broadcast_to(self.tie_breaker, out.shape), out).astype(np.uint8)
        return out

    def bundle(self, hvs: np.ndarray, axis: int = 0, normalize: bool = True) -> np.ndarray:
        """Majority (``normalize=True``) or the raw bipolar sum (``normalize=False``)."""
        acc = np.sum(self.to_accumulator(hvs), axis=axis, dtype=np.float32)
        return self.normalize(acc) if normalize else acc

    def flip(self, base: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """XOR ``base`` with ``mask``."""
        return np.bitwise_xor(base, np.asarray(mask, dtype=np.uint8))

    def identity(self) -> np.ndarray:
        """The all-zeros vector (XOR identity)."""
        return np.zeros(self.dim, dtype=np.uint8)


class HRRBackend(HDCBackend):
    """Holographic Reduced Representations: real vectors, circular-convolution binding via the FFT."""

    name = "hrr"

    def random(self, n: int, rng: np.random.Generator | None = None, unitary: bool = False) -> np.ndarray:
        """Draw ``n`` random HRR vectors, shape ``(n, D)``.

        Args:
            n: Number of vectors.
            rng: Optional generator (defaults to the backend's).
            unitary: If True, draw *unitary* vectors (all Fourier magnitudes equal to 1, random phases), for
                which the involution is the exact inverse. Recommended for role/key vectors.

        Returns:
            Array of shape ``(n, D)``.
        """
        g = self.rng if rng is None else rng
        if not unitary:
            return g.normal(0.0, 1.0 / np.sqrt(self.dim), size=(n, self.dim))
        n_freq = self.dim // 2 + 1
        phases = g.uniform(-np.pi, np.pi, size=(n, n_freq))
        spec = np.exp(1j * phases)
        spec[:, 0] = np.where(g.random(n) < 0.5, -1.0, 1.0)
        if self.dim % 2 == 0:
            spec[:, -1] = np.where(g.random(n) < 0.5, -1.0, 1.0)
        return np.fft.irfft(spec, n=self.dim, axis=-1)

    def fft(self, a: np.ndarray) -> np.ndarray:
        """Real FFT over the last axis."""
        return np.fft.rfft(a, axis=-1)

    def ifft(self, spec: np.ndarray) -> np.ndarray:
        """Inverse real FFT over the last axis."""
        return np.fft.irfft(spec, n=self.dim, axis=-1)

    def bind(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Circular convolution ``(a * b)[i] = sum_j a[j] b[i - j mod D]``."""
        return self.ifft(self.fft(a) * self.fft(b))

    @staticmethod
    def involution(a: np.ndarray) -> np.ndarray:
        """Approximate inverse ``a*[i] = a[-i mod D]``."""
        return np.concatenate([a[..., :1], a[..., :0:-1]], axis=-1)

    def unbind(self, composite: np.ndarray, key: np.ndarray) -> np.ndarray:
        """Bind with the involution of ``key`` (circular correlation)."""
        return self.bind(composite, self.involution(key))

    def normalize(self, acc: np.ndarray) -> np.ndarray:
        """Rescale to unit Euclidean norm (the expected norm of a random HRR vector)."""
        norm = np.linalg.norm(acc, axis=-1, keepdims=True)
        return acc / np.maximum(norm, 1e-12)

    def bundle(self, hvs: np.ndarray, axis: int = 0, normalize: bool = True) -> np.ndarray:
        """Element-wise sum, optionally rescaled to unit norm."""
        acc = np.sum(hvs, axis=axis)
        return self.normalize(acc) if normalize else acc

    def identity(self) -> np.ndarray:
        """The unit impulse ``[1, 0, ..., 0]`` (circular-convolution identity)."""
        out = np.zeros(self.dim, dtype=np.float64)
        out[0] = 1.0
        return out


def make_backend(backend: str | HDCBackend, dim: int = 10000, seed: SeedLike = None) -> HDCBackend:
    """Build a backend from its name (``'map'``, ``'bsc'`` or ``'hrr'``) or return an existing instance.

    Args:
        backend: ``'map'``, ``'bsc'``, ``'hrr'`` or an :class:`HDCBackend`.
        dim: Dimensionality for a new backend.
        seed: Seed for a new backend.

    Returns:
        The backend instance.

    Raises:
        ConfigurationError: For an unknown backend name.
    """
    if isinstance(backend, HDCBackend):
        return backend
    key = str(backend).lower()
    if key == "map":
        return MAPBackend(dim, seed)
    if key == "bsc":
        return BSCBackend(dim, seed)
    if key == "hrr":
        return HRRBackend(dim, seed)
    raise ConfigurationError(f"Unknown HDC backend '{backend}'; expected 'map', 'bsc' or 'hrr'.")


class ItemMemory:
    """Codebook mapping symbols to fixed random hypervectors (created on first use, in insertion order)."""

    def __init__(
        self,
        backend: HDCBackend,
        symbols: Iterable[Hashable] = (),
        unitary: bool = False,
        seed: SeedLike = None,
    ) -> None:
        """Create the item memory.

        Args:
            backend: Vector backend.
            symbols: Symbols to allocate immediately (in order).
            unitary: For HRR, allocate unitary vectors (exact inverse under involution).
            seed: Seed or generator for the codebook (defaults to a child of the backend's generator).
        """
        self.backend = backend
        self.unitary = unitary
        self.rng = as_generator(seed) if seed is not None else child_generator(backend.rng)
        self._index: dict[Hashable, int] = {}
        dtype = {"hrr": np.float64, "bsc": np.uint8}.get(backend.name, np.float32)
        self.vectors = np.zeros((0, backend.dim), dtype=dtype)
        self.add(symbols)

    def _draw(self, n: int) -> np.ndarray:
        if isinstance(self.backend, HRRBackend):
            return self.backend.random(n, self.rng, unitary=self.unitary)
        return self.backend.random(n, self.rng)

    def add(self, symbols: Iterable[Hashable]) -> None:
        """Allocate vectors for unseen symbols (in order)."""
        new = []
        for sym in symbols:
            if sym not in self._index:
                self._index[sym] = len(self._index)
                new.append(sym)
        if new:
            self.vectors = np.concatenate([self.vectors, self._draw(len(new)).astype(self.vectors.dtype)], axis=0)

    def indices(self, symbols: Iterable[Hashable]) -> np.ndarray:
        """Row indices for ``symbols`` (allocating unseen ones)."""
        syms = list(symbols)
        self.add(syms)
        return np.fromiter((self._index[s] for s in syms), dtype=np.int64, count=len(syms))

    def __getitem__(self, symbol: Hashable) -> np.ndarray:
        """Hypervector of one symbol."""
        return self.vectors[self.indices([symbol])[0]]

    def __len__(self) -> int:
        """Number of stored symbols."""
        return len(self._index)

    def cleanup(self, query: np.ndarray) -> Hashable:
        """Return the stored symbol most similar (backend similarity) to ``query``."""
        if not self._index:
            raise DataError("ItemMemory is empty.")
        sims = self.backend.similarity(self.vectors, query)
        best = int(np.argmax(sims))
        return next(sym for sym, i in self._index.items() if i == best)


class LevelEncoder:
    """Thermometer level hypervectors for scalars in ``[low, high]``.

    Level 0 is a random hypervector; level ``l`` flips the sign of the first
    ``round(l * span * D / (n_levels - 1))`` components of a fixed random ordering, so similarity decreases
    linearly with the level distance. ``span = 1`` is the classic thermometer code (the two extreme levels are
    exact opposites); ``span = 0.5`` makes them quasi-orthogonal.
    """

    def __init__(
        self,
        backend: HDCBackend,
        n_levels: int = 32,
        low: float = 0.0,
        high: float = 1.0,
        span: float = 1.0,
        seed: SeedLike = None,
    ) -> None:
        """Create the level encoder.

        Args:
            backend: Vector backend.
            n_levels: Number of quantisation levels (>= 2).
            low: Value mapped to level 0.
            high: Value mapped to level ``n_levels - 1``.
            span: Fraction of components flipped between the lowest and highest level (``0 < span <= 1``).
            seed: Seed or generator (defaults to a child of the backend's generator).

        Raises:
            ConfigurationError: On invalid arguments.
        """
        if n_levels < 2:
            raise ConfigurationError(f"n_levels must be >= 2, got {n_levels}.")
        if not 0.0 < span <= 1.0:
            raise ConfigurationError(f"span must be in (0, 1], got {span}.")
        self.backend = backend
        self.n_levels = int(n_levels)
        self.low = float(low)
        self.high = float(high)
        self.span = float(span)
        rng = as_generator(seed) if seed is not None else child_generator(backend.rng)
        base = backend.random(1, rng)[0]
        order = rng.permutation(backend.dim)
        n_flip = np.rint(np.arange(self.n_levels) * self.span * backend.dim / (self.n_levels - 1)).astype(int)
        # rank[d] = position of component d in the flip order; level l flips components with rank < n_flip[l].
        rank = np.empty(backend.dim, dtype=np.int64)
        rank[order] = np.arange(backend.dim)
        self.levels = backend.flip(base[None, :], rank[None, :] < n_flip[:, None])

    def level_index(
        self,
        x: np.ndarray,
        low: np.ndarray | float | None = None,
        high: np.ndarray | float | None = None,
    ) -> np.ndarray:
        """Quantise values to level indices (values outside ``[low, high]`` are clipped)."""
        lo = self.low if low is None else low
        hi = self.high if high is None else high
        width = np.maximum(np.asarray(hi, dtype=np.float64) - lo, 1e-12)
        frac = np.clip((np.asarray(x, dtype=np.float64) - lo) / width, 0.0, 1.0)
        return np.rint(frac * (self.n_levels - 1)).astype(np.int64)

    def encode(self, x: np.ndarray) -> np.ndarray:
        """Level hypervectors for ``x`` (any shape); output shape ``x.shape + (D,)``."""
        return self.levels[self.level_index(x)]


class Encoder(Protocol):
    """Protocol of the encoders accepted by :class:`HDClassifier`."""

    backend: HDCBackend

    def fit(self, X: Any) -> Any:
        """Fit encoder statistics."""

    def encode(self, X: Any) -> np.ndarray:
        """Encode samples to hypervectors of shape ``(n, D)``."""


class RecordEncoder:
    """Encode feature vectors as ``bundle_i bind(ID_i, Level(x_i))`` (key-value record)."""

    def __init__(
        self,
        backend: HDCBackend,
        n_features: int,
        n_levels: int = 32,
        span: float = 1.0,
        normalize: bool = True,
        batch_size: int = 512,
        seed: SeedLike = None,
    ) -> None:
        """Create the record encoder.

        Args:
            backend: Vector backend.
            n_features: Number of input features (one ID vector each).
            n_levels: Levels of the shared thermometer encoder.
            span: Level-encoder span (see :class:`LevelEncoder`).
            normalize: Normalise each bundled record (MAP: sign; HRR: unit norm).
            batch_size: Samples encoded per chunk (bounds memory at ``batch_size * n_features * D``).
            seed: Seed or generator (defaults to a child of the backend's generator).
        """
        rng = as_generator(seed) if seed is not None else child_generator(backend.rng)
        self.backend = backend
        self.n_features = int(n_features)
        # HRR role vectors are unitary so that unbinding by involution is exact.
        self.ids = ItemMemory(backend, range(self.n_features), unitary=True, seed=child_generator(rng))
        self.levels = LevelEncoder(backend, n_levels=n_levels, span=span, seed=child_generator(rng))
        self.normalize = normalize
        self.batch_size = int(batch_size)
        self.low_: np.ndarray | None = None
        self.high_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> RecordEncoder:
        """Store per-feature ``min`` / ``max`` used to quantise values to levels."""
        X = check_2d(X)
        if X.shape[1] != self.n_features:
            raise DataError(f"Expected {self.n_features} features, got {X.shape[1]}.")
        self.low_ = X.min(axis=0)
        self.high_ = X.max(axis=0)
        return self

    def encode(self, X: np.ndarray) -> np.ndarray:
        """Encode samples, shape ``(n, n_features) -> (n, D)``."""
        X = check_2d(X)
        if self.low_ is None:
            self.fit(X)
        if X.shape[1] != self.n_features:
            raise DataError(f"Expected {self.n_features} features, got {X.shape[1]}.")
        idx = self.levels.level_index(X, self.low_, self.high_)  # (n, F)
        be = self.backend
        out = []
        if isinstance(be, HRRBackend):
            id_f = be.fft(self.ids.vectors)  # (F, K)
            lvl_f = be.fft(self.levels.levels)  # (L, K)
            for start in range(0, X.shape[0], self.batch_size):
                spec = (lvl_f[idx[start : start + self.batch_size]] * id_f[None]).sum(axis=1)
                out.append(be.ifft(spec))
            acc = np.concatenate(out, axis=0)
        else:
            for start in range(0, X.shape[0], self.batch_size):
                bound = be.bind(self.levels.levels[idx[start : start + self.batch_size]], self.ids.vectors[None])
                out.append(be.to_accumulator(bound).sum(axis=1, dtype=np.float32))
            acc = np.concatenate(out, axis=0)
        return be.normalize(acc) if self.normalize else acc


class NGramEncoder:
    """Encode symbol sequences as the bundle of their n-grams.

    The n-gram starting at ``t`` is ``bind_k permute^{n-1-k}(item(s_{t+k}))`` for ``k = 0..n-1`` (the oldest
    symbol is shifted most), and a sequence is the bundle of all its n-grams.
    """

    def __init__(self, backend: HDCBackend, n: int = 3, normalize: bool = True, seed: SeedLike = None) -> None:
        """Create the n-gram encoder.

        Args:
            backend: Vector backend.
            n: Gram size (>= 1).
            normalize: Normalise each sequence vector (MAP: sign; HRR: unit norm).
            seed: Seed or generator for the symbol item memory.

        Raises:
            ConfigurationError: If ``n < 1``.
        """
        if n < 1:
            raise ConfigurationError(f"n must be >= 1, got {n}.")
        self.backend = backend
        self.n = int(n)
        self.normalize = normalize
        self.items = ItemMemory(backend, seed=seed)

    def fit(self, X: Sequence[Sequence[Hashable]]) -> NGramEncoder:
        """Allocate item vectors for every symbol seen in ``X`` (in order of appearance)."""
        for seq in X:
            self.items.add(list(seq))
        return self

    def encode_one(self, seq: Sequence[Hashable]) -> np.ndarray:
        """Raw (un-normalised) n-gram bundle of one sequence, shape ``(D,)``."""
        idx = self.items.indices(list(seq))
        be = self.backend
        n_grams = idx.shape[0] - self.n + 1
        if n_grams < 1:
            raise DataError(f"Sequence of length {idx.shape[0]} is shorter than n={self.n}.")
        vecs = self.items.vectors
        if isinstance(be, HRRBackend):
            spec = np.ones((n_grams, be.dim // 2 + 1), dtype=np.complex128)
            for k in range(self.n):
                spec = spec * be.fft(be.permute(vecs[idx[k : k + n_grams]], self.n - 1 - k))
            return be.ifft(spec.sum(axis=0))
        gram = np.broadcast_to(be.identity(), (n_grams, be.dim))
        for k in range(self.n):
            gram = be.bind(gram, be.permute(vecs[idx[k : k + n_grams]], self.n - 1 - k))
        return be.to_accumulator(gram).sum(axis=0, dtype=np.float32)

    def encode(self, X: Sequence[Sequence[Hashable]]) -> np.ndarray:
        """Encode a batch of sequences, shape ``(n_sequences, D)``."""
        acc = np.stack([self.encode_one(seq) for seq in X], axis=0)
        return self.backend.normalize(acc) if self.normalize else acc


class HDClassifier:
    """Cosine prototype classifier over hypervector encodings.

    ``fit`` bundles (sums) the encodings of each class into a prototype in a single pass; optional
    retraining epochs then visit the samples in random order and, for every mistake, add the encoding to the
    true class's prototype and subtract it from the predicted one (perceptron-style).

    Attributes:
        classes_: Sorted class labels.
        prototypes_: Real-valued class prototypes, shape ``(n_classes, D)``.
        encoder_: The encoder used (built automatically as a :class:`RecordEncoder` if not given).
        train_accuracy_: Training accuracy after each retraining epoch (empty without retraining).
    """

    def __init__(
        self,
        encoder: Encoder | None = None,
        backend: str | HDCBackend = "map",
        dim: int = 10000,
        n_levels: int = 32,
        retrain_epochs: int = 0,
        lr: float = 1.0,
        seed: SeedLike = None,
    ) -> None:
        """Create the classifier.

        Args:
            encoder: A fitted or unfitted encoder (:class:`RecordEncoder`, :class:`NGramEncoder`, ...).
                ``None`` builds a :class:`RecordEncoder` from the first ``fit`` call.
            backend: ``'map'``, ``'bsc'``, ``'hrr'`` or a backend instance (ignored when ``encoder`` is given).
            dim: Dimensionality for an automatically built backend.
            n_levels: Levels for an automatically built record encoder.
            retrain_epochs: Perceptron-style retraining epochs after the single-pass bundling.
            lr: Retraining step size.
            seed: Integer seed or generator.
        """
        self.encoder = encoder
        self.backend = backend
        self.dim = int(dim)
        self.n_levels = int(n_levels)
        self.retrain_epochs = int(retrain_epochs)
        self.lr = float(lr)
        self.seed = seed
        self._rng = as_generator(seed)
        self.encoder_: Encoder | None = encoder
        self.classes_: np.ndarray | None = None
        self.prototypes_: np.ndarray | None = None
        self.train_accuracy_: list[float] = []

    def _get_encoder(self, X: Any) -> Encoder:
        if self.encoder_ is None:
            arr = check_2d(X)
            be = make_backend(self.backend, self.dim, child_generator(self._rng))
            self.encoder_ = RecordEncoder(be, arr.shape[1], n_levels=self.n_levels)
            self.encoder_.fit(arr)
        return self.encoder_

    def _labels(self, y: Any) -> np.ndarray:
        assert self.classes_ is not None
        y = to_numpy(y).ravel()
        idx = np.clip(np.searchsorted(self.classes_, y), 0, self.classes_.shape[0] - 1)
        if not np.array_equal(self.classes_[idx], y):
            raise DataError("y contains labels that were not seen in `classes`.")
        return idx

    def encode(self, X: Any) -> np.ndarray:
        """Encode samples with the classifier's encoder in accumulator (real) form, shape ``(n, D)``."""
        enc = self._get_encoder(X)
        return np.asarray(enc.backend.to_accumulator(enc.encode(X)), dtype=np.float64)

    def fit(self, X: Any, y: Any) -> HDClassifier:
        """Single-pass prototype construction followed by ``retrain_epochs`` retraining epochs.

        Args:
            X: Inputs accepted by the encoder (a 2-D array for records, a list of sequences for n-grams).
            y: Class labels, shape ``(n,)``.

        Returns:
            ``self``.
        """
        self._get_encoder(X).fit(X)
        H = self.encode(X)
        self.classes_ = np.unique(to_numpy(y).ravel())
        yi = self._labels(y)
        self.prototypes_ = np.zeros((self.classes_.shape[0], H.shape[1]), dtype=np.float64)
        np.add.at(self.prototypes_, yi, H)
        self.train_accuracy_ = []
        for _ in range(self.retrain_epochs):
            self.train_accuracy_.append(self._retrain_epoch(H, yi))
        return self

    def partial_fit(self, X: Any, y: Any, classes: Sequence[Any] | np.ndarray | None = None) -> HDClassifier:
        """Add one batch to the prototypes (single pass, no retraining).

        Args:
            X: Encoder inputs.
            y: Class labels.
            classes: All class labels; required on the first call if ``y`` lacks some classes.

        Returns:
            ``self``.
        """
        H = self.encode(X)
        if self.prototypes_ is None:
            labels = to_numpy(y).ravel() if classes is None else to_numpy(classes)
            self.classes_ = np.unique(labels)
            self.prototypes_ = np.zeros((self.classes_.shape[0], H.shape[1]), dtype=np.float64)
        np.add.at(self.prototypes_, self._labels(y), H)
        return self

    def _retrain_epoch(self, H: np.ndarray, yi: np.ndarray) -> float:
        assert self.prototypes_ is not None
        P = self.prototypes_
        norms = np.linalg.norm(P, axis=1)
        h_norm = np.maximum(np.linalg.norm(H, axis=1), 1e-12)
        correct = 0
        for i in self._rng.permutation(H.shape[0]):
            sims = (P @ H[i]) / (np.maximum(norms, 1e-12) * h_norm[i])
            pred = int(np.argmax(sims))
            if pred == yi[i]:
                correct += 1
                continue
            P[yi[i]] += self.lr * H[i]
            P[pred] -= self.lr * H[i]
            norms[yi[i]] = np.linalg.norm(P[yi[i]])
            norms[pred] = np.linalg.norm(P[pred])
        return correct / H.shape[0]

    def decision_function(self, X: Any) -> np.ndarray:
        """Cosine similarity of each sample to each prototype, shape ``(n, n_classes)``."""
        if self.prototypes_ is None:
            raise DataError("HDClassifier is not fitted; call fit() first.")
        return cosine_similarity(self.encode(X), self.prototypes_)

    def predict(self, X: Any) -> np.ndarray:
        """Most similar prototype's label for each sample."""
        sims = self.decision_function(X)
        assert self.classes_ is not None
        return self.classes_[np.argmax(sims, axis=1)]

    def score(self, X: Any, y: Any) -> float:
        """Classification accuracy."""
        return float(np.mean(self.predict(X) == to_numpy(y).ravel()))


@register_model("hdc_classifier")
class HDCClassifierModel(ClassicalModel):
    """``ClassicalModel`` wrapper around :class:`HDClassifier` with an automatic record encoder."""

    def __init__(
        self,
        backend: str = "map",
        dim: int = 10000,
        n_levels: int = 32,
        retrain_epochs: int = 3,
        lr: float = 1.0,
        seed: SeedLike = 0,
        **kwargs: Any,
    ) -> None:
        """Create the wrapper.

        Args:
            backend: ``'map'``, ``'bsc'`` or ``'hrr'``.
            dim: Hypervector dimensionality.
            n_levels: Thermometer levels of the record encoder.
            retrain_epochs: Perceptron-style retraining epochs.
            lr: Retraining step size.
            seed: Integer seed or generator.
            **kwargs: Ignored extra keys (factory compatibility).
        """
        super().__init__()
        self.model = HDClassifier(
            backend=backend, dim=dim, n_levels=n_levels, retrain_epochs=retrain_epochs, lr=lr, seed=seed
        )
        self._is_fitted = False

    def fit(self, X: torch.Tensor, y: torch.Tensor | None = None) -> None:
        """Fit the prototypes (labels are required)."""
        if y is None:
            raise DataError("HDCClassifierModel.fit requires labels y.")
        super().fit(X, y)
