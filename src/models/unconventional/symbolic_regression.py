"""Tree-based genetic programming for symbolic regression.

Programs are expression trees stored as *prefix arrays* (an integer opcode array plus a float payload
array) and evaluated on all samples at once with numpy. The primitive set is ``+``, ``-``, ``*``, protected
``/``, ``sin``, ``cos``, clipped ``exp`` and protected ``log``; terminals are input variables and ephemeral
random constants. Evolution uses ramped half-and-half initialisation, tournament selection on a
parsimony-penalised fitness, subtree crossover (internal nodes chosen 90% of the time), subtree / point /
hoist mutation and a hard depth limit (an offspring that exceeds it is replaced by its parent). The best
program is returned as a closed-form infix formula.

Protected semantics (so that no program ever produces NaN or inf on finite inputs):
``a / b = 1`` when ``|b| <= 1e-3``; ``log(a) = log(|a|)`` and ``0`` when ``|a| <= 1e-3``;
``exp(a) = exp(min(a, 20))``; the outputs of ``*``, ``/`` and ``exp`` are clipped to ``[-1e12, 1e12]``.

References:
    Genetic Programming: On the Programming of Computers by Means of Natural Selection (1992), MIT Press.
    Contemporary Symbolic Regression Methods and their Relative Performance (2021), NeurIPS Datasets and
    Benchmarks, arXiv:2107.14351.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from ...exceptions import ConfigurationError, DataError
from ...utils.registry import register_model
from ..mac.base import ClassicalModel
from ._utils import SeedLike, as_generator, check_2d, to_numpy

__all__ = [
    "PRIMITIVES",
    "Primitive",
    "Program",
    "SymbolicRegressionModel",
    "SymbolicRegressor",
]

_BOUND = 1e12
_EPS = 1e-3
_EXP_MAX = 20.0
VAR = -1
"""Opcode of a variable terminal (payload = feature index)."""
CONST = -2
"""Opcode of a constant terminal (payload = value)."""


def _bounded(x: np.ndarray) -> np.ndarray:
    return np.clip(x, -_BOUND, _BOUND)


def protected_div(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``a / b``, or 1 where ``|b| <= 1e-3``; clipped to ``[-1e12, 1e12]``."""
    a, b = np.broadcast_arrays(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64))
    safe = np.abs(b) > _EPS
    out = np.ones(a.shape, dtype=np.float64)
    with np.errstate(all="ignore"):
        np.divide(a, b, out=out, where=safe)
    return _bounded(out)


def protected_log(a: np.ndarray) -> np.ndarray:
    """``log(|a|)``, or 0 where ``|a| <= 1e-3``."""
    a = np.asarray(a, dtype=np.float64)
    mag = np.abs(a)
    out = np.zeros(a.shape, dtype=np.float64)
    np.log(mag, out=out, where=mag > _EPS)
    return out


def clipped_exp(a: np.ndarray) -> np.ndarray:
    """``exp(min(a, 20))`` (finite for every finite input)."""
    with np.errstate(under="ignore"):
        return np.exp(np.minimum(np.asarray(a, dtype=np.float64), _EXP_MAX))


def protected_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``a * b`` clipped to ``[-1e12, 1e12]``."""
    with np.errstate(over="ignore", under="ignore"):
        return _bounded(np.multiply(a, b))


@dataclass(frozen=True)
class Primitive:
    """A function node: name, arity, vectorised implementation and infix template."""

    name: str
    arity: int
    fn: Callable[..., np.ndarray]
    template: str


PRIMITIVES: tuple[Primitive, ...] = (
    Primitive("add", 2, np.add, "({0} + {1})"),
    Primitive("sub", 2, np.subtract, "({0} - {1})"),
    Primitive("mul", 2, protected_mul, "({0} * {1})"),
    Primitive("div", 2, protected_div, "({0} / {1})"),
    Primitive("sin", 1, np.sin, "sin({0})"),
    Primitive("cos", 1, np.cos, "cos({0})"),
    Primitive("exp", 1, clipped_exp, "exp({0})"),
    Primitive("log", 1, protected_log, "log(abs({0}))"),
)
_OPCODE = {p.name: i for i, p in enumerate(PRIMITIVES)}
_ARITY = np.array([p.arity for p in PRIMITIVES], dtype=np.int64)


def _arity(code: int) -> int:
    return int(_ARITY[code]) if code >= 0 else 0


class Program:
    """An expression tree in prefix order.

    ``codes[i] >= 0`` is an index into :data:`PRIMITIVES`; ``codes[i] == VAR`` is the variable
    ``x_{int(values[i])}``; ``codes[i] == CONST`` is the constant ``values[i]``.
    """

    __slots__ = ("_depth", "codes", "fitness", "raw_fitness", "values")

    def __init__(self, codes: np.ndarray | Sequence[int], values: np.ndarray | Sequence[float]) -> None:
        """Create a program from its prefix arrays.

        Args:
            codes: Opcodes in prefix order.
            values: Payloads (feature index or constant; ignored for functions).

        Raises:
            DataError: If the arrays do not describe exactly one complete tree.
        """
        self.codes = np.asarray(codes, dtype=np.int64)
        self.values = np.asarray(values, dtype=np.float64)
        if self.codes.shape != self.values.shape or self.codes.ndim != 1 or self.codes.size == 0:
            raise DataError("codes and values must be non-empty 1-D arrays of equal length.")
        if self.subtree_end(0) != self.codes.size:
            raise DataError("Prefix arrays do not form a single complete expression tree.")
        self.raw_fitness = np.inf
        self.fitness = np.inf
        self._depth: int | None = None

    def __len__(self) -> int:
        """Number of nodes."""
        return int(self.codes.size)

    def subtree_end(self, start: int) -> int:
        """Index one past the end of the subtree rooted at ``start``."""
        need = 1
        j = start
        n = self.codes.size
        while need > 0:
            if j >= n:
                raise DataError("Truncated program.")
            need += _arity(int(self.codes[j])) - 1
            j += 1
        return j

    def depth(self) -> int:
        """Tree depth (a single terminal has depth 0)."""
        if self._depth is None:
            stack: list[int] = []
            for code in self.codes[::-1]:
                a = _arity(int(code))
                if a == 0:
                    stack.append(0)
                else:
                    children = [stack.pop() for _ in range(a)]
                    stack.append(1 + max(children))
            self._depth = stack[0]
        return self._depth

    def evaluate(self, X: np.ndarray) -> np.ndarray:
        """Evaluate on every row of ``X`` at once.

        Args:
            X: Inputs of shape ``(n_samples, n_features)``.

        Returns:
            Outputs of shape ``(n_samples,)`` (finite for finite inputs).
        """
        X = np.asarray(X, dtype=np.float64)
        n = X.shape[0]
        stack: list[Any] = []
        with np.errstate(all="ignore"):
            for i in range(self.codes.size - 1, -1, -1):
                code = int(self.codes[i])
                if code == VAR:
                    stack.append(X[:, int(self.values[i])])
                elif code == CONST:
                    stack.append(self.values[i])
                else:
                    prim = PRIMITIVES[code]
                    if prim.arity == 1:
                        stack.append(prim.fn(stack.pop()))
                    else:
                        a = stack.pop()
                        b = stack.pop()
                        stack.append(prim.fn(a, b))
        return np.broadcast_to(np.asarray(stack[0], dtype=np.float64), (n,)).copy()

    def to_infix(self, feature_names: Sequence[str] | None = None, precision: int = 4) -> str:
        """Render as an infix formula, e.g. ``'(x0 * x0) + sin(x1)'``.

        Args:
            feature_names: Optional variable names (default ``x0, x1, ...``).
            precision: Significant digits for constants.

        Returns:
            The formula (outer parentheses removed).
        """
        stack: list[str] = []
        for i in range(self.codes.size - 1, -1, -1):
            code = int(self.codes[i])
            if code == VAR:
                k = int(self.values[i])
                stack.append(feature_names[k] if feature_names is not None else f"x{k}")
            elif code == CONST:
                v = float(self.values[i])
                txt = f"{v:.{precision}g}"
                stack.append(f"({txt})" if v < 0 else txt)
            else:
                prim = PRIMITIVES[code]
                args = [stack.pop() for _ in range(prim.arity)]
                stack.append(prim.template.format(*args))
        out = stack[0]
        if out.startswith("(") and out.endswith(")") and self._balanced(out[1:-1]):
            out = out[1:-1]
        return out

    @staticmethod
    def _balanced(text: str) -> bool:
        depth = 0
        for ch in text:
            depth += ch == "("
            depth -= ch == ")"
            if depth < 0:
                return False
        return depth == 0

    def __str__(self) -> str:
        """Infix formula."""
        return self.to_infix()

    def __repr__(self) -> str:
        """Debug representation."""
        return f"Program({self.to_infix()!r}, length={len(self)}, depth={self.depth()})"

    def copy(self) -> Program:
        """Independent copy (fitness not copied)."""
        return Program(self.codes.copy(), self.values.copy())


class SymbolicRegressor:
    """Genetic-programming symbolic regression with a scikit-learn style API.

    Fitness is the normalised mean squared error ``MSE / Var(y)`` (= ``1 - R^2`` on the training data);
    selection uses ``fitness + parsimony_coefficient * length``. The best program across all generations
    (by raw fitness) is kept.

    Attributes:
        best_program_: The best :class:`Program`.
        formula_: Its infix formula.
        history_: Per generation: best raw fitness, mean length, best length.
        n_features_: Number of input features.
        generations_: Generations run (early stopping may end before ``generations``).
    """

    def __init__(
        self,
        population_size: int = 1000,
        generations: int = 20,
        tournament_size: int = 7,
        function_set: Sequence[str] = ("add", "sub", "mul", "div", "sin", "cos", "exp", "log"),
        init_depth: tuple[int, int] = (2, 6),
        max_depth: int = 17,
        const_range: tuple[float, float] | None = (-1.0, 1.0),
        p_crossover: float = 0.7,
        p_subtree_mutation: float = 0.1,
        p_hoist_mutation: float = 0.05,
        p_point_mutation: float = 0.1,
        p_point_replace: float = 0.05,
        parsimony_coefficient: float = 0.001,
        stopping_criteria: float = 1e-10,
        seed: SeedLike = None,
    ) -> None:
        """Create the regressor.

        Args:
            population_size: Programs per generation.
            generations: Maximum number of generations.
            tournament_size: Contestants per tournament.
            function_set: Names of the primitives to use (subset of :data:`PRIMITIVES`).
            init_depth: ``(min, max)`` depth of ramped half-and-half initial trees.
            max_depth: Hard depth limit for offspring.
            const_range: Range of ephemeral random constants; ``None`` disables constants.
            p_crossover: Probability of subtree crossover.
            p_subtree_mutation: Probability of subtree mutation.
            p_hoist_mutation: Probability of hoist mutation.
            p_point_mutation: Probability of point mutation (the remainder is reproduction).
            p_point_replace: Per-node replacement probability inside point mutation.
            parsimony_coefficient: Length penalty used during selection.
            stopping_criteria: Stop when the best raw fitness is at or below this value.
            seed: Integer seed or ``np.random.Generator``; the global RNG is never used.

        Raises:
            ConfigurationError: On invalid hyperparameters.
        """
        unknown = [f for f in function_set if f not in _OPCODE]
        if unknown or not function_set:
            raise ConfigurationError(f"Unknown or empty function_set entries: {unknown}; choose from {list(_OPCODE)}.")
        probs = (p_crossover, p_subtree_mutation, p_hoist_mutation, p_point_mutation)
        if min(probs) < 0 or sum(probs) > 1.0 + 1e-12:
            raise ConfigurationError("Operator probabilities must be non-negative and sum to at most 1.")
        if init_depth[0] < 0 or init_depth[1] < init_depth[0] or max_depth < init_depth[1]:
            raise ConfigurationError("Need 0 <= init_depth[0] <= init_depth[1] <= max_depth.")
        if tournament_size < 1 or population_size < 2:
            raise ConfigurationError("tournament_size must be >= 1 and population_size >= 2.")
        self.population_size = int(population_size)
        self.generations = int(generations)
        self.tournament_size = int(tournament_size)
        self.function_set = tuple(function_set)
        self.init_depth = (int(init_depth[0]), int(init_depth[1]))
        self.max_depth = int(max_depth)
        self.const_range = const_range
        self.p_crossover = float(p_crossover)
        self.p_subtree_mutation = float(p_subtree_mutation)
        self.p_hoist_mutation = float(p_hoist_mutation)
        self.p_point_mutation = float(p_point_mutation)
        self.p_point_replace = float(p_point_replace)
        self.parsimony_coefficient = float(parsimony_coefficient)
        self.stopping_criteria = float(stopping_criteria)
        self.seed = seed
        self._rng = as_generator(seed)
        self._functions = np.array([_OPCODE[f] for f in self.function_set], dtype=np.int64)
        self.n_features_: int | None = None
        self.best_program_: Program | None = None
        self.history_: list[dict[str, float]] = []
        self.generations_ = 0

    # ---------------------------------------------------------------- random trees
    def _terminal(self, rng: np.random.Generator) -> tuple[int, float]:
        assert self.n_features_ is not None
        n_terms = self.n_features_ + (1 if self.const_range is not None else 0)
        k = int(rng.integers(n_terms))
        if k < self.n_features_:
            return VAR, float(k)
        assert self.const_range is not None
        return CONST, float(rng.uniform(*self.const_range))

    def random_program(self, depth: int, method: str, rng: np.random.Generator | None = None) -> Program:
        """Generate a random tree with the ``'full'`` or ``'grow'`` method.

        Args:
            depth: Maximum depth (exact depth for ``'full'``).
            method: ``'full'`` or ``'grow'``.
            rng: Generator (defaults to the regressor's).

        Returns:
            The new program.
        """
        if self.n_features_ is None:
            raise DataError("n_features_ is unknown; call fit() first or set n_features_.")
        g = self._rng if rng is None else rng
        codes: list[int] = []
        values: list[float] = []
        n_funcs = self._functions.size
        n_terms = self.n_features_ + (1 if self.const_range is not None else 0)
        stack = [depth]  # remaining depth for each pending slot
        while stack:
            remaining = stack.pop()
            use_function = remaining > 0 and (method == "full" or g.random() < n_funcs / (n_funcs + n_terms))
            if use_function:
                code = int(self._functions[int(g.integers(n_funcs))])
                codes.append(code)
                values.append(0.0)
                stack.extend([remaining - 1] * _arity(code))
            else:
                c, v = self._terminal(g)
                codes.append(c)
                values.append(v)
        return Program(codes, values)

    def ramped_half_and_half(self, n: int, rng: np.random.Generator | None = None) -> list[Program]:
        """Initial population: depths ramped over ``init_depth``, half full and half grow trees."""
        g = self._rng if rng is None else rng
        lo, hi = self.init_depth
        depths = list(range(max(lo, 1), max(hi, 1) + 1))
        return [
            self.random_program(depths[i % len(depths)], "full" if (i // len(depths)) % 2 == 0 else "grow", g)
            for i in range(n)
        ]

    # ---------------------------------------------------------------- genetic operators
    def _random_subtree(self, program: Program, rng: np.random.Generator) -> tuple[int, int]:
        """Pick a subtree ``[start, end)``; internal nodes are chosen with probability 0.9 (tree-GP convention)."""
        is_func = program.codes >= 0
        if is_func.any() and rng.random() < 0.9:
            candidates = np.flatnonzero(is_func)
        else:
            candidates = np.flatnonzero(~is_func)
        start = int(candidates[int(rng.integers(candidates.size))])
        return start, program.subtree_end(start)

    @staticmethod
    def _splice(program: Program, start: int, end: int, donor_codes: np.ndarray, donor_values: np.ndarray) -> Program:
        codes = np.concatenate([program.codes[:start], donor_codes, program.codes[end:]])
        values = np.concatenate([program.values[:start], donor_values, program.values[end:]])
        return Program(codes, values)

    def crossover(self, parent: Program, donor: Program, rng: np.random.Generator | None = None) -> Program:
        """Subtree crossover: replace a random subtree of ``parent`` by a random subtree of ``donor``."""
        g = self._rng if rng is None else rng
        s, e = self._random_subtree(parent, g)
        ds, de = self._random_subtree(donor, g)
        return self._splice(parent, s, e, donor.codes[ds:de], donor.values[ds:de])

    def subtree_mutation(self, parent: Program, rng: np.random.Generator | None = None) -> Program:
        """Replace a random subtree by a freshly grown random tree."""
        g = self._rng if rng is None else rng
        donor = self.random_program(int(g.integers(1, self.init_depth[1] + 1)), "grow", g)
        return self.crossover(parent, donor, g)

    def hoist_mutation(self, parent: Program, rng: np.random.Generator | None = None) -> Program:
        """Replace a random subtree by one of its own subtrees (shrinks the program)."""
        g = self._rng if rng is None else rng
        s, e = self._random_subtree(parent, g)
        sub = Program(parent.codes[s:e], parent.values[s:e])
        hs, he = self._random_subtree(sub, g)
        return self._splice(parent, s, e, sub.codes[hs:he], sub.values[hs:he])

    def point_mutation(self, parent: Program, rng: np.random.Generator | None = None) -> Program:
        """Replace nodes independently with probability ``p_point_replace`` by same-arity primitives/terminals."""
        g = self._rng if rng is None else rng
        codes, values = parent.codes.copy(), parent.values.copy()
        for i in np.flatnonzero(g.random(codes.size) < self.p_point_replace):
            a = _arity(int(codes[i]))
            if a == 0:
                codes[i], values[i] = self._terminal(g)
            else:
                same = self._functions[_ARITY[self._functions] == a]
                if same.size:
                    codes[i] = int(same[int(g.integers(same.size))])
        return Program(codes, values)

    def make_offspring(self, population: list[Program], rng: np.random.Generator | None = None) -> Program:
        """Breed one offspring: tournament selection, then one genetic operator, then the depth limit.

        Args:
            population: Programs whose ``fitness`` has been computed.
            rng: Generator (defaults to the regressor's).

        Returns:
            The offspring (a copy of the parent when the operator would exceed ``max_depth``).
        """
        rng = self._rng if rng is None else rng
        parent = self._tournament(population, rng)
        r = rng.random()
        c1 = self.p_crossover
        c2 = c1 + self.p_subtree_mutation
        c3 = c2 + self.p_hoist_mutation
        c4 = c3 + self.p_point_mutation
        if r < c1:
            child = self.crossover(parent, self._tournament(population, rng), rng)
        elif r < c2:
            child = self.subtree_mutation(parent, rng)
        elif r < c3:
            child = self.hoist_mutation(parent, rng)
        elif r < c4:
            child = self.point_mutation(parent, rng)
        else:
            return parent.copy()
        # Depth limit (standard tree-GP practice): an offspring that is too deep is replaced by its parent.
        return child if child.depth() <= self.max_depth else parent.copy()

    def _tournament(self, population: list[Program], rng: np.random.Generator) -> Program:
        idx = rng.integers(len(population), size=self.tournament_size)
        return min((population[int(i)] for i in idx), key=lambda p: p.fitness)

    # ---------------------------------------------------------------- fitness
    def _evaluate(self, program: Program, X: np.ndarray, y: np.ndarray, y_var: float) -> None:
        pred = program.evaluate(X)
        if not np.all(np.isfinite(pred)):
            program.raw_fitness = np.inf
        else:
            program.raw_fitness = float(np.mean((pred - y) ** 2) / y_var)
        program.fitness = program.raw_fitness + self.parsimony_coefficient * len(program)

    # ---------------------------------------------------------------- sklearn-style API
    def fit(self, X: np.ndarray, y: np.ndarray) -> SymbolicRegressor:
        """Evolve programs that map ``X`` to ``y``.

        Args:
            X: Inputs of shape ``(n_samples, n_features)``.
            y: Targets of shape ``(n_samples,)``.

        Returns:
            ``self``.
        """
        X = check_2d(X)
        y_arr = to_numpy(y).astype(np.float64).ravel()
        if y_arr.shape[0] != X.shape[0]:
            raise DataError("X and y have different numbers of samples.")
        if not np.all(np.isfinite(y_arr)):
            raise DataError("y contains NaN or inf values.")
        y_var = float(np.var(y_arr)) or 1.0
        rng = self._rng
        self.n_features_ = X.shape[1]
        population = self.ramped_half_and_half(self.population_size, rng)
        self.best_program_ = None
        self.history_ = []
        self.generations_ = 0
        for gen in range(self.generations):
            if gen > 0:
                population = [self.make_offspring(population, rng) for _ in range(self.population_size)]
            for p in population:
                self._evaluate(p, X, y_arr, y_var)
            best = min(population, key=lambda p: (p.raw_fitness, len(p)))
            if self.best_program_ is None or (best.raw_fitness, len(best)) < (
                self.best_program_.raw_fitness,
                len(self.best_program_),
            ):
                self.best_program_ = best.copy()
                self.best_program_.raw_fitness, self.best_program_.fitness = best.raw_fitness, best.fitness
            self.history_.append(
                {
                    "generation": float(gen),
                    "best_raw_fitness": float(best.raw_fitness),
                    "best_length": float(len(best)),
                    "mean_length": float(np.mean([len(p) for p in population])),
                }
            )
            self.generations_ = gen + 1
            if self.best_program_.raw_fitness <= self.stopping_criteria:
                break
        return self

    @property
    def formula_(self) -> str:
        """Infix formula of the best program."""
        if self.best_program_ is None:
            raise DataError("SymbolicRegressor is not fitted; call fit() first.")
        return self.best_program_.to_infix()

    def expression(self, feature_names: Sequence[str] | None = None, precision: int = 4) -> str:
        """Export the best program as an infix expression string.

        Args:
            feature_names: Optional variable names (default ``x0, x1, ...``).
            precision: Significant digits for constants.

        Returns:
            The formula, e.g. ``'(x0 * x0) + x0'``.

        Raises:
            DataError: If called before :meth:`fit`.
        """
        if self.best_program_ is None:
            raise DataError("SymbolicRegressor is not fitted; call fit() first.")
        return self.best_program_.to_infix(feature_names=feature_names, precision=precision)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Evaluate the best program, shape ``(n_samples,)``."""
        if self.best_program_ is None:
            raise DataError("SymbolicRegressor is not fitted; call fit() first.")
        X = check_2d(X)
        if X.shape[1] != self.n_features_:
            raise DataError(f"Expected {self.n_features_} features, got {X.shape[1]}.")
        return self.best_program_.evaluate(X)

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Coefficient of determination ``R^2``."""
        y_arr = to_numpy(y).astype(np.float64).ravel()
        resid = np.sum((self.predict(X) - y_arr) ** 2)
        total = np.sum((y_arr - y_arr.mean()) ** 2)
        return float(1.0 - resid / total) if total > 0 else 0.0

    def __str__(self) -> str:
        """Best formula, or a placeholder before fitting."""
        return self.formula_ if self.best_program_ is not None else "SymbolicRegressor(unfitted)"


@register_model("symbolic_regression")
class SymbolicRegressionModel(ClassicalModel):
    """``ClassicalModel`` wrapper around :class:`SymbolicRegressor`."""

    def __init__(self, seed: SeedLike = 0, **kwargs: Any) -> None:
        """Create the wrapper.

        Args:
            seed: Integer seed or generator.
            **kwargs: :class:`SymbolicRegressor` arguments.
        """
        super().__init__()
        self.model = SymbolicRegressor(seed=seed, **kwargs)
        self._is_fitted = False

    def fit(self, X: torch.Tensor, y: torch.Tensor | None = None) -> None:
        """Evolve the formula (targets are required)."""
        if y is None:
            raise DataError("SymbolicRegressionModel.fit requires targets y.")
        super().fit(X, y)

    @property
    def formula(self) -> str:
        """Infix formula of the fitted program."""
        return self.model.formula_

    def expression(self, feature_names: Sequence[str] | None = None) -> str:
        """Infix expression string of the fitted program (see :meth:`SymbolicRegressor.expression`)."""
        return self.model.expression(feature_names=feature_names)
