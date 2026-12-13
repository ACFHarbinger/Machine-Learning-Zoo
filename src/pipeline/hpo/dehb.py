"""
Differential Evolution Hyperband (DEHB) wrapper.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Union

import ConfigSpace
import ConfigSpace.hyperparameters as CSHP
from dehb import DEHB as _UpstreamDEHB

__all__ = ["DEHB", "DifferentialEvolutionHyperband", "get_config_space"]


def get_config_space(opts: dict[str, Any]) -> ConfigSpace.ConfigurationSpace:
    """Build a ConfigSpace from HPO options.

    Args:
        opts: Either ``{"problem": "wcvrp", "hop_range": [lo, hi]}`` or
            ``{"config_space_params": {name: (low, high) | [choices...]}}``.

    Returns:
        A ConfigSpace with the requested hyperparameters.
    """
    cs = ConfigSpace.ConfigurationSpace()
    if opts.get("problem") == "wcvrp":
        range_vals = opts.get("hop_range", [0.0, 1.0])
        for name in ("w_lost", "w_prize", "w_length", "w_overflows"):
            cs.add(
                CSHP.UniformFloatHyperparameter(
                    name, lower=range_vals[0], upper=range_vals[1]
                )
            )
    elif "config_space_params" in opts:
        params = opts["config_space_params"]
        for name, space in params.items():
            if isinstance(space, tuple) and len(space) == 2:
                cs.add(
                    CSHP.UniformFloatHyperparameter(
                        name, lower=space[0], upper=space[1]
                    )
                )
            elif isinstance(space, list):
                cs.add(CSHP.CategoricalHyperparameter(name, choices=space))
    return cs


class DifferentialEvolutionHyperband(_UpstreamDEHB):
    """
    Wrapper for DEHB to be compatible with the existing interface expected by
    the WSmart-Route HPO pipeline and tests.
    """

    def __init__(
        self,
        cs: (
            dict[str, Union[tuple[float, float], list]] | ConfigSpace.ConfigurationSpace
        ),
        f: Callable,
        min_fidelity: int = 1,
        max_fidelity: int = 10,
        eta: int = 3,
        n_workers: int = 1,
        output_path: str = "./dehb_output",
        **kwargs,
    ):
        """
        Initialize DifferentialEvolutionHyperband wrapper.

        Args:
            cs: Configuration space definition (dict of ranges or a ConfigSpace).
            f: Objective function to minimize.
            min_fidelity: Minimum fidelity (e.g. epochs).
            max_fidelity: Maximum fidelity.
            eta: Halving rate.
            n_workers: Number of workers.
            output_path: Path for logs and results.
            **kwargs: Additional arguments for DEHB.
        """
        self.parameter_names = list(cs.keys()) if isinstance(cs, dict) else []

        config_space: ConfigSpace.ConfigurationSpace | dict = cs
        if isinstance(cs, dict):
            config_space = ConfigSpace.ConfigurationSpace()
            for name, bounds in cs.items():
                if isinstance(bounds, tuple) and len(bounds) == 2:
                    hp = CSHP.UniformFloatHyperparameter(
                        name, lower=bounds[0], upper=bounds[1]
                    )
                elif isinstance(bounds, list):
                    hp = CSHP.CategoricalHyperparameter(name, choices=bounds)
                else:
                    raise TypeError(
                        f"Unsupported search space for '{name}': {bounds!r}"
                    )
                config_space.add(hp)

        super().__init__(
            cs=config_space,
            f=f,
            min_fidelity=min_fidelity,
            max_fidelity=max_fidelity,
            eta=eta,
            n_workers=n_workers,
            output_path=output_path,
            **kwargs,
        )

    def run(self, fevals: int = 100, **kwargs):
        """
        Run DEHB optimization.

        Args:
            fevals: Number of function evaluations budget.

        Returns:
            Tuple of (best_config, runtime, history)
        """
        start_time = time.time()

        super().run(fevals=fevals, **kwargs)

        total_runtime = time.time() - start_time

        best_config, best_score = self.get_incumbents()

        if hasattr(best_config, "get_dictionary"):
            best_config = best_config.get_dictionary()

        return best_config, total_runtime, self.history


# Public name expected by tests and downstream HPO callers.
DEHB = DifferentialEvolutionHyperband
