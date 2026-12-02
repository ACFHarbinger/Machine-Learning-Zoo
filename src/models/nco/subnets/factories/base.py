"""Abstract component factory, lazy target import and decoder lookup by name.

Adapted from WSmart-Route ``logic/src/models/subnets/factories/base.py``.

Differences from upstream:

* Decoders are resolved lazily from ``"module:attr"`` targets, as upstream, but the decoders belong to the model
  packages of other units, so the table is a registry (:func:`register_decoder_target`) and a target that cannot be
  imported raises :class:`~src.exceptions.ConfigurationError` naming what to register. Unknown names raise
  :class:`~src.exceptions.ConfigurationError` instead of ``ValueError``.
* :func:`build_component` adapts the attention model's generic factory keyword set to each encoder. Upstream passed
  it unchanged, so encoders that build their configuration objects from individual arguments (GAC, GGAC) received
  ``norm_config`` twice and encoders without ``**kwargs`` (TGC) rejected the extra keys, both with ``TypeError``.
  ``norm_config`` / ``activation_config`` are expanded into the individual arguments an encoder takes,
  ``n_heads`` / ``n_layers`` are renamed to ``num_heads`` / ``num_layers`` for classes that use those names, and
  only the attention model's generic keywords (:data:`GENERIC_KEYWORDS`) are dropped when a class cannot take them.
  Any other keyword the class does not name (a typo, an option of another encoder) raises
  :class:`~src.exceptions.ConfigurationError`, or warns when the class has a ``**kwargs`` sink; a non-default generic ``aggregation`` that the class cannot take
  warns and names the class's own aggregation argument.
* Upstream names without a zoo class yet (``"deep"``, ``"gat"``, ``"graph_attention"``: the deep graph attention
  decoder) are listed with no target; using them raises :class:`~src.exceptions.ConfigurationError` asking for a
  :func:`register_decoder_target` call.

Attributes:
    NeuralComponentFactory: Abstract encoder/decoder factory.
    DECODER_TARGETS: Decoder name -> ``"module:attr"`` (None: known name, nothing registered yet).
    GENERIC_KEYWORDS: Keywords of the attention model's factory calls that a component may ignore.
    KNOWN_DECODER_TYPES: Upstream decoder names.
    register_decoder_target: Add or replace a decoder target.
    create_decoder_by_type: Build a decoder by name.
    import_target: Import ``"module:attr"`` with an actionable error.
    build_component: Instantiate a class from a generic keyword set.

Example:
    >>> register_decoder_target("deep", "my_package.decoders:DeepGATDecoder")
    >>> decoder = create_decoder_by_type("pointer", embed_dim=128)
"""

from __future__ import annotations

import importlib
import inspect
import warnings
from abc import ABC, abstractmethod
from typing import Any

from torch import nn

from .....exceptions import ConfigurationError
from ..modules import ActivationConfig, NormalizationConfig

#: Root package of the NCO models (``src.models.nco``), used to name the lazy targets of other model packages.
NCO_PACKAGE = __name__.rsplit(".subnets", 1)[0]

#: Upstream decoder names and the zoo classes of the model packages that own them. They are imported on first use
#: only; :func:`register_decoder_target` adds or replaces a target. ``None`` marks an upstream name no zoo package
#: provides yet (the deep graph attention decoder): it must be registered before use.
DECODER_TARGETS: dict[str, str | None] = {
    "attention": f"{NCO_PACKAGE}.attention_model:GlimpseDecoder",
    "glimpse": f"{NCO_PACKAGE}.attention_model:GlimpseDecoder",
    "deep": None,
    "gat": None,
    "graph_attention": None,
    "pointer": f"{NCO_PACKAGE}.pointer_network:PointerNetworkDecoder",
    "mdam": f"{NCO_PACKAGE}.mdam:MDAMDecoder",
    "polynet": f"{NCO_PACKAGE}.polynet:PolyNetDecoder",
    "aco": f"{NCO_PACKAGE}.deepaco:ACODecoder",
}
KNOWN_DECODER_TYPES = tuple(DECODER_TARGETS)

#: Keywords upstream's attention model passes to every ``create_encoder`` / ``create_decoder`` call. A component that
#: cannot take one of them builds without it; any other rejected keyword is an error.
GENERIC_KEYWORDS = frozenset(
    {
        # encoder call
        "embed_dim",
        "feed_forward_hidden",
        "n_layers",
        "n_sublayers",
        "norm_config",
        "activation_config",
        "dropout_rate",
        "aggregation",
        "hyper_expansion",
        "connection_type",
        "n_heads",
        "mask_inner",
        "mask_graph",
        "spatial_bias",
        "spatial_bias_scale",
        # decoder call
        "hidden_dim",
        "problem",
        "step_context_dim",
        "predictor_layers",
        "tanh_clipping",
        "mask_logits",
        "shrink_size",
    }
)
#: Generic name -> name used by some components (MDAM: ``num_heads``, ``num_layers``).
_ALIASES = {"n_heads": "num_heads", "n_layers": "num_layers"}
#: Aggregation argument names of the graph encoders (the generic ``aggregation`` is not forwarded to them).
_AGGREGATION_ARGS = ("agg", "aggregate")

_NORM_FIELDS = {
    # encoder argument -> NormalizationConfig field
    "normalization": "norm_type",
    "norm": "norm_type",
    "epsilon_alpha": "epsilon",
    "learn_affine": "learn_affine",
    "track_stats": "track_stats",
    "track_norm": "track_stats",
    "momentum_beta": "momentum",
    "locresp_k": "k_lrnorm",
    "n_groups": "n_groups",
}
_ACTIVATION_FIELDS = {
    # encoder argument -> ActivationConfig field
    "activation": "name",
    "af_param": "param",
    "threshold": "threshold",
    "replacement_value": "replacement_value",
    "n_params": "n_params",
    "uniform_range": "range",
}


def import_target(target: str, what: str = "component") -> Any:
    """Import ``"package.module:attribute"``.

    Args:
        target: Import path.
        what: Description used in the error message.

    Returns:
        The attribute.

    Raises:
        ConfigurationError: If the module or the attribute is missing.
    """
    module_name, _, attr = target.partition(":")
    try:
        return getattr(importlib.import_module(module_name), attr)
    except (ImportError, AttributeError) as exc:
        raise ConfigurationError(
            f"{what} {target!r} is not available ({type(exc).__name__}: {exc}). It is provided by the model package "
            f"{module_name!r}; add that package, or point the name at another class with the matching "
            "register_*_target function of src.models.nco.subnets.factories."
        ) from exc


def register_decoder_target(name: str, target: str | type[nn.Module]) -> None:
    """Add or replace a decoder target.

    Args:
        name: Decoder name (lower case).
        target: ``"module:attr"`` or the class itself.
    """
    key = name.lower()
    value = target if isinstance(target, str) else f"{target.__module__}:{target.__qualname__}"
    previous = DECODER_TARGETS.get(key)
    if previous is not None and previous != value:
        warnings.warn(f"decoder {key!r} re-registered: {previous} replaced by {value}", RuntimeWarning, stacklevel=2)
    DECODER_TARGETS[key] = value


def create_decoder_by_type(decoder_type: str, **kwargs: Any) -> nn.Module:
    """Instantiate a decoder by name.

    Args:
        decoder_type: Decoder name (case-insensitive).
        kwargs: Constructor arguments.

    Returns:
        The decoder.

    Raises:
        ConfigurationError: For an unknown name or a target that cannot be imported.
    """
    key = decoder_type.lower()
    if key not in DECODER_TARGETS:
        raise ConfigurationError(f"Unknown decoder_type: {decoder_type}. Choose from {sorted(DECODER_TARGETS)}.")
    target = DECODER_TARGETS[key]
    if target is None:
        raise ConfigurationError(
            f"decoder {key!r} has no zoo class yet; register one with "
            f"register_decoder_target({key!r}, <class or 'module:attr'>)."
        )
    decoder_cls = import_target(target, what=f"decoder {key!r}")
    return build_component(decoder_cls, kwargs)


def build_component(cls: Any, kwargs: dict[str, Any]) -> Any:
    """Instantiate ``cls`` from a generic keyword set.

    * ``norm_config`` / ``activation_config`` are expanded into the individual arguments ``cls`` takes when it has
      no parameter of that name (explicit arguments win).
    * ``n_heads`` / ``n_layers`` become ``num_heads`` / ``num_layers`` when ``cls`` takes only the latter.
    * Keywords of :data:`GENERIC_KEYWORDS` that ``cls`` does not name are dropped (or go to its ``**kwargs``).
    * Any other keyword ``cls`` does not name raises, or warns when ``cls`` takes ``**kwargs``.
    * A non-default ``aggregation`` that ``cls`` cannot take while it has ``agg`` / ``aggregate`` warns.

    Args:
        cls: Class to build.
        kwargs: Keyword arguments.

    Returns:
        The instance.

    Raises:
        ConfigurationError: If ``cls`` (without ``**kwargs``) rejects a keyword outside :data:`GENERIC_KEYWORDS`.
    """
    params = inspect.signature(cls).parameters
    takes_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    kwargs = dict(kwargs)
    for key, fields, config_type in (
        ("norm_config", _NORM_FIELDS, NormalizationConfig),
        ("activation_config", _ACTIVATION_FIELDS, ActivationConfig),
    ):
        if key in params or key not in kwargs:
            continue
        config = kwargs.pop(key)
        if not isinstance(config, config_type):
            continue
        for arg, field in fields.items():
            if arg in params and arg not in kwargs:
                kwargs[arg] = getattr(config, field)
    for generic, alias in _ALIASES.items():
        if generic in kwargs and generic not in params and alias in params and alias not in kwargs:
            kwargs[alias] = kwargs.pop(generic)
    rejected = sorted(k for k in kwargs if k not in params and k not in GENERIC_KEYWORDS)
    if rejected and not takes_var_kw:
        raise ConfigurationError(
            f"{cls.__name__} does not accept {rejected}. Its arguments are {sorted(params)}; the generic keywords "
            f"it may ignore are {sorted(GENERIC_KEYWORDS)}."
        )
    if rejected:
        warnings.warn(
            f"{cls.__name__} has no named argument {rejected}; they go to its **kwargs unchecked (a typo there is "
            "ignored). Its named arguments are "
            f"{sorted(n for n, p in params.items() if p.kind is not inspect.Parameter.VAR_KEYWORD)}.",
            UserWarning,
            stacklevel=3,
        )
    if "aggregation" in kwargs and "aggregation" not in params:
        for arg in _AGGREGATION_ARGS:
            default = params[arg].default if arg in params else None
            # A None default marks an unused argument (GAT keeps ``agg`` for API compatibility only).
            if arg in params and arg not in kwargs and default is not None and kwargs["aggregation"] != default:
                warnings.warn(
                    f"{cls.__name__} ignores aggregation={kwargs['aggregation']!r} and keeps {arg}={default!r}; "
                    f"pass {arg}= to change it",
                    UserWarning,
                    stacklevel=3,
                )
    if takes_var_kw:
        return cls(**kwargs)
    return cls(**{k: v for k, v in kwargs.items() if k in params})


class NeuralComponentFactory(ABC):
    """Abstract factory of encoders and decoders."""

    @abstractmethod
    def create_encoder(self, **kwargs: Any) -> nn.Module:
        """Create an encoder.

        Args:
            kwargs: Architecture configuration.

        Returns:
            The encoder.
        """

    def create_decoder(self, decoder_type: str = "attention", **kwargs: Any) -> nn.Module:
        """Create a decoder by name (see :data:`DECODER_TARGETS`).

        Args:
            decoder_type: Decoder name.
            kwargs: Architecture configuration.

        Returns:
            The decoder.
        """
        return create_decoder_by_type(decoder_type, **kwargs)


__all__ = [
    "DECODER_TARGETS",
    "GENERIC_KEYWORDS",
    "KNOWN_DECODER_TYPES",
    "NCO_PACKAGE",
    "NeuralComponentFactory",
    "build_component",
    "create_decoder_by_type",
    "import_target",
    "register_decoder_target",
]
