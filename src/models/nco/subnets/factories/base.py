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
  ``norm_config`` / ``activation_config`` are expanded into the individual arguments an encoder takes, and
  keywords an encoder cannot accept are dropped.

Attributes:
    NeuralComponentFactory: Abstract encoder/decoder factory.
    DECODER_TARGETS: Decoder name -> ``"module:attr"``.
    KNOWN_DECODER_TYPES: Upstream decoder names.
    register_decoder_target: Add or replace a decoder target.
    create_decoder_by_type: Build a decoder by name.
    import_target: Import ``"module:attr"`` with an actionable error.
    build_component: Instantiate a class from a generic keyword set.

Example:
    >>> register_decoder_target("pointer", "src.models.nco.pointer_network:PointerDecoder")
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

#: Upstream decoder names and the zoo targets expected from the model packages that own them. They are imported on
#: first use only; :func:`register_decoder_target` replaces a target.
DECODER_TARGETS: dict[str, str] = {
    "attention": f"{NCO_PACKAGE}.attention_model:GlimpseDecoder",
    "glimpse": f"{NCO_PACKAGE}.attention_model:GlimpseDecoder",
    "deep": f"{NCO_PACKAGE}.deep_decoder:DeepGATDecoder",
    "gat": f"{NCO_PACKAGE}.deep_decoder:DeepGATDecoder",
    "graph_attention": f"{NCO_PACKAGE}.deep_decoder:DeepGATDecoder",
    "pointer": f"{NCO_PACKAGE}.pointer_network:PointerDecoder",
    "mdam": f"{NCO_PACKAGE}.mdam:MDAMDecoder",
    "polynet": f"{NCO_PACKAGE}.polynet:PolyNetDecoder",
    "aco": f"{NCO_PACKAGE}.deepaco:ACODecoder",
}
KNOWN_DECODER_TYPES = tuple(DECODER_TARGETS)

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
    target = DECODER_TARGETS.get(key)
    if target is None:
        raise ConfigurationError(f"Unknown decoder_type: {decoder_type}. Choose from {sorted(DECODER_TARGETS)}.")
    decoder_cls = import_target(target, what=f"decoder {key!r}")
    return build_component(decoder_cls, kwargs)


def build_component(cls: Any, kwargs: dict[str, Any]) -> Any:
    """Instantiate ``cls`` from a generic keyword set.

    ``norm_config`` / ``activation_config`` are expanded into the individual arguments ``cls`` takes when it has no
    parameter of that name (explicit arguments win); without ``**kwargs`` in its signature, keywords it does not
    accept are dropped.

    Args:
        cls: Class to build.
        kwargs: Keyword arguments.

    Returns:
        The instance.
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
    if not takes_var_kw:
        kwargs = {k: v for k, v in kwargs.items() if k in params}
    return cls(**kwargs)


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
    "KNOWN_DECODER_TYPES",
    "NCO_PACKAGE",
    "NeuralComponentFactory",
    "build_component",
    "create_decoder_by_type",
    "import_target",
    "register_decoder_target",
]
