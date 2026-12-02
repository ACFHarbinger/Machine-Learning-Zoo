"""Neural combinatorial-optimisation (NCO) models for the routing environments of :mod:`src.envs.routing`.

Adapted from WSmart-Route ``logic/src/models``. Layout:

* :mod:`src.models.nco.common`: policy contract, autoregressive / non-autoregressive / improvement base classes,
  decoding strategies, critic network.
* :mod:`src.models.nco.subnets`: shared building blocks (``modules``, ``embeddings``, ``encoders``, ``decoders``).
* one subpackage per model (added by later work), e.g. ``src/models/nco/attention_model/``. A model subpackage
  registers its policy with :func:`src.models.registry.register_model` when imported.

:func:`load_all` imports every subpackage with :mod:`pkgutil`, so adding a model means adding a directory: no
shared list needs editing.

Attributes:
    load_all: Import every subpackage; returns the import errors per subpackage.
    loaded_subpackages: Names of the subpackages imported by :func:`load_all`.

Example:
    >>> from src.models.nco import load_all
    >>> failures = load_all()
    >>> assert not failures, failures
"""

from __future__ import annotations

import importlib
import logging
import pkgutil

logger = logging.getLogger(__name__)

_LOADED: dict[str, str | None] = {}


def load_all(reload_failed: bool = False) -> dict[str, str]:
    """Import every subpackage of :mod:`src.models.nco` so their registrations run.

    A subpackage that fails with :class:`ImportError` (e.g. a missing optional dependency) is reported and
    skipped; the others still load.

    Args:
        reload_failed: Retry subpackages whose import failed on an earlier call.

    Returns:
        Subpackage name -> import error message, for the subpackages that failed (empty when all loaded).
    """
    for info in pkgutil.iter_modules(__path__):
        if not info.ispkg:
            continue
        name = info.name
        if name in _LOADED and (_LOADED[name] is None or not reload_failed):
            continue
        try:
            importlib.import_module(f"{__name__}.{name}")
        except ImportError as exc:
            _LOADED[name] = f"{type(exc).__name__}: {exc}"
            logger.warning("src.models.nco: subpackage %r not loaded (%s)", name, _LOADED[name])
        else:
            _LOADED[name] = None
    return {name: err for name, err in _LOADED.items() if err is not None}


def loaded_subpackages() -> list[str]:
    """Subpackages imported successfully by :func:`load_all`.

    Returns:
        Sorted names.
    """
    return sorted(name for name, err in _LOADED.items() if err is None)


__all__ = ["load_all", "loaded_subpackages"]
