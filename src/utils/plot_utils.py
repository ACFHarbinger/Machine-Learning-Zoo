"""Backward-compatible module path for ``src.utils.logging.plot_utils``."""

from __future__ import annotations

import sys

from .logging import plot_utils as _impl

sys.modules[__name__] = _impl
