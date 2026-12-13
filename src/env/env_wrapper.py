"""Backward-compatible module path for ``src.envs.env_wrapper``."""

from __future__ import annotations

import sys

from src.envs import env_wrapper as _impl

sys.modules[__name__] = _impl
