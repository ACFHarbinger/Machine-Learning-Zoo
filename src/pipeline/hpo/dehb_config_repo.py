"""Backward-compatible re-export of DEHB's configuration repository.

The in-tree copy was replaced by the ``dehb`` package. Downstream code and
tests still import ``ConfigRepository`` from this module.
"""

from __future__ import annotations

from dehb.utils.config_repository import ConfigItem, ConfigRepository, ResultItem

__all__ = ["ConfigItem", "ConfigRepository", "ResultItem"]
