"""Backward-compatible re-export of :mod:`src.config`.

``src/config.py`` is the single configuration module for the project.
This module only re-exports its public names so existing imports such as
``from src.utils.config import load_config, DictConfig`` keep working.
"""

from src.config import (  # noqa: F401
    DictConfig,
    get_nested_value,
    load_config,
    merge_configs,
    save_config,
    set_nested_value,
)

__all__ = [
    "DictConfig",
    "load_config",
    "save_config",
    "merge_configs",
    "get_nested_value",
    "set_nested_value",
]
