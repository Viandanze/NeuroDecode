"""Configuration management for NeuroDecode.

Single source of truth for configuration handling:

* ``_DEFAULT_CONFIG`` -- built-in defaults for the collaborative reasoning demo
  (acquisition / eeg_stream / bci / decoder / llm / feedback).
* ``DictConfig`` -- dict subclass with dot-notation access.
* ``load_config`` -- load a YAML file, deep-merged on top of the defaults.
  ``config_path=None`` resolves to ``configs/demo.yaml``. A missing file or
  missing PyYAML falls back to the built-in defaults instead of raising.
* ``save_config`` / ``merge_configs`` / ``get_nested_value`` / ``set_nested_value``
  -- helpers for YAML round-tripping and nested access.

``src/utils/config.py`` re-exports everything here for backwards compatibility.
"""

import copy
import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional, Union

try:
    import yaml
except ImportError:
    yaml = None

logger = logging.getLogger(__name__)

_DEFAULT_CONFIG = {
    'acquisition': {
        'sample_rate': 250,
        'window_size': 1000,
        'window_overlap': 500,
    },
    'eeg_stream': {
        'window_seconds': 2.0,
        'push_interval': 0.2,
        'display_channels': 8,
        'sample_rate': 250,
    },
    'bci': {
        'debounce_frames': 3,
        'confidence_threshold': 0.5,
        'selection_timeout': 15.0,
    },
    'decoder': {
        'model_sample_rate': 128.0,
        'bandpass_low': 4.0,
        'bandpass_high': 38.0,
        'n_classes': 4,
        'class_labels': ['left_hand', 'right_hand', 'feet', 'rest'],
    },
    'llm': {
        'default_backend': 'mock',
        'ollama': {'model': 'qwen2.5:7b', 'host': 'http://localhost:11434'},
        'api': {'url': '', 'key': '', 'model': 'gpt-4o-mini'},
        'coze': {'domain': '', 'project_id': '', 'poll_timeout': 120.0},
        'deepseek': {
            'flash_model': 'deepseek-chat',      # peak hours (cheap tier)
            'pro_model': 'deepseek-reasoner',    # off-peak (strong tier)
        },
        'cache': {'enabled': True, 'maxsize': 64, 'ttl': 300.0},
    },
    'feedback': {
        'host': '127.0.0.1',
        'port': 8080,
        'eeg_downsample': 2,   # push every Nth EEG sample to the UI (1 = off)
        'audio': {'enabled': True},
    },
}

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DEFAULT_CONFIG_PATH = os.path.join(_PROJECT_ROOT, 'configs', 'demo.yaml')


class DictConfig(dict):
    """Dictionary-based configuration class with dot notation access support.

    Example:
        config = DictConfig({'model': {'lr': 0.001}})
        print(config.model.lr)  # 0.001
    """

    def __init__(self, data: Optional[Dict] = None, **kwargs):
        super().__init__()
        if data:
            for key, value in data.items():
                if isinstance(value, dict):
                    self[key] = DictConfig(value)
                else:
                    self[key] = value
        for key, value in kwargs.items():
            if isinstance(value, dict):
                self[key] = DictConfig(value)
            else:
                self[key] = value

    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError:
            raise AttributeError(f"Configuration has no attribute '{key}'")

    def __setattr__(self, key: str, value: Any) -> None:
        if isinstance(value, dict) and not isinstance(value, DictConfig):
            self[key] = DictConfig(value)
        else:
            self[key] = value

    def __delattr__(self, key: str) -> None:
        try:
            del self[key]
        except KeyError:
            raise AttributeError(f"Configuration has no attribute '{key}'")

    def get(self, key: str, default: Any = None) -> Any:
        """Get configuration value with default fallback.

        Dot-separated keys are resolved as nested paths, so
        ``config.get('preprocessing.bandpass_low', 4)`` works as expected.
        """
        if '.' in key:
            return get_nested_value(self, key, default)
        try:
            return self[key]
        except KeyError:
            return default

    def to_dict(self) -> Dict:
        """Convert configuration back to plain dictionary."""
        result = {}
        for key, value in self.items():
            if isinstance(value, DictConfig):
                result[key] = value.to_dict()
            else:
                result[key] = value
        return result


def _deep_merge(base: Dict, override: Dict) -> None:
    """Recursively merge ``override`` into ``base`` in place."""
    for k, v in override.items():
        if k in base and isinstance(base[k], dict) and isinstance(v, dict):
            _deep_merge(base[k], v)
        else:
            base[k] = v


def load_config(config_path: Optional[Union[str, Path]] = None) -> DictConfig:
    """Load configuration from YAML file, deep-merged over the built-in defaults.

    Args:
        config_path: Path to a YAML config file. If None, uses
            ``configs/demo.yaml`` relative to the project root.

    Returns:
        ``DictConfig`` with all parameters. Missing file or missing PyYAML
        falls back to the built-in defaults (a warning is logged when an
        explicit path was given but not found).
    """
    config = copy.deepcopy(_DEFAULT_CONFIG)

    explicit_path = config_path is not None
    if config_path is None:
        config_path = _DEFAULT_CONFIG_PATH
    else:
        config_path = os.fspath(config_path)

    if yaml is not None and os.path.exists(config_path):
        with open(config_path, 'r', encoding='utf-8') as f:
            loaded = yaml.safe_load(f) or {}
        if not isinstance(loaded, dict):
            raise ValueError(f"Config file must contain a YAML mapping: {config_path}")
        _deep_merge(config, loaded)
        logger.info(f"Config loaded from {config_path}")
    elif explicit_path:
        logger.warning(f"Config file not found: {config_path} -- using built-in defaults")
    else:
        logger.info("Using default config (configs/demo.yaml not found or PyYAML not installed)")

    return DictConfig(config)


def save_config(config: Union[DictConfig, Dict], save_path: Union[str, Path]) -> None:
    """Save configuration to a YAML file.

    Args:
        config: Configuration object to save.
        save_path: Path where to save the configuration.
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info(f"Saving configuration to: {save_path}")

    if isinstance(config, DictConfig):
        config = config.to_dict()

    with open(save_path, 'w', encoding='utf-8') as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)


def merge_configs(base_config: Union[DictConfig, Dict],
                  override_config: Union[DictConfig, Dict]) -> DictConfig:
    """Merge two configurations, with override values taking precedence.

    Args:
        base_config: Base configuration (lower priority).
        override_config: Override configuration (higher priority).

    Returns:
        Merged ``DictConfig`` (inputs are not modified).
    """
    if not isinstance(base_config, DictConfig):
        base_config = DictConfig(base_config)
    if not isinstance(override_config, DictConfig):
        override_config = DictConfig(override_config)

    result = DictConfig()

    # Add all base config values
    for key, value in base_config.items():
        if isinstance(value, dict):
            result[key] = DictConfig(value.to_dict() if isinstance(value, DictConfig) else value)
        else:
            result[key] = value

    # Override with override config values
    for key, value in override_config.items():
        if isinstance(value, dict):
            if key in result and isinstance(result[key], dict):
                # Recursively merge nested configs
                result[key] = merge_configs(result[key], value)
            else:
                result[key] = DictConfig(value.to_dict() if isinstance(value, DictConfig) else value)
        else:
            result[key] = value

    return result


def get_nested_value(config: Dict, key_path: str, default: Any = None) -> Any:
    """Get value from nested configuration using dot notation.

    Args:
        config: Configuration object.
        key_path: Dot-separated path (e.g., 'model.hidden_size').
        default: Default value if key not found.

    Returns:
        Configuration value or default.
    """
    keys = key_path.split('.')
    value = config

    for key in keys:
        if isinstance(value, dict) and key in value:
            value = value[key]
        else:
            return default

    return value


def set_nested_value(config: Dict, key_path: str, value: Any) -> None:
    """Set value in nested configuration using dot notation.

    Args:
        config: Configuration object.
        key_path: Dot-separated path (e.g., 'model.hidden_size').
        value: Value to set.
    """
    keys = key_path.split('.')
    current = config

    for i, key in enumerate(keys[:-1]):
        if key not in current:
            current[key] = DictConfig()
        elif not isinstance(current[key], (dict, DictConfig)):
            raise ValueError(f"Cannot traverse non-dict value at '{'.'.join(keys[:i+1])}'")
        current = current[key]

    current[keys[-1]] = value
