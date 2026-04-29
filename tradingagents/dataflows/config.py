import tradingagents.default_config as default_config
from typing import Dict, Optional

# Use default config but allow it to be overridden
_config: Optional[Dict] = None
_historical_provider = None


def initialize_config():
    """Initialize the configuration with default values."""
    global _config
    if _config is None:
        _config = default_config.DEFAULT_CONFIG.copy()


def set_config(config: Dict):
    """Update the configuration with custom values."""
    global _config
    if _config is None:
        _config = default_config.DEFAULT_CONFIG.copy()
    _config.update(config)
    if "historical_data_provider" in config:
        set_historical_data_provider(config["historical_data_provider"])


def get_config() -> Dict:
    """Get the current configuration."""
    if _config is None:
        initialize_config()
    return _config.copy()


def set_historical_data_provider(provider) -> None:
    global _historical_provider
    _historical_provider = provider


def clear_historical_data_provider() -> None:
    global _historical_provider
    _historical_provider = None


def get_historical_data_provider():
    global _historical_provider
    if _historical_provider is not None:
        return _historical_provider

    config = get_config()
    if not config.get("historical_mode"):
        return None

    from .historical_provider import create_historical_data_provider

    _historical_provider = create_historical_data_provider(config=config)
    return _historical_provider


# Initialize with default config
initialize_config()
