import os
import tomllib
from pathlib import Path
from typing import Any

from tradingagents.default_config import DEFAULT_CONFIG

try:
    from dotenv import load_dotenv
except Exception:  # pragma: no cover - optional import guard
    load_dotenv = None


_DOTENV_LOADED = False


def _load_repo_dotenv() -> None:
    global _DOTENV_LOADED
    if _DOTENV_LOADED or load_dotenv is None:
        return

    env_path = Path(__file__).resolve().parent.parent / ".env"
    if env_path.exists():
        load_dotenv(dotenv_path=env_path, override=False)
    _DOTENV_LOADED = True


def _allow_config_token() -> bool:
    value = os.getenv("TRADINGAGENTS_ALLOW_CONFIG_TOKEN", "")
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _disable_role_runtime_overrides() -> bool:
    value = os.getenv("TRADINGAGENTS_DISABLE_ROLE_RUNTIME_OVERRIDES", "")
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _read_raw_config(config_path: Path | None) -> dict[str, Any]:
    if config_path is None:
        config_path = Path(__file__).resolve().parent.parent / "config.toml"
    if not config_path.exists():
        return {}
    with config_path.open("rb") as fh:
        return tomllib.load(fh)


def _role_env_var(role: str, suffix: str) -> str:
    return f"TRADINGAGENTS_{role.upper()}_{suffix}"


def _read_optional_float_env(name: str) -> float | None:
    raw = os.getenv(name)
    if raw is None:
        return None
    value = raw.strip()
    if not value:
        return None
    return float(value)


def _read_optional_int_env(name: str) -> int | None:
    raw = os.getenv(name)
    if raw is None:
        return None
    value = raw.strip()
    if not value:
        return None
    return int(value)


def load_runtime_settings(
    config_path: Path | None = None,
    *,
    allow_config_token: bool | None = None,
) -> dict[str, Any]:
    """Load runtime settings from env first, then fall back to local config.toml.

    Plaintext bearer tokens embedded in config files are only used when the
    operator explicitly opts in via TRADINGAGENTS_ALLOW_CONFIG_TOKEN=1.
    """
    _load_repo_dotenv()
    if allow_config_token is None:
        allow_config_token = _allow_config_token()
    settings: dict[str, Any] = {
        "api_key": os.getenv("OPENAI_API_KEY"),
        "base_url": os.getenv("OPENAI_BASE_URL"),
        "model": os.getenv("OPENAI_MODEL"),
        "reasoning_effort": os.getenv("OPENAI_REASONING_EFFORT"),
        "temperature": _read_optional_float_env("OPENAI_TEMPERATURE"),
        "top_p": _read_optional_float_env("OPENAI_TOP_P"),
        "seed": _read_optional_int_env("OPENAI_SEED"),
        "alpha_vantage_min_interval_seconds": None,
        "configured_provider_name": None,
        "config_token_available": False,
        "allow_config_token": allow_config_token,
    }

    raw_config = _read_raw_config(config_path)
    if raw_config:
        provider_name = raw_config.get("model_provider")
        provider_config = raw_config.get("model_providers", {}).get(provider_name, {})

        settings["configured_provider_name"] = provider_name
        settings["config_token_available"] = bool(provider_config.get("experimental_bearer_token"))
        if allow_config_token:
            settings["api_key"] = settings["api_key"] or provider_config.get("experimental_bearer_token")
        settings["base_url"] = settings["base_url"] or provider_config.get("base_url")
        settings["model"] = settings["model"] or raw_config.get("model")
        settings["reasoning_effort"] = settings["reasoning_effort"] or raw_config.get("model_reasoning_effort")
        if settings["temperature"] is None and raw_config.get("model_temperature") is not None:
            settings["temperature"] = float(raw_config.get("model_temperature"))
        if settings["top_p"] is None and raw_config.get("model_top_p") is not None:
            settings["top_p"] = float(raw_config.get("model_top_p"))
        if settings["seed"] is None and raw_config.get("model_seed") is not None:
            settings["seed"] = int(raw_config.get("model_seed"))
        settings["alpha_vantage_min_interval_seconds"] = (
            settings["alpha_vantage_min_interval_seconds"]
            or raw_config.get("alpha_vantage_min_interval_seconds")
        )

    settings["base_url"] = settings["base_url"] or DEFAULT_CONFIG["backend_url"]
    settings["model"] = settings["model"] or "gpt-5.4"

    return settings


def load_role_runtime_settings(
    role: str,
    config_path: Path | None = None,
    *,
    allow_config_token: bool | None = None,
) -> dict[str, Any]:
    """Load optional role-specific runtime settings layered over the default ones."""
    base_settings = load_runtime_settings(
        config_path=config_path,
        allow_config_token=allow_config_token,
    )
    if allow_config_token is None:
        allow_config_token = _allow_config_token()
    raw_config = _read_raw_config(config_path)
    role_overrides = raw_config.get("role_model_overrides", {}).get(role, {}) if raw_config else {}

    settings = dict(base_settings)
    settings["role"] = role
    settings["override_active"] = False
    settings["config_token_available"] = bool(role_overrides.get("experimental_bearer_token"))
    settings["allow_config_token"] = allow_config_token
    settings["role_overrides_disabled"] = _disable_role_runtime_overrides()

    if settings["role_overrides_disabled"]:
        return settings

    env_keys = {
        "api_key": _role_env_var(role, "OPENAI_API_KEY"),
        "base_url": _role_env_var(role, "OPENAI_BASE_URL"),
        "model": _role_env_var(role, "OPENAI_MODEL"),
        "reasoning_effort": _role_env_var(role, "OPENAI_REASONING_EFFORT"),
        "temperature": _role_env_var(role, "OPENAI_TEMPERATURE"),
        "top_p": _role_env_var(role, "OPENAI_TOP_P"),
        "seed": _role_env_var(role, "OPENAI_SEED"),
    }
    env_overrides = {key: os.getenv(env_name) for key, env_name in env_keys.items()}
    env_override_active = any(env_name in os.environ for env_name in env_keys.values())
    config_override_active = bool(role_overrides)
    settings["override_active"] = env_override_active or config_override_active

    if allow_config_token and role_overrides.get("experimental_bearer_token"):
        settings["api_key"] = role_overrides["experimental_bearer_token"]
    if role_overrides.get("base_url"):
        settings["base_url"] = role_overrides["base_url"]
    if role_overrides.get("model"):
        settings["model"] = role_overrides["model"]
    if role_overrides.get("model_reasoning_effort"):
        settings["reasoning_effort"] = role_overrides["model_reasoning_effort"]
    if role_overrides.get("model_temperature") is not None:
        settings["temperature"] = float(role_overrides["model_temperature"])
    if role_overrides.get("model_top_p") is not None:
        settings["top_p"] = float(role_overrides["model_top_p"])
    if role_overrides.get("model_seed") is not None:
        settings["seed"] = int(role_overrides["model_seed"])

    for key, env_name in env_keys.items():
        if env_name not in os.environ:
            continue
        value = env_overrides[key]
        if key == "reasoning_effort":
            settings[key] = value or None
        elif key in {"temperature", "top_p"}:
            settings[key] = None if value is None or not value.strip() else float(value)
        elif key == "seed":
            settings[key] = None if value is None or not value.strip() else int(value)
        elif value:
            settings[key] = value

    return settings


def redact_setting(value: str | None) -> str | None:
    if not value:
        return None
    if len(value) <= 12:
        return "<set>"
    return f"{value[:6]}...{value[-4:]}"
