from __future__ import annotations

import json
import os
import time
from pathlib import Path

import httpx

from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.llm_clients import create_llm_client
from tradingagents.runtime_settings import (
    load_role_runtime_settings,
    load_runtime_settings,
    redact_setting,
)


def normalize_proxy_environment() -> None:
    all_proxy = os.environ.get("ALL_PROXY") or os.environ.get("all_proxy")
    if all_proxy and all_proxy.startswith("socks://"):
        os.environ.pop("ALL_PROXY", None)
        os.environ.pop("all_proxy", None)


def missing_api_key_message(settings: dict) -> str:
    if settings.get("config_token_available") and not settings.get("allow_config_token"):
        return (
            "No runtime API key is available. Set OPENAI_API_KEY, or opt into "
            "config.toml experimental_bearer_token with TRADINGAGENTS_ALLOW_CONFIG_TOKEN=1."
        )
    return "No runtime API key is available from OPENAI_API_KEY."


def effective_provider_label(
    base_url: str | None,
    configured_provider_name: str | None,
) -> str:
    normalized = (base_url or "").lower()
    if "api.n1n.ai" in normalized:
        return "n1n"
    if "api.deepseek.com" in normalized:
        return "deepseek"
    if "api.openai.com" in normalized:
        return "openai"
    return configured_provider_name or "unknown"


def build_runtime_env_template() -> str:
    return "\n".join(
        [
            "# Main LLM gateway",
            "OPENAI_API_KEY=",
            "OPENAI_BASE_URL=",
            "OPENAI_MODEL=gpt-5.4",
            "OPENAI_REASONING_EFFORT=high",
            "OPENAI_TEMPERATURE=",
            "OPENAI_TOP_P=",
            "OPENAI_SEED=",
            "",
            "# Optional: temporarily allow config.toml experimental_bearer_token",
            "TRADINGAGENTS_ALLOW_CONFIG_TOKEN=",
            "",
            "# Optional: isolate fundamentals analyst onto a separate gateway/model",
            "TRADINGAGENTS_FUNDAMENTALS_OPENAI_API_KEY=",
            "TRADINGAGENTS_FUNDAMENTALS_OPENAI_BASE_URL=",
            "TRADINGAGENTS_FUNDAMENTALS_OPENAI_MODEL=",
            "TRADINGAGENTS_FUNDAMENTALS_OPENAI_REASONING_EFFORT=",
            "TRADINGAGENTS_FUNDAMENTALS_OPENAI_TEMPERATURE=",
            "TRADINGAGENTS_FUNDAMENTALS_OPENAI_TOP_P=",
            "TRADINGAGENTS_FUNDAMENTALS_OPENAI_SEED=",
            "",
            "# Market data stability",
            "ALPHA_VANTAGE_API_KEY=",
            "",
            "# SEC EDGAR historical fundamentals",
            "SEC_API_USER_AGENT=Your Name your_email@example.com",
        ]
    )


def build_runtime_toml_template() -> str:
    return "\n".join(
        [
            "# Add this to config.toml if you want a dedicated fundamentals gateway/model",
            "[role_model_overrides.fundamentals]",
            'base_url = "https://your-fundamentals-gateway.example.com/v1"',
            'model = "gpt-5.4"',
            'model_reasoning_effort = "high"',
            "model_temperature = 0.0",
            "model_top_p = 1.0",
            "model_seed = 7",
            'experimental_bearer_token = "YOUR_FUNDAMENTALS_TOKEN"',
        ]
    )


def probe_llm_completion(settings: dict, *, timeout_seconds: float) -> dict:
    if not settings.get("api_key"):
        return {"status": "missing", "duration_seconds": 0.0, "error": "missing_api_key"}

    client = create_llm_client(
        provider="openai",
        model=settings["model"],
        base_url=settings.get("base_url"),
        api_key=settings["api_key"],
        reasoning_effort=settings.get("reasoning_effort"),
        temperature=settings.get("temperature"),
        top_p=settings.get("top_p"),
        seed=settings.get("seed"),
        timeout=timeout_seconds,
        max_retries=0,
    )
    llm = client.get_llm()
    started = time.perf_counter()
    try:
        response = llm.invoke(
            [
                ("system", "Reply with OK only."),
                ("human", "OK?"),
            ]
        ).content
        return {
            "status": "ok",
            "duration_seconds": round(time.perf_counter() - started, 6),
            "preview": str(response).strip()[:80],
            "error": None,
        }
    except Exception as exc:
        return {
            "status": "error",
            "duration_seconds": round(time.perf_counter() - started, 6),
            "preview": None,
            "error": str(exc),
        }


def probe_snapshot(func, payload: dict) -> dict:
    started = time.perf_counter()
    try:
        result = func.invoke(payload)
        parsed = json.loads(result)
        return {
            "status": "ok",
            "duration_seconds": round(time.perf_counter() - started, 6),
            "keys": sorted(parsed.keys()) if isinstance(parsed, dict) else None,
            "error": None,
        }
    except Exception as exc:
        return {
            "status": "error",
            "duration_seconds": round(time.perf_counter() - started, 6),
            "keys": None,
            "error": str(exc),
        }


def build_runtime_graph_config_impl(
    *,
    historical_mode: bool = False,
    fast_mode: bool = False,
    require_api_key: bool = True,
    llm_timeout_seconds: float | None = 45,
    llm_max_retries: int | None = 1,
    allow_config_token: bool = False,
    config_overrides: dict | None = None,
    normalize_proxy_environment_fn=normalize_proxy_environment,
    load_runtime_settings_fn=load_runtime_settings,
    missing_api_key_message_fn=missing_api_key_message,
) -> dict:
    normalize_proxy_environment_fn()
    settings = load_runtime_settings_fn(allow_config_token=allow_config_token)
    if require_api_key and not settings["api_key"]:
        raise RuntimeError(missing_api_key_message_fn(settings))

    if settings["api_key"]:
        os.environ["OPENAI_API_KEY"] = settings["api_key"]
    if settings["base_url"]:
        os.environ["OPENAI_BASE_URL"] = settings["base_url"]

    config = DEFAULT_CONFIG.copy()
    config["llm_provider"] = "openai"
    config["backend_url"] = settings["base_url"]
    config["deep_think_llm"] = settings["model"]
    config["quick_think_llm"] = settings["model"]
    config["historical_mode"] = historical_mode
    config["llm_timeout_seconds"] = llm_timeout_seconds
    config["llm_max_retries"] = llm_max_retries
    config["allow_config_token"] = allow_config_token
    config["graph_execution_mode"] = "compressed" if fast_mode else "full"
    if settings["reasoning_effort"]:
        config["openai_reasoning_effort"] = settings["reasoning_effort"]
    if settings.get("temperature") is not None:
        config["openai_temperature"] = float(settings["temperature"])
    if settings.get("top_p") is not None:
        config["openai_top_p"] = float(settings["top_p"])
    if settings.get("seed") is not None:
        config["openai_seed"] = int(settings["seed"])
    if settings["alpha_vantage_min_interval_seconds"] is not None:
        config["alpha_vantage_min_interval_seconds"] = float(
            settings["alpha_vantage_min_interval_seconds"]
        )

    config["data_vendors"] = {
        "core_stock_apis": (
            "alpha_vantage"
            if os.getenv("ALPHA_VANTAGE_API_KEY")
            else "yfinance,alpha_vantage"
        ),
        "technical_indicators": (
            "alpha_vantage"
            if os.getenv("ALPHA_VANTAGE_API_KEY")
            else "yfinance,alpha_vantage"
        ),
        "fundamental_data": (
            "alpha_vantage"
            if os.getenv("ALPHA_VANTAGE_API_KEY")
            else "yfinance,alpha_vantage"
        ),
        "news_data": (
            "alpha_vantage"
            if os.getenv("ALPHA_VANTAGE_API_KEY")
            else "yfinance,alpha_vantage"
        ),
    }
    if config_overrides:
        config.update(config_overrides)
    return config


def validate_runtime_gateway_auth_impl(
    *,
    timeout_seconds: float = 15.0,
    allow_config_token: bool = False,
    auth_error_cls=RuntimeError,
    normalize_proxy_environment_fn=normalize_proxy_environment,
    load_runtime_settings_fn=load_runtime_settings,
    missing_api_key_message_fn=missing_api_key_message,
    validate_openai_compatible_auth_fn=None,
) -> None:
    normalize_proxy_environment_fn()
    settings = load_runtime_settings_fn(allow_config_token=allow_config_token)
    if not settings["api_key"]:
        raise RuntimeError(missing_api_key_message_fn(settings))

    try:
        validate_openai_compatible_auth_fn(
            api_key=settings["api_key"],
            base_url=settings["base_url"] or DEFAULT_CONFIG["backend_url"],
            timeout_seconds=timeout_seconds,
        )
    except (httpx.HTTPError, RuntimeError) as exc:
        raise auth_error_cls(str(exc)) from exc


def inspect_runtime_readiness_impl(
    *,
    timeout_seconds: float = 10.0,
    allow_config_token: bool = False,
    repo_env_file_present: bool = False,
    normalize_proxy_environment_fn=normalize_proxy_environment,
    load_runtime_settings_fn=load_runtime_settings,
    load_role_runtime_settings_fn=load_role_runtime_settings,
    effective_provider_label_fn=effective_provider_label,
    redact_setting_fn=redact_setting,
    missing_api_key_message_fn=missing_api_key_message,
    validate_openai_compatible_auth_fn=None,
) -> dict:
    normalize_proxy_environment_fn()
    main_settings = load_runtime_settings_fn(allow_config_token=allow_config_token)
    fundamentals_settings = load_role_runtime_settings_fn(
        "fundamentals",
        allow_config_token=allow_config_token,
    )

    report = {
        "main_llm": {
            "configured_provider": main_settings.get("configured_provider_name"),
            "effective_provider": effective_provider_label_fn(
                main_settings.get("base_url"),
                main_settings.get("configured_provider_name"),
            ),
            "base_url": main_settings.get("base_url"),
            "model": main_settings.get("model"),
            "allow_config_token": allow_config_token,
            "api_key_present": bool(main_settings.get("api_key")),
            "api_key_redacted": redact_setting_fn(main_settings.get("api_key")),
            "status": "unknown",
            "error": None,
        },
        "fundamentals_llm": {
            "override_active": bool(fundamentals_settings.get("override_active")),
            "effective_provider": effective_provider_label_fn(
                fundamentals_settings.get("base_url"),
                fundamentals_settings.get("configured_provider_name"),
            ),
            "base_url": fundamentals_settings.get("base_url"),
            "model": fundamentals_settings.get("model"),
            "allow_config_token": allow_config_token,
            "api_key_present": bool(fundamentals_settings.get("api_key")),
            "api_key_redacted": redact_setting_fn(fundamentals_settings.get("api_key")),
            "status": "disabled",
            "error": None,
        },
        "market_data": {
            "alpha_vantage_api_key_present": bool(os.getenv("ALPHA_VANTAGE_API_KEY")),
            "sec_api_user_agent_present": bool(os.getenv("SEC_API_USER_AGENT")),
            "preferred_market_vendor": (
                "alpha_vantage"
                if os.getenv("ALPHA_VANTAGE_API_KEY")
                else "yfinance,alpha_vantage"
            ),
        },
        "security": {
            "repo_env_file_present": repo_env_file_present,
        },
        "recommendations": [],
    }

    if main_settings.get("api_key"):
        try:
            validate_openai_compatible_auth_fn(
                api_key=main_settings["api_key"],
                base_url=main_settings["base_url"] or DEFAULT_CONFIG["backend_url"],
                timeout_seconds=timeout_seconds,
            )
            report["main_llm"]["status"] = "ok"
        except Exception as exc:
            report["main_llm"]["status"] = "error"
            report["main_llm"]["error"] = str(exc)
    else:
        report["main_llm"]["status"] = "missing"
        report["main_llm"]["error"] = missing_api_key_message_fn(main_settings)

    if fundamentals_settings.get("override_active"):
        if fundamentals_settings.get("api_key"):
            try:
                validate_openai_compatible_auth_fn(
                    api_key=fundamentals_settings["api_key"],
                    base_url=fundamentals_settings["base_url"]
                    or DEFAULT_CONFIG["backend_url"],
                    timeout_seconds=timeout_seconds,
                )
                report["fundamentals_llm"]["status"] = "ok"
            except Exception as exc:
                report["fundamentals_llm"]["status"] = "error"
                report["fundamentals_llm"]["error"] = str(exc)
        else:
            report["fundamentals_llm"]["status"] = "missing"
            report["fundamentals_llm"]["error"] = missing_api_key_message_fn(
                fundamentals_settings
            )

    if report["main_llm"]["status"] != "ok":
        report["recommendations"].append(
            "Fix the main LLM gateway first; full graph execution cannot complete reliably without it."
        )
    if report["fundamentals_llm"]["override_active"] and report["fundamentals_llm"]["status"] != "ok":
        report["recommendations"].append(
            "Fundamentals analyst override is configured but not healthy; either fix it or disable the override."
        )
    elif not report["fundamentals_llm"]["override_active"]:
        report["recommendations"].append(
            "Consider setting TRADINGAGENTS_FUNDAMENTALS_OPENAI_* to isolate fundamentals from the main gateway."
        )
    if not report["market_data"]["alpha_vantage_api_key_present"]:
        report["recommendations"].append(
            "Set ALPHA_VANTAGE_API_KEY to reduce dependence on yfinance and lower rate-limit risk."
        )
    if not report["market_data"]["sec_api_user_agent_present"]:
        report["recommendations"].append(
            "Set SEC_API_USER_AGENT to enable stable point-in-time EDGAR fundamentals snapshots."
        )
    if report["security"]["repo_env_file_present"]:
        report["recommendations"].append(
            "Repo-local .env contains active secrets; keep it out of version control and prefer a dedicated secret store when possible."
        )

    return report


def run_runtime_smoke_check_impl(
    *,
    ticker: str,
    trade_date: str,
    allow_config_token: bool = False,
    timeout_seconds: float = 15.0,
    normalize_proxy_environment_fn=normalize_proxy_environment,
    load_runtime_settings_fn=load_runtime_settings,
    load_role_runtime_settings_fn=load_role_runtime_settings,
    build_runtime_graph_config_fn=None,
    set_config_fn=None,
    probe_llm_completion_fn=probe_llm_completion,
    probe_snapshot_fn=probe_snapshot,
    get_market_snapshot_fn=None,
    get_combined_news_snapshot_fn=None,
    get_fundamentals_snapshot_bundle_fn=None,
) -> dict:
    normalize_proxy_environment_fn()
    main_settings = load_runtime_settings_fn(allow_config_token=allow_config_token)
    fundamentals_settings = load_role_runtime_settings_fn(
        "fundamentals",
        allow_config_token=allow_config_token,
    )

    config = build_runtime_graph_config_fn(
        historical_mode=False,
        fast_mode=False,
        require_api_key=False,
        llm_timeout_seconds=timeout_seconds,
        llm_max_retries=0,
        allow_config_token=allow_config_token,
    )
    set_config_fn(config)

    return {
        "ticker": ticker,
        "trade_date": trade_date,
        "main_llm_probe": probe_llm_completion_fn(
            main_settings, timeout_seconds=timeout_seconds
        ),
        "fundamentals_llm_probe": (
            probe_llm_completion_fn(fundamentals_settings, timeout_seconds=timeout_seconds)
            if fundamentals_settings.get("override_active")
            else {"status": "disabled", "duration_seconds": 0.0, "error": None}
        ),
        "market_snapshot_probe": probe_snapshot_fn(
            get_market_snapshot_fn,
            {"symbol": ticker, "curr_date": trade_date, "look_back_days": 90},
        ),
        "news_snapshot_probe": probe_snapshot_fn(
            get_combined_news_snapshot_fn,
            {"ticker": ticker, "curr_date": trade_date, "look_back_days": 7, "limit": 8},
        ),
        "fundamentals_snapshot_probe": probe_snapshot_fn(
            get_fundamentals_snapshot_bundle_fn,
            {"ticker": ticker, "curr_date": trade_date},
        ),
    }
