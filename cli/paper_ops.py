from __future__ import annotations

import copy
import csv
import datetime as dt
import hashlib
import json
import os
from collections import Counter
from functools import lru_cache
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import threading
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from zoneinfo import ZoneInfo

import pandas as pd

from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.llm_clients.openai_client import validate_openai_compatible_auth
from tradingagents.dataflows.config import set_config
from tradingagents.dataflows.utils import is_historical_market_date
from tradingagents.agents.utils.snapshot_tools import (
    get_combined_news_snapshot,
    get_fundamentals_snapshot_bundle,
    get_market_snapshot,
)
from tradingagents.platform import (
    AllocationPlanBundle,
    build_learning_bootstrap_summary as _platform_build_learning_bootstrap_summary,
    build_allocation_plan as _platform_build_allocation_plan,
    build_live_gateway_registry as _platform_build_live_gateway_registry,
    build_paper_batch_summary as _platform_build_paper_batch_summary,
    build_paper_gateway_registry as _platform_build_paper_gateway_registry,
    build_risk_plan as _platform_build_risk_plan,
    build_runtime_contract_payload as _platform_build_runtime_contract_payload,
    build_signal_enrichment_bundle as _platform_build_signal_enrichment_bundle,
    build_shadow_gateway_registry as _platform_build_shadow_gateway_registry,
    CurrentDateRuntimeBundle,
    CurrentDateSignalPlanBundle,
    execute_live_smoke_flow as _platform_execute_live_smoke_flow,
    GatewayCapabilityRegistry,
    GatewaySpec,
    LearningBootstrapAggregationState,
    LiveExecutionBundle,
    PaperBatchAggregationState,
    PaperRuntimeBundle,
    record_learning_bootstrap_run as _platform_record_learning_bootstrap_run,
    record_paper_batch_result as _platform_record_paper_batch_result,
    RiskPlanBundle,
    SignalEnrichmentBundle,
    StrategyLifecycleRecorder,
    get_runtime_mode_spec,
    summarize_gateway_registries,
    summarize_lifecycle_traces,
)
from tradingagents.platform.runtime_env import (
    build_runtime_env_template as _platform_build_runtime_env_template,
    build_runtime_graph_config_impl as _platform_build_runtime_graph_config_impl,
    build_runtime_toml_template as _platform_build_runtime_toml_template,
    effective_provider_label as _platform_effective_provider_label,
    inspect_runtime_readiness_impl as _platform_inspect_runtime_readiness_impl,
    missing_api_key_message as _platform_missing_api_key_message,
    normalize_proxy_environment as _platform_normalize_proxy_environment,
    probe_llm_completion as _platform_probe_llm_completion,
    probe_snapshot as _platform_probe_snapshot,
    run_runtime_smoke_check_impl as _platform_run_runtime_smoke_check_impl,
    validate_runtime_gateway_auth_impl as _platform_validate_runtime_gateway_auth_impl,
)
from tradingagents.reporting.evaluation_payloads import (
    build_auto_optimizer_report_payload,
    build_learning_bootstrap_batches_summary,
    build_learning_comparison_report_payload,
    build_learning_promotion_gate_result,
    build_learning_promotion_gate_window_result,
    build_optimizer_window_payload,
)
from tradingagents.runtime_settings import (
    load_role_runtime_settings,
    load_runtime_settings,
    redact_setting,
)
from tradingagents.live.approval import resolve_approval_status


def parse_ticker_list(raw: str) -> list[str]:
    tickers = [item.strip().upper() for item in raw.split(",") if item.strip()]
    if not tickers:
        raise ValueError("At least one ticker is required.")
    return tickers


def load_ticker_list_from_file(path: str | Path) -> list[str]:
    path_obj = Path(path)
    if not path_obj.exists():
        raise FileNotFoundError(f"Ticker file does not exist: {path_obj}")
    values: list[str] = []
    for line in path_obj.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        for item in stripped.split(","):
            ticker = item.strip().upper()
            if ticker:
                values.append(ticker)
    deduped = list(dict.fromkeys(values))
    if not deduped:
        raise ValueError(f"No tickers were found in file: {path_obj}")
    return deduped


def resolve_ticker_inputs(
    raw_tickers: str | None = None,
    tickers_file: str | Path | None = None,
) -> list[str]:
    values: list[str] = []
    if raw_tickers and str(raw_tickers).strip():
        values.extend(parse_ticker_list(str(raw_tickers)))
    if tickers_file:
        values.extend(load_ticker_list_from_file(tickers_file))
    deduped = list(dict.fromkeys(values))
    if not deduped:
        raise ValueError("Provide tickers via --tickers and/or --tickers-file.")
    return deduped


def parse_analyst_list(raw: str) -> list[str]:
    analysts = [item.strip().lower() for item in raw.split(",") if item.strip()]
    if not analysts:
        raise ValueError("At least one analyst is required.")
    return analysts


def parse_int_list(raw: str) -> list[int]:
    values = [int(item.strip()) for item in raw.split(",") if item.strip()]
    if not values:
        raise ValueError("At least one integer value is required.")
    return values


def _default_allocator_kwargs(*, ticker_count: int) -> dict[str, float | int]:
    return {
        "max_positions": min(max(1, ticker_count), 10),
        "max_position_weight": 0.15,
        "total_long_exposure": 1.0,
        "min_confidence": 0.55,
        "min_rebalance_weight_delta": 0.01,
        "enable_inverse_etf_hedge": True,
        "inverse_hedge_ticker": "SH",
        "max_inverse_hedge_weight": 0.12,
    }


def _graph_mode_label(fast_mode) -> str:
    normalized = _normalize_fast_mode(fast_mode)
    return "full" if normalized is False else normalized


def _live_shadow_current_date_graph_overrides(trade_date: str) -> dict[str, object]:
    return {
        # Use the deterministic current-date investment aggregator, which can now
        # emit BUY/SELL/HOLD, but do not let a trader HOLD immediately short-circuit
        # the final PM synthesis.
        "enable_current_date_investment_short_circuit": True,
        "enable_current_date_risk_short_circuit": False,
    }


def _load_strategy_profile(strategy_profile_path: str | Path):
    from tradingagents.optimizer import StrategyProfile

    resolved_path = _resolve_repo_path(strategy_profile_path)
    if not resolved_path.exists():
        raise FileNotFoundError(f"Strategy profile path does not exist: {resolved_path}")
    return StrategyProfile.read_json(resolved_path), resolved_path


def _infer_learning_action_scope_from_profile(profile) -> str:
    if profile is None:
        return "all"
    total_long_exposure = float(getattr(profile, "total_long_exposure", 0.0) or 0.0)
    total_short_exposure = float(getattr(profile, "total_short_exposure", 0.0) or 0.0)
    if total_long_exposure > 0.0 and total_short_exposure <= 0.0:
        return "long_only"
    if total_short_exposure > 0.0 and total_long_exposure <= 0.0:
        return "short_only"
    return "all"


def _resolve_learning_action_scope(*, ops_env: dict[str, str] | None = None) -> str:
    configured_path = str(
        ((ops_env or {}).get("TRADINGAGENTS_STRATEGY_PROFILE_PATH"))
        or os.getenv("TRADINGAGENTS_STRATEGY_PROFILE_PATH", "").strip()
    ).strip()
    if not configured_path:
        return "all"
    try:
        profile, _ = _load_strategy_profile(configured_path)
    except Exception:
        return "all"
    return _infer_learning_action_scope_from_profile(profile)


def _resolve_strategy_runtime(
    *,
    tickers: list[str],
    selected_analysts: list[str],
    fast_mode,
    strategy_profile=None,
    strategy_profile_path: str | Path | None = None,
) -> dict[str, object]:
    from tradingagents.portfolio import AllocationConfig

    profile = strategy_profile
    resolved_path: Path | None = None

    if profile is None:
        configured_path = (
            strategy_profile_path
            or os.getenv("TRADINGAGENTS_STRATEGY_PROFILE_PATH", "").strip()
        )
        if configured_path:
            profile, resolved_path = _load_strategy_profile(configured_path)

    effective_selected_analysts = (
        list(profile.selected_analysts) if profile is not None else list(selected_analysts)
    )
    effective_fast_mode = profile.fast_mode if profile is not None else _normalize_fast_mode(fast_mode)
    graph_mode = profile.graph_mode if profile is not None else _graph_mode_label(fast_mode)

    allocator_kwargs = _default_allocator_kwargs(ticker_count=len(tickers))
    if profile is not None:
        allocator_kwargs |= profile.allocator_kwargs()
    allocator_kwargs["max_positions"] = min(
        max(1, int(allocator_kwargs["max_positions"])),
        max(1, len(tickers)),
    )

    return {
        "profile": profile,
        "profile_path": None if resolved_path is None else str(resolved_path),
        "selected_analysts": effective_selected_analysts,
        "fast_mode": effective_fast_mode,
        "graph_mode": graph_mode,
        "allocator_config": AllocationConfig(**allocator_kwargs),
        "adaptive_universe": bool(getattr(profile, "adaptive_universe", False)) if profile is not None else False,
        "adaptive_universe_target_size": (
            int(getattr(profile, "adaptive_universe_target_size", 6))
            if profile is not None
            else None
        ),
        "adaptive_universe_file": (
            str(getattr(profile, "adaptive_universe_file", "") or "")
            if profile is not None
            else ""
        ),
    }


def normalize_proxy_environment() -> None:
    _platform_normalize_proxy_environment()


class RuntimeGatewayAuthError(RuntimeError):
    """Raised when the configured OpenAI-compatible gateway rejects auth."""


def _repo_root() -> Path:
    return Path(DEFAULT_CONFIG["project_dir"]).resolve().parent


def _resolve_repo_path(path: str | Path) -> Path:
    path_obj = Path(path)
    if path_obj.is_absolute():
        return path_obj
    return (_repo_root() / path_obj).resolve()


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _default_adaptive_universe_file() -> Path:
    return _repo_root() / "assets" / "bootstrap_universe_us_largecap.txt"


def _default_adaptive_universe_preferred_file() -> Path:
    return _repo_root() / "assets" / "adaptive_preferred_external_candidates.txt"


def _default_adaptive_universe_excluded_file() -> Path:
    return _repo_root() / "assets" / "adaptive_excluded_external_candidates.txt"


def _resolve_adaptive_universe_enabled(value: bool | None) -> bool:
    if value is not None:
        return bool(value)
    return _env_flag("TRADINGAGENTS_ADAPTIVE_UNIVERSE", default=False)


def _load_adaptive_universe_preferred_tickers(
    path: str | Path | None = None,
) -> set[str]:
    candidate = path or os.getenv("TRADINGAGENTS_ADAPTIVE_UNIVERSE_PREFERRED_FILE", "").strip()
    if not candidate and not _env_flag("TRADINGAGENTS_ADAPTIVE_UNIVERSE_PREFERRED_ENABLED", default=False):
        return set()
    preferred_path = (
        _resolve_repo_path(candidate)
        if candidate
        else _default_adaptive_universe_preferred_file()
    )
    if not preferred_path.exists():
        return set()
    try:
        return {
            ticker
            for ticker in load_ticker_list_from_file(preferred_path)
            if str(ticker).strip()
        }
    except Exception:
        return set()


def _load_adaptive_universe_excluded_tickers(
    path: str | Path | None = None,
) -> set[str]:
    candidate = path or os.getenv("TRADINGAGENTS_ADAPTIVE_UNIVERSE_EXCLUDED_FILE", "").strip()
    excluded_path = (
        _resolve_repo_path(candidate)
        if candidate
        else _default_adaptive_universe_excluded_file()
    )
    if not excluded_path.exists():
        return set()
    try:
        return {
            ticker
            for ticker in load_ticker_list_from_file(excluded_path)
            if str(ticker).strip()
        }
    except Exception:
        return set()


def _resolve_adaptive_universe_file(path: str | Path | None) -> Path | None:
    candidate = path or os.getenv("TRADINGAGENTS_ADAPTIVE_UNIVERSE_FILE", "").strip()
    if candidate:
        return _resolve_repo_path(candidate)
    default_path = _default_adaptive_universe_file()
    return default_path if default_path.exists() else None


def _resolve_adaptive_universe_target_size(
    value: int | None,
    *,
    base_count: int,
) -> int:
    if value is None:
        raw_value = os.getenv("TRADINGAGENTS_ADAPTIVE_UNIVERSE_TARGET_SIZE", "").strip()
        value = int(raw_value) if raw_value else max(12, base_count)
    return max(int(value), max(1, int(base_count)))


class _GraphFactoryCallable:
    def __init__(
        self,
        *,
        historical_mode: bool,
        fast_mode,
        selected_analysts: list[str] | None,
        config_overrides: dict | None,
    ) -> None:
        self.historical_mode = historical_mode
        self.fast_mode = fast_mode
        self.selected_analysts = list(selected_analysts or ["market", "social", "news", "fundamentals"])
        self.config_overrides = dict(config_overrides or {})
        self._graph_cache = threading.local()

    def __call__(self):
        from tradingagents.graph.trading_graph import TradingAgentsGraph

        cached_graph = getattr(self._graph_cache, "graph", None)
        if cached_graph is not None:
            return cached_graph

        graph_mode = (
            "direct"
            if self.fast_mode == "direct"
            else ("minimal" if self.fast_mode == "minimal" else ("compressed" if self.fast_mode else "full"))
        )
        graph = TradingAgentsGraph(
            selected_analysts=self.selected_analysts,
            debug=False,
            config=build_runtime_graph_config(
                historical_mode=self.historical_mode,
                fast_mode=bool(self.fast_mode),
                require_api_key=True,
                llm_timeout_seconds=None,
                llm_max_retries=0,
                allow_config_token=bool(os.getenv("TRADINGAGENTS_ALLOW_CONFIG_TOKEN")),
                config_overrides=self.config_overrides,
            )
            | {"graph_execution_mode": graph_mode},
        )
        self._graph_cache.graph = graph
        return graph

    def __getstate__(self):
        return {
            "historical_mode": self.historical_mode,
            "fast_mode": self.fast_mode,
            "selected_analysts": self.selected_analysts,
            "config_overrides": self.config_overrides,
        }

    def __setstate__(self, state):
        self.historical_mode = state["historical_mode"]
        self.fast_mode = state["fast_mode"]
        self.selected_analysts = list(state["selected_analysts"])
        self.config_overrides = dict(state["config_overrides"])
        self._graph_cache = threading.local()


def _missing_api_key_message(settings: dict) -> str:
    return _platform_missing_api_key_message(settings)


def _effective_provider_label(base_url: str | None, configured_provider_name: str | None) -> str:
    return _platform_effective_provider_label(base_url, configured_provider_name)


def validate_runtime_gateway_auth(
    *,
    timeout_seconds: float = 15.0,
    allow_config_token: bool = False,
) -> None:
    _platform_validate_runtime_gateway_auth_impl(
        timeout_seconds=timeout_seconds,
        allow_config_token=allow_config_token,
        auth_error_cls=RuntimeGatewayAuthError,
        normalize_proxy_environment_fn=normalize_proxy_environment,
        load_runtime_settings_fn=load_runtime_settings,
        missing_api_key_message_fn=_missing_api_key_message,
        validate_openai_compatible_auth_fn=validate_openai_compatible_auth,
    )


def inspect_runtime_readiness(
    *,
    timeout_seconds: float = 10.0,
    allow_config_token: bool = False,
) -> dict:
    return _platform_inspect_runtime_readiness_impl(
        timeout_seconds=timeout_seconds,
        allow_config_token=allow_config_token,
        repo_env_file_present=(_repo_root() / ".env").exists(),
        normalize_proxy_environment_fn=normalize_proxy_environment,
        load_runtime_settings_fn=load_runtime_settings,
        load_role_runtime_settings_fn=load_role_runtime_settings,
        effective_provider_label_fn=_effective_provider_label,
        redact_setting_fn=redact_setting,
        missing_api_key_message_fn=_missing_api_key_message,
        validate_openai_compatible_auth_fn=validate_openai_compatible_auth,
    )


def build_runtime_env_template() -> str:
    return _platform_build_runtime_env_template()


def build_runtime_toml_template() -> str:
    return _platform_build_runtime_toml_template()


def _probe_llm_completion(settings: dict, *, timeout_seconds: float) -> dict:
    return _platform_probe_llm_completion(settings, timeout_seconds=timeout_seconds)


def _probe_snapshot(func, payload: dict) -> dict:
    return _platform_probe_snapshot(func, payload)


def run_runtime_smoke_check(
    *,
    ticker: str,
    trade_date: str,
    allow_config_token: bool = False,
    timeout_seconds: float = 15.0,
) -> dict:
    return _platform_run_runtime_smoke_check_impl(
        ticker=ticker,
        trade_date=trade_date,
        allow_config_token=allow_config_token,
        timeout_seconds=timeout_seconds,
        normalize_proxy_environment_fn=normalize_proxy_environment,
        load_runtime_settings_fn=load_runtime_settings,
        load_role_runtime_settings_fn=load_role_runtime_settings,
        build_runtime_graph_config_fn=build_runtime_graph_config,
        set_config_fn=set_config,
        probe_llm_completion_fn=_probe_llm_completion,
        probe_snapshot_fn=_probe_snapshot,
        get_market_snapshot_fn=get_market_snapshot,
        get_combined_news_snapshot_fn=get_combined_news_snapshot,
        get_fundamentals_snapshot_bundle_fn=get_fundamentals_snapshot_bundle,
    )


def build_runtime_graph_config(
    *,
    historical_mode: bool = False,
    fast_mode: bool = False,
    require_api_key: bool = True,
    llm_timeout_seconds: float | None = 45,
    llm_max_retries: int | None = 1,
    allow_config_token: bool = False,
    config_overrides: dict | None = None,
) -> dict:
    config = _platform_build_runtime_graph_config_impl(
        historical_mode=historical_mode,
        fast_mode=fast_mode,
        require_api_key=require_api_key,
        llm_timeout_seconds=llm_timeout_seconds,
        llm_max_retries=llm_max_retries,
        allow_config_token=allow_config_token,
        config_overrides=None,
        normalize_proxy_environment_fn=normalize_proxy_environment,
        load_runtime_settings_fn=load_runtime_settings,
        missing_api_key_message_fn=_missing_api_key_message,
    )
    if fast_mode:
        config["max_debate_rounds"] = 0
        config["max_risk_discuss_rounds"] = 0
    if config_overrides:
        config |= dict(config_overrides)
    return config


def _learning_artifact_paths(
    *,
    experience_db_path: str | Path | None = None,
    meta_model_path: str | Path | None = None,
) -> dict[str, str]:
    from tradingagents.learning import (
        default_challenger_meta_model_path,
        default_experience_db_path,
        default_meta_model_path,
    )

    ops_env_path = Path(os.getenv("OPS_ENV_PATH", str(_repo_root() / "scripts" / "ops_daily.env")))
    ops_env = _read_env_assignments(ops_env_path)
    configured_experience_path = (
        experience_db_path
        or ops_env.get("TRADINGAGENTS_EXPERIENCE_DB_PATH", "").strip()
        or os.getenv("TRADINGAGENTS_EXPERIENCE_DB_PATH", "").strip()
        or default_experience_db_path()
    )
    configured_model_path = (
        meta_model_path
        or ops_env.get("TRADINGAGENTS_META_MODEL_PATH", "").strip()
        or os.getenv("TRADINGAGENTS_META_MODEL_PATH", "").strip()
        or default_meta_model_path()
    )
    configured_challenger_path = (
        ops_env.get("TRADINGAGENTS_CHALLENGER_META_MODEL_PATH", "").strip()
        or os.getenv("TRADINGAGENTS_CHALLENGER_META_MODEL_PATH", "").strip()
        or default_challenger_meta_model_path()
    )
    return {
        "experience_db_path": str(_resolve_repo_path(configured_experience_path)),
        "meta_model_path": str(_resolve_repo_path(configured_model_path)),
        "challenger_meta_model_path": str(_resolve_repo_path(configured_challenger_path)),
    }


def _make_learning_historical_provider():
    from tradingagents.dataflows import HistoricalDataProvider

    return HistoricalDataProvider(
        config=build_runtime_graph_config(
            historical_mode=True,
            fast_mode=True,
            require_api_key=False,
        )
    )


_MAINLINE_PROMOTION_GATE_DEFAULTS = {
    "min_aggregate_after_cost_excess_return": 0.0,
    "min_aggregate_stressed_after_cost_excess_return": 0.0,
    "max_aggregate_avg_daily_turnover_ratio": 0.25,
    "min_aggregate_days_with_executions": 12.0,
    "min_aggregate_avg_gross_exposure_ratio": 0.10,
    "max_aggregate_false_breakout_rate": 0.35,
}


def get_mainline_promotion_gate_defaults() -> dict[str, float]:
    return dict(_MAINLINE_PROMOTION_GATE_DEFAULTS)


@dataclass(frozen=True)
class LearningPromotionGateConfig:
    tickers: list[str]
    selected_analysts: list[str]
    start_date: str
    end_date: str
    starting_cash: float = 100000.0
    fast_mode: bool = True
    per_ticker_timeout_seconds: int = 180
    signal_max_concurrency: int | None = 4
    pipeline_prefetch_workers: int | None = 4
    strategy_profile_path: str | Path | None = None
    output_dir: str | Path | None = None
    batch_days: int | None = None
    max_batches: int | None = None
    minimum_pass_windows: int = 1
    min_aggregate_after_cost_excess_return: float | None = None
    min_aggregate_stressed_after_cost_excess_return: float | None = None
    max_aggregate_avg_daily_turnover_ratio: float | None = None
    min_aggregate_days_with_executions: float | None = None
    min_aggregate_avg_gross_exposure_ratio: float | None = None
    max_aggregate_false_breakout_rate: float | None = None
    required_regime_keys: tuple[str, ...] = ()


def _default_learning_promotion_gate_output_dir(
    *,
    start_date: str,
    end_date: str,
) -> Path:
    timestamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return (
        _repo_root()
        / "results"
        / "learning"
        / "promotion_gates"
        / f"{start_date.replace('-', '')}_{end_date.replace('-', '')}_{timestamp}"
    ).resolve()


def _build_learning_promotion_gate_payload(
    *,
    config: LearningPromotionGateConfig,
    artifact_paths: dict[str, str],
    baseline_model_path: str | Path | None = None,
    candidate_model_path: str | Path | None = None,
) -> dict[str, object]:
    return {
        "tickers": list(config.tickers),
        "selected_analysts": list(config.selected_analysts),
        "start_date": config.start_date,
        "end_date": config.end_date,
        "starting_cash": config.starting_cash,
        "fast_mode": bool(config.fast_mode),
        "per_ticker_timeout_seconds": int(config.per_ticker_timeout_seconds),
        "signal_max_concurrency": config.signal_max_concurrency,
        "pipeline_prefetch_workers": config.pipeline_prefetch_workers,
        "strategy_profile_path": (
            None
            if config.strategy_profile_path is None
            else str(_resolve_repo_path(config.strategy_profile_path))
        ),
        "output_dir": str(
            _resolve_repo_path(config.output_dir)
            if config.output_dir is not None
            else _default_learning_promotion_gate_output_dir(
                start_date=config.start_date,
                end_date=config.end_date,
            )
        ),
        "batch_days": config.batch_days,
        "max_batches": config.max_batches,
        "minimum_pass_windows": config.minimum_pass_windows,
        "min_aggregate_after_cost_excess_return": config.min_aggregate_after_cost_excess_return,
        "min_aggregate_stressed_after_cost_excess_return": config.min_aggregate_stressed_after_cost_excess_return,
        "max_aggregate_avg_daily_turnover_ratio": config.max_aggregate_avg_daily_turnover_ratio,
        "min_aggregate_days_with_executions": config.min_aggregate_days_with_executions,
        "min_aggregate_avg_gross_exposure_ratio": config.min_aggregate_avg_gross_exposure_ratio,
        "max_aggregate_false_breakout_rate": config.max_aggregate_false_breakout_rate,
        "required_regime_keys": list(config.required_regime_keys),
        "experience_db_path": artifact_paths["experience_db_path"],
        "meta_model_path": artifact_paths["meta_model_path"],
        "challenger_meta_model_path": artifact_paths["challenger_meta_model_path"],
        "baseline_model_path": (
            None if baseline_model_path is None else str(_resolve_repo_path(baseline_model_path))
        ),
        "candidate_model_path": (
            None if candidate_model_path is None else str(_resolve_repo_path(candidate_model_path))
        ),
    }


def _build_learning_promotion_gate_windows(
    config: LearningPromotionGateConfig,
) -> list[dict[str, object]]:
    if config.batch_days is None:
        return [
            {
                "window_index": 1,
                "start_date": config.start_date,
                "end_date": config.end_date,
            }
        ]

    windows = build_bootstrap_date_segments(
        start_date=config.start_date,
        end_date=config.end_date,
        batch_days=int(config.batch_days),
    )
    if config.max_batches is not None:
        windows = windows[: max(0, int(config.max_batches))]
    return [
        {
            "window_index": index,
            "start_date": str(window["start_date"]),
            "end_date": str(window["end_date"]),
        }
        for index, window in enumerate(windows, start=1)
    ]


def _summarize_learning_promotion_gate_windows(
    window_results: list[dict[str, object]],
    *,
    minimum_pass_windows: int,
    min_aggregate_after_cost_excess_return: float | None = None,
    min_aggregate_stressed_after_cost_excess_return: float | None = None,
    max_aggregate_avg_daily_turnover_ratio: float | None = None,
    min_aggregate_days_with_executions: float | None = None,
    min_aggregate_avg_gross_exposure_ratio: float | None = None,
    max_aggregate_false_breakout_rate: float | None = None,
    required_regime_keys: tuple[str, ...] = (),
) -> dict[str, object]:
    required_pass_windows = max(1, int(minimum_pass_windows))
    pass_count = 0
    degrade_count = 0
    mixed_count = 0
    inconclusive_count = 0
    error_count = 0
    current_pass_streak = 0
    longest_pass_streak = 0

    for item in window_results:
        verdict = str(((item.get("comparison") or {}).get("verdict")) or "")
        if item.get("status") == "error":
            error_count += 1
            inconclusive_count += 1
            current_pass_streak = 0
        elif verdict == "candidate_improves_sample_out":
            pass_count += 1
            current_pass_streak += 1
            longest_pass_streak = max(longest_pass_streak, current_pass_streak)
        elif verdict == "candidate_degrades_sample_out":
            degrade_count += 1
            current_pass_streak = 0
        elif verdict:
            if verdict.startswith("inconclusive_"):
                inconclusive_count += 1
            else:
                mixed_count += 1
            current_pass_streak = 0
        else:
            inconclusive_count += 1
            current_pass_streak = 0

    aggregate_candidate_weight = 0
    weighted_after_cost_excess_return = 0.0
    after_cost_excess_return_count = 0
    weighted_stressed_after_cost_excess_return = 0.0
    stressed_after_cost_excess_return_count = 0
    weighted_avg_daily_turnover_ratio = 0.0
    avg_daily_turnover_ratio_count = 0
    weighted_days_with_executions = 0.0
    days_with_executions_count = 0
    weighted_avg_gross_exposure_ratio = 0.0
    avg_gross_exposure_ratio_count = 0
    weighted_false_breakout_rate = 0.0
    false_breakout_rate_count = 0
    observed_regime_keys: set[str] = set()

    for item in window_results:
        candidate_summary = dict(item.get("candidate_summary", {}) or {})
        if not candidate_summary:
            continue

        weight = max(int(candidate_summary.get("completed_count", 0) or 0), 1)
        performance = dict(
            candidate_summary.get(
                "after_cost_performance",
                candidate_summary.get("performance", {}),
            )
            or {}
        )
        if performance.get("excess_total_return") is not None:
            weighted_after_cost_excess_return += (
                float(performance.get("excess_total_return", 0.0) or 0.0) * weight
            )
            after_cost_excess_return_count += weight

        stressed_performance = dict(
            ((candidate_summary.get("cost_stress_summary") or {}).get("performance", {}))
            or {}
        )
        if stressed_performance.get("excess_total_return") is not None:
            weighted_stressed_after_cost_excess_return += (
                float(stressed_performance.get("excess_total_return", 0.0) or 0.0) * weight
            )
            stressed_after_cost_excess_return_count += weight

        turnover_summary = dict(candidate_summary.get("turnover_summary", {}) or {})
        if turnover_summary.get("avg_daily_turnover_ratio") is not None:
            weighted_avg_daily_turnover_ratio += (
                float(turnover_summary.get("avg_daily_turnover_ratio", 0.0) or 0.0) * weight
            )
            avg_daily_turnover_ratio_count += weight

        trade_activity = dict(candidate_summary.get("trade_activity", {}) or {})
        if trade_activity.get("days_with_executions") is not None:
            weighted_days_with_executions += (
                float(trade_activity.get("days_with_executions", 0.0) or 0.0) * weight
            )
            days_with_executions_count += weight
        if trade_activity.get("avg_gross_exposure_ratio") is not None:
            weighted_avg_gross_exposure_ratio += (
                float(trade_activity.get("avg_gross_exposure_ratio", 0.0) or 0.0) * weight
            )
            avg_gross_exposure_ratio_count += weight

        learning_runtime = dict(candidate_summary.get("learning_runtime", {}) or {})
        learning_refresh = dict(learning_runtime.get("refresh", {}) or {})
        recent_online_metrics = dict(learning_refresh.get("recent_online_metrics", {}) or {})
        if not recent_online_metrics:
            recent_online_metrics = dict(
                (((learning_refresh.get("status") or {}).get("online_metrics") or {}).get("recent_30d") or {})
            )
        if recent_online_metrics.get("false_breakout_rate") is not None:
            weighted_false_breakout_rate += (
                float(recent_online_metrics.get("false_breakout_rate", 0.0) or 0.0) * weight
            )
            false_breakout_rate_count += weight

        aggregate_candidate_weight += weight
        regime_key = str(
            ((item.get("market_regime") or {}).get("regime_key")) or ""
        ).strip().lower()
        if regime_key and regime_key != "unknown":
            observed_regime_keys.add(regime_key)

    aggregate_metrics = {
        "candidate_window_weight": aggregate_candidate_weight,
        "weighted_avg_after_cost_excess_return": (
            None
            if after_cost_excess_return_count <= 0
            else round(
                weighted_after_cost_excess_return / after_cost_excess_return_count,
                6,
            )
        ),
        "weighted_avg_stressed_after_cost_excess_return": (
            None
            if stressed_after_cost_excess_return_count <= 0
            else round(
                weighted_stressed_after_cost_excess_return
                / stressed_after_cost_excess_return_count,
                6,
            )
        ),
        "weighted_avg_daily_turnover_ratio": (
            None
            if avg_daily_turnover_ratio_count <= 0
            else round(
                weighted_avg_daily_turnover_ratio / avg_daily_turnover_ratio_count,
                6,
            )
        ),
        "weighted_avg_days_with_executions": (
            None
            if days_with_executions_count <= 0
            else round(
                weighted_days_with_executions / days_with_executions_count,
                6,
            )
        ),
        "weighted_avg_gross_exposure_ratio": (
            None
            if avg_gross_exposure_ratio_count <= 0
            else round(
                weighted_avg_gross_exposure_ratio / avg_gross_exposure_ratio_count,
                6,
            )
        ),
        "weighted_avg_false_breakout_rate": (
            None
            if false_breakout_rate_count <= 0
            else round(
                weighted_false_breakout_rate / false_breakout_rate_count,
                6,
            )
        ),
        "observed_regime_keys": sorted(observed_regime_keys),
    }

    window_count = len(window_results)
    blockers: list[str] = []
    if window_count == 0:
        blockers.append("sample_out_gate::no_windows")
    if longest_pass_streak < required_pass_windows:
        blockers.append(
            f"sample_out_gate::pass_streak_{longest_pass_streak}_of_{required_pass_windows}"
        )
    if degrade_count:
        blockers.append(f"sample_out_gate::degrade_windows={degrade_count}")
    if mixed_count:
        blockers.append(f"sample_out_gate::mixed_windows={mixed_count}")
    if inconclusive_count:
        blockers.append(f"sample_out_gate::inconclusive_windows={inconclusive_count}")
    if error_count:
        blockers.append(f"sample_out_gate::error_windows={error_count}")
    if min_aggregate_after_cost_excess_return is not None:
        observed_after_cost = aggregate_metrics["weighted_avg_after_cost_excess_return"]
        if (
            observed_after_cost is None
            or float(observed_after_cost) < float(min_aggregate_after_cost_excess_return)
        ):
            blockers.append(
                "sample_out_gate::aggregate_after_cost_excess_return"
                f"<{float(min_aggregate_after_cost_excess_return)}"
            )
    if min_aggregate_stressed_after_cost_excess_return is not None:
        observed_stressed = aggregate_metrics[
            "weighted_avg_stressed_after_cost_excess_return"
        ]
        if (
            observed_stressed is None
            or float(observed_stressed)
            < float(min_aggregate_stressed_after_cost_excess_return)
        ):
            blockers.append(
                "sample_out_gate::aggregate_stressed_after_cost_excess_return"
                f"<{float(min_aggregate_stressed_after_cost_excess_return)}"
            )
    if max_aggregate_avg_daily_turnover_ratio is not None:
        observed_turnover = aggregate_metrics["weighted_avg_daily_turnover_ratio"]
        if (
            observed_turnover is None
            or float(observed_turnover) > float(max_aggregate_avg_daily_turnover_ratio)
        ):
            blockers.append(
                "sample_out_gate::aggregate_avg_daily_turnover_ratio"
                f">{float(max_aggregate_avg_daily_turnover_ratio)}"
            )
    if min_aggregate_days_with_executions is not None:
        observed_execution_days = aggregate_metrics["weighted_avg_days_with_executions"]
        if (
            observed_execution_days is None
            or float(observed_execution_days) < float(min_aggregate_days_with_executions)
        ):
            blockers.append(
                "sample_out_gate::aggregate_days_with_executions"
                f"<{float(min_aggregate_days_with_executions)}"
            )
    if min_aggregate_avg_gross_exposure_ratio is not None:
        observed_exposure = aggregate_metrics["weighted_avg_gross_exposure_ratio"]
        if (
            observed_exposure is None
            or float(observed_exposure) < float(min_aggregate_avg_gross_exposure_ratio)
        ):
            blockers.append(
                "sample_out_gate::aggregate_avg_gross_exposure_ratio"
                f"<{float(min_aggregate_avg_gross_exposure_ratio)}"
            )
    if max_aggregate_false_breakout_rate is not None:
        observed_false_breakout_rate = aggregate_metrics["weighted_avg_false_breakout_rate"]
        if (
            observed_false_breakout_rate is None
            or float(observed_false_breakout_rate) > float(max_aggregate_false_breakout_rate)
        ):
            blockers.append(
                "sample_out_gate::aggregate_false_breakout_rate"
                f">{float(max_aggregate_false_breakout_rate)}"
            )
    normalized_required_regimes = tuple(
        sorted(
            {
                str(item).strip().lower()
                for item in (required_regime_keys or ())
                if str(item).strip()
            }
        )
    )
    missing_regime_keys = sorted(
        set(normalized_required_regimes) - observed_regime_keys
    )
    if missing_regime_keys:
        blockers.append(
            "sample_out_gate::missing_regimes=" + ",".join(missing_regime_keys)
        )

    passed = not blockers
    if passed:
        recommendation = (
            f"Candidate cleared {window_count} sample-out window(s) with a longest passing streak of "
            f"{longest_pass_streak}. Promotion can proceed."
        )
    elif missing_regime_keys:
        recommendation = (
            "Holdout windows do not yet cover the required market regimes. Expand the evaluation range before promotion."
        )
    elif any(item.startswith("sample_out_gate::aggregate_") for item in blockers):
        recommendation = (
            "Candidate may improve individual windows, but cumulative after-cost, stressed-return, trade-density, exposure, false-breakout, or turnover gates still fail."
        )
    elif degrade_count:
        recommendation = (
            "At least one holdout window degraded versus the current champion. Keep the challenger gated."
        )
    elif mixed_count or inconclusive_count:
        recommendation = (
            "Holdout evidence is mixed or incomplete. Require more clean windows before promotion."
        )
    else:
        recommendation = (
            f"Candidate needs {required_pass_windows} consecutive passing holdout windows; longest streak was "
            f"{longest_pass_streak}."
        )

    return {
        "window_count": window_count,
        "required_pass_windows": required_pass_windows,
        "pass_count": pass_count,
        "degrade_count": degrade_count,
        "mixed_count": mixed_count,
        "inconclusive_count": inconclusive_count,
        "error_count": error_count,
        "longest_pass_streak": longest_pass_streak,
        "aggregate_metrics": aggregate_metrics,
        "required_regime_keys": list(normalized_required_regimes),
        "missing_regime_keys": missing_regime_keys,
        "passed": passed,
        "status": "passed" if passed else ("error" if error_count else "blocked"),
        "blockers": blockers,
        "recommendation": recommendation,
    }


def _promotion_gate_window_market_regime(*, trade_date: str) -> dict[str, object]:
    try:
        from tradingagents.learning import infer_market_regime
    except Exception as exc:
        return {
            "regime_key": "unknown",
            "summary": f"market_regime=unknown error={exc}",
        }

    provider = _make_learning_historical_provider()
    try:
        return dict(infer_market_regime(provider=provider, trade_date=trade_date) or {})
    except Exception as exc:
        return {
            "regime_key": "unknown",
            "summary": f"market_regime=unknown error={exc}",
        }
    finally:
        close_provider = getattr(provider, "close", None)
        if callable(close_provider):
            close_provider()


def _evaluate_learning_promotion_gate(
    *,
    config: LearningPromotionGateConfig,
    artifact_paths: dict[str, str],
    baseline_model_path: str | Path | None,
    candidate_model_path: str | Path,
) -> dict[str, object]:
    config_payload = _build_learning_promotion_gate_payload(
        config=config,
        artifact_paths=artifact_paths,
        baseline_model_path=baseline_model_path,
        candidate_model_path=candidate_model_path,
    )
    gate_output_dir = Path(str(config_payload["output_dir"]))
    gate_output_dir.mkdir(parents=True, exist_ok=True)
    if baseline_model_path is None:
        payload = {
            "status": "ok",
            "config": config_payload,
            "summary": {
                "window_count": 0,
                "required_pass_windows": max(1, int(config.minimum_pass_windows)),
                "pass_count": 0,
                "degrade_count": 0,
                "mixed_count": 0,
                "inconclusive_count": 0,
                "error_count": 0,
                "longest_pass_streak": 0,
                "passed": None,
                "status": "skipped_no_existing_champion",
                "blockers": [],
                "recommendation": "No existing champion model was found, so the sample-out gate was skipped.",
            },
            "windows": [],
        }
        report_path = gate_output_dir / "learning_promotion_gate_report.json"
        report_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        return build_learning_promotion_gate_result(
            enabled=True,
            enforced=False,
            status="skipped_no_existing_champion",
            passed=None,
            blockers=[],
            comparison=None,
            summary=payload["summary"],
            window_results=[],
            report_path=report_path,
            output_dir=gate_output_dir,
            config_payload=config_payload,
        )

    windows = _build_learning_promotion_gate_windows(config)
    window_results: list[dict[str, object]] = []
    for window in windows:
        window_output_dir = gate_output_dir / (
            f"window_{int(window['window_index']):03d}_"
            f"{str(window['start_date']).replace('-', '')}_"
            f"{str(window['end_date']).replace('-', '')}"
        )
        try:
            result = run_learning_model_comparison(
                tickers=list(config.tickers),
                selected_analysts=list(config.selected_analysts),
                start_date=str(window["start_date"]),
                end_date=str(window["end_date"]),
                starting_cash=config.starting_cash,
                output_dir=window_output_dir,
                fast_mode=config.fast_mode,
                per_ticker_timeout_seconds=config.per_ticker_timeout_seconds,
                baseline_model_path=Path(str(config_payload["baseline_model_path"])),
                candidate_model_path=Path(str(config_payload["candidate_model_path"])),
                baseline_label="champion_before_refresh",
                candidate_label="candidate_after_refresh",
                signal_max_concurrency=config.signal_max_concurrency,
                pipeline_prefetch_workers=config.pipeline_prefetch_workers,
                strategy_profile_path=(
                    None
                    if config.strategy_profile_path is None
                    else _resolve_repo_path(config.strategy_profile_path)
                ),
            )
            report_payload = dict(result.get("report", {}) or {})
            window_results.append(
                build_learning_promotion_gate_window_result(
                    window=window,
                    status="ok",
                    comparison=dict(report_payload.get("comparison", {}) or {}),
                    baseline_summary=dict(
                        ((report_payload.get("baseline_model") or {}).get("summary", {}))
                        or {}
                    ),
                    candidate_summary=dict(
                        ((report_payload.get("candidate_model") or {}).get("summary", {}))
                        or {}
                    ),
                    market_regime=_promotion_gate_window_market_regime(
                        trade_date=str(window["end_date"])
                    ),
                    report_path=result["report_path"],
                    output_dir=result["output_dir"],
                )
            )
        except Exception as exc:
            window_results.append(
                build_learning_promotion_gate_window_result(
                    window=window,
                    status="error",
                    comparison=None,
                    report_path=None,
                    output_dir=str(window_output_dir.resolve()),
                    error=str(exc),
                )
            )

    summary = _summarize_learning_promotion_gate_windows(
        window_results,
        minimum_pass_windows=config.minimum_pass_windows,
        min_aggregate_after_cost_excess_return=(
            config.min_aggregate_after_cost_excess_return
        ),
        min_aggregate_stressed_after_cost_excess_return=(
            config.min_aggregate_stressed_after_cost_excess_return
        ),
        max_aggregate_avg_daily_turnover_ratio=(
            config.max_aggregate_avg_daily_turnover_ratio
        ),
        min_aggregate_days_with_executions=(
            config.min_aggregate_days_with_executions
        ),
        min_aggregate_avg_gross_exposure_ratio=(
            config.min_aggregate_avg_gross_exposure_ratio
        ),
        max_aggregate_false_breakout_rate=(
            config.max_aggregate_false_breakout_rate
        ),
        required_regime_keys=config.required_regime_keys,
    )
    payload = {
        "status": "ok" if summary["status"] != "error" else "error",
        "config": config_payload,
        "summary": summary,
        "windows": window_results,
    }
    report_path = gate_output_dir / "learning_promotion_gate_report.json"
    report_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return build_learning_promotion_gate_result(
        enabled=True,
        enforced=True,
        status=str(summary["status"]),
        passed=bool(summary["passed"]),
        blockers=list(summary["blockers"]),
        comparison=(
            dict(window_results[0].get("comparison", {}) or {})
            if len(window_results) == 1
            else None
        ),
        summary=summary,
        window_results=window_results,
        report_path=report_path,
        output_dir=gate_output_dir,
        config_payload=config_payload,
    )


def _apply_learning_overlay(
    *,
    signals: list,
    trade_date: str,
    channel: str,
    run_tag: str,
    graph_mode: str,
    selected_analysts: list[str],
    provider,
    experience_db_path: str | Path | None = None,
    meta_model_path: str | Path | None = None,
    use_model_overlay: bool = True,
) -> tuple[list, dict[str, object]]:
    from tradingagents.learning import (
        ExperienceStore,
        SignalExperience,
        apply_meta_overlay_to_signal,
        extract_signal_features,
        infer_market_regime,
        load_meta_model,
    )

    artifact_paths = _learning_artifact_paths(
        experience_db_path=experience_db_path,
        meta_model_path=meta_model_path,
    )
    runtime = {
        "status": "ok",
        "experience_db_path": artifact_paths["experience_db_path"],
        "meta_model_path": artifact_paths["meta_model_path"],
        "model_loaded": False,
        "recorded_count": 0,
        "prediction_count": 0,
        "adjusted_count": 0,
        "errors": {},
        "prediction_summary": {},
    }

    try:
        signals = _attach_signal_ids(
            signals,
            trade_date=trade_date,
            channel=channel,
        )
        model = load_meta_model(artifact_paths["meta_model_path"]) if use_model_overlay else None
        runtime["model_loaded"] = model is not None
        store = ExperienceStore(artifact_paths["experience_db_path"])
        adjusted_signals = []
        experiences = []
        directional_probs = []
        expected_returns = []
        market_regime = infer_market_regime(provider=provider, trade_date=trade_date)

        for signal in signals:
            try:
                feature_values = extract_signal_features(
                    provider=provider,
                    signal=signal,
                    trade_date=trade_date,
                )
            except Exception as exc:
                feature_values = {}
                runtime["errors"][signal.ticker] = f"feature_extraction_failed: {exc}"

            prediction = None
            if model is not None and feature_values:
                try:
                    prediction = model.predict(
                        feature_values,
                        regime_key=market_regime.get("regime_key"),
                    )
                    runtime["prediction_count"] += 1
                    directional_probs.append(prediction.directional_success_probability)
                    expected_returns.append(prediction.expected_return)
                except Exception as exc:
                    runtime["errors"][signal.ticker] = f"prediction_failed: {exc}"

            adjusted_signal = apply_meta_overlay_to_signal(
                signal,
                prediction,
                market_regime=market_regime,
                feature_values=feature_values,
            )
            if adjusted_signal.to_dict() != signal.to_dict():
                runtime["adjusted_count"] += 1
            adjusted_signals.append(adjusted_signal)
            experiences.append(
                SignalExperience(
                    trade_date=trade_date,
                    ticker=signal.ticker,
                    channel=channel,
                    run_tag=run_tag,
                    signal_id=str((signal.metadata or {}).get("signal_id") or ""),
                    signal_payload=signal.to_dict(),
                    adjusted_signal_payload=adjusted_signal.to_dict(),
                    feature_values={key: float(value) for key, value in feature_values.items()},
                    context={
                        "signal_id": str((signal.metadata or {}).get("signal_id") or ""),
                        "graph_mode": graph_mode,
                        "selected_analysts": list(selected_analysts),
                        "source": signal.metadata.get("source", "unknown"),
                        "market_regime": market_regime.get("regime_key"),
                        "market_regime_details": market_regime,
                    },
                    prediction={} if prediction is None else prediction.to_dict(),
                )
            )

        store.write_experiences(experiences)
        runtime["recorded_count"] = len(experiences)
        runtime["prediction_summary"] = {
            "avg_directional_success_probability": (
                0.0 if not directional_probs else round(sum(directional_probs) / len(directional_probs), 6)
            ),
            "avg_expected_return": (
                0.0 if not expected_returns else round(sum(expected_returns) / len(expected_returns), 6)
            ),
        }
        runtime["suppressor_summary"] = _summarize_learning_suppressor_runtime(adjusted_signals)
        runtime["market_regime"] = market_regime
        return adjusted_signals, runtime
    except Exception as exc:
        runtime["status"] = "error"
        runtime["error"] = str(exc)
        return list(signals), runtime


def _attach_learning_runtime_context(
    *,
    signals: list,
    trade_date: str,
    provider,
) -> list:
    from tradingagents.learning import (
        _learning_feature_snapshot,
        extract_signal_features,
        infer_market_regime,
    )
    from tradingagents.signals import Signal

    signals = list(signals or [])
    if not signals:
        return []

    try:
        market_regime = infer_market_regime(provider=provider, trade_date=trade_date)
    except Exception:
        market_regime = {}

    updated_signals: list[Signal] = []
    for signal in signals:
        metadata = dict(signal.metadata or {})
        runtime_context = dict(metadata.get("learning_runtime_context", {}) or {})
        if not runtime_context.get("market_regime") and market_regime:
            runtime_context["market_regime"] = market_regime.get("regime_key")
            runtime_context["market_regime_details"] = dict(market_regime)
        if not runtime_context.get("feature_snapshot"):
            try:
                feature_values = extract_signal_features(
                    provider=provider,
                    signal=signal,
                    trade_date=trade_date,
                )
            except Exception:
                feature_values = {}
            feature_snapshot = _learning_feature_snapshot(feature_values)
            if feature_snapshot:
                runtime_context["feature_snapshot"] = feature_snapshot
        if runtime_context:
            metadata["learning_runtime_context"] = runtime_context
        updated_signals.append(
            Signal(
                ticker=signal.ticker,
                rating=signal.rating,
                confidence=signal.confidence,
                entry_timing=signal.entry_timing,
                target_weight_hint=signal.target_weight_hint,
                holding_horizon_days=signal.holding_horizon_days,
                stop_loss_pct=signal.stop_loss_pct,
                take_profit_pct=signal.take_profit_pct,
                thesis=signal.thesis,
                metadata=metadata,
            )
        )
    return updated_signals


def _refresh_learning_state(
    *,
    provider,
    experience_db_path: str | Path | None = None,
    meta_model_path: str | Path | None = None,
    minimum_sample_count: int = 20,
    horizon_days: int = 5,
    promotion_gate: LearningPromotionGateConfig | None = None,
) -> dict[str, object]:
    from tradingagents.learning import (
        ExperienceStore,
        backfill_experience_labels,
        build_meta_model_from_store,
    )

    artifact_paths = _learning_artifact_paths(
        experience_db_path=experience_db_path,
        meta_model_path=meta_model_path,
    )
    try:
        model_path = Path(artifact_paths["meta_model_path"])
        gate_enabled = promotion_gate is not None
        with tempfile.TemporaryDirectory(prefix="learning_promotion_gate_") as temp_dir:
            champion_backup_path: Path | None = None
            if gate_enabled and model_path.exists():
                champion_backup_path = Path(temp_dir) / "champion_before_refresh.json"
                shutil.copy2(model_path, champion_backup_path)

            store = ExperienceStore(artifact_paths["experience_db_path"])
            before = store.summary()
            labeling = backfill_experience_labels(
                store=store,
                provider=provider,
                horizon_days=horizon_days,
            )
            training = dict(
                build_meta_model_from_store(
                    store=store,
                    model_path=artifact_paths["meta_model_path"],
                    challenger_model_path=artifact_paths["challenger_meta_model_path"],
                    minimum_sample_count=minimum_sample_count,
                    horizon_days=horizon_days,
                )
            )
            if gate_enabled:
                internal_status = str(training.get("status", "") or "")
                internal_promoted = bool(training.get("promoted"))
                training["internal_status"] = internal_status
                training["internal_promoted"] = internal_promoted
                challenger_model_path = Path(artifact_paths["challenger_meta_model_path"])
                candidate_model_path = (
                    model_path
                    if internal_promoted and model_path.exists()
                    else challenger_model_path
                )
                if champion_backup_path is None:
                    training["sample_out_gate"] = {
                        "enabled": True,
                        "enforced": False,
                        "status": "skipped_no_existing_champion",
                        "passed": None,
                        "blockers": [],
                        "comparison": None,
                        "report_path": None,
                        "output_dir": str(
                            _resolve_repo_path(promotion_gate.output_dir)
                            if promotion_gate.output_dir is not None
                            else _default_learning_promotion_gate_output_dir(
                                start_date=promotion_gate.start_date,
                                end_date=promotion_gate.end_date,
                            )
                        ),
                        "config": _build_learning_promotion_gate_payload(
                            config=promotion_gate,
                            artifact_paths=artifact_paths,
                        ),
                    }
                elif not candidate_model_path.exists():
                    training["sample_out_gate"] = {
                        "enabled": True,
                        "enforced": False,
                        "status": "skipped_no_candidate_model",
                        "passed": None,
                        "blockers": ["sample_out_gate::missing_candidate_model"],
                        "comparison": None,
                        "report_path": None,
                        "output_dir": str(
                            _resolve_repo_path(promotion_gate.output_dir)
                            if promotion_gate.output_dir is not None
                            else _default_learning_promotion_gate_output_dir(
                                start_date=promotion_gate.start_date,
                                end_date=promotion_gate.end_date,
                            )
                        ),
                        "config": _build_learning_promotion_gate_payload(
                            config=promotion_gate,
                            artifact_paths=artifact_paths,
                        ),
                    }
                else:
                    gate_result = _evaluate_learning_promotion_gate(
                        config=promotion_gate,
                        artifact_paths=artifact_paths,
                        baseline_model_path=champion_backup_path,
                        candidate_model_path=candidate_model_path,
                    )
                    training["sample_out_gate"] = gate_result
                    if gate_result.get("status") in {"blocked", "error"}:
                        if champion_backup_path is not None and champion_backup_path.exists():
                            model_path.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(champion_backup_path, model_path)
                        training["status"] = "trained_candidate_only_sample_out_blocked"
                        training["promoted"] = False
                        training["sample_out_blocked"] = True
                        training["promotion_blockers"] = list(gate_result.get("blockers", []))
                    elif gate_result.get("status") == "passed" and not internal_promoted:
                        model_path.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(candidate_model_path, model_path)
                        training["status"] = "trained_candidate_promoted_sample_out"
                        training["promoted"] = True
                        training["sample_out_promoted"] = True
                        training["promotion_blockers"] = []
            after = store.summary()
        return {
            "status": "ok",
            "experience_db_path": artifact_paths["experience_db_path"],
            "meta_model_path": artifact_paths["meta_model_path"],
            "challenger_meta_model_path": artifact_paths["challenger_meta_model_path"],
            "before": before,
            "after": after,
            "labeling": labeling,
            "training": training,
        }
    except Exception as exc:
        return {
            "status": "error",
            "experience_db_path": artifact_paths["experience_db_path"],
            "meta_model_path": artifact_paths["meta_model_path"],
            "challenger_meta_model_path": artifact_paths["challenger_meta_model_path"],
            "error": str(exc),
        }


def build_learning_status(
    *,
    experience_db_path: str | Path | None = None,
    meta_model_path: str | Path | None = None,
    batch_summary_path: str | Path | None = None,
    run_tag_filter: str | None = None,
    action_scope: str = "all",
) -> dict[str, object]:
    from tradingagents.learning import build_learning_monitor_payload

    artifact_paths = _learning_artifact_paths(
        experience_db_path=experience_db_path,
        meta_model_path=meta_model_path,
    )
    payload = build_learning_monitor_payload(
        experience_db_path=artifact_paths["experience_db_path"],
        meta_model_path=artifact_paths["meta_model_path"],
        challenger_model_path=artifact_paths["challenger_meta_model_path"],
        batch_summary_path=batch_summary_path,
        run_tag_filter=run_tag_filter,
        action_scope=action_scope,
    )
    return {
        **payload,
        "model_available": payload.get("champion") is not None,
        "challenger_available": payload.get("challenger") is not None,
        "model": payload.get("champion"),
    }


def _default_live_mode_override_path(*, repo_root: Path | None = None) -> Path:
    repo_root = (repo_root or _repo_root()).resolve()
    return (repo_root / "results" / "automation_logs" / "live_mode_override.json").resolve()


def _default_live_approval_recovery_log_path(*, repo_root: Path | None = None) -> Path:
    repo_root = (repo_root or _repo_root()).resolve()
    return (repo_root / "results" / "automation_logs" / "live_approval_recovery.jsonl").resolve()


def _default_learning_history_path(*, repo_root: Path | None = None) -> Path:
    repo_root = (repo_root or _repo_root()).resolve()
    configured_path = os.getenv("TRADINGAGENTS_LEARNING_HISTORY_PATH", "").strip()
    if configured_path:
        candidate = Path(configured_path)
        if not candidate.is_absolute():
            candidate = (repo_root / candidate).resolve()
        else:
            candidate = candidate.resolve()
        return candidate
    return (repo_root / "results" / "learning" / "learning_metrics_history.jsonl").resolve()


def _read_recent_jsonl_entries(path: Path, *, limit: int = 20) -> list[dict[str, object]]:
    if not path.exists():
        return []
    rows: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict):
                rows.append(payload)
    return rows[-max(1, int(limit)) :]


def _is_suppressor_heavy_day(summary: dict[str, object]) -> bool:
    overlay_applied_count = int(summary.get("overlay_applied_count", 0) or 0)
    suppressed_count = int(summary.get("suppressed_count", 0) or 0)
    suppressed_ratio = float(summary.get("suppressed_ratio", 0.0) or 0.0)
    return (
        overlay_applied_count >= 2
        and suppressed_count >= 2
        and suppressed_ratio >= 0.5
    )


def _summarize_recent_learning_suppressor_history(
    *,
    trade_date: str | None,
    current_regime_key: str | None = None,
    history_path: Path | None = None,
    lookback_entries: int = 5,
) -> dict[str, object]:
    candidate_path = history_path or _default_learning_history_path()
    entries = _read_recent_jsonl_entries(candidate_path, limit=max(lookback_entries * 3, 20))
    filtered: list[dict[str, object]] = []

    for entry in entries:
        entry_trade_date = str(entry.get("trade_date", "") or "")
        if entry_trade_date and trade_date and entry_trade_date >= str(trade_date):
            continue
        suppressor_summary = dict(entry.get("runtime_suppressor_summary", {}) or {})
        if not suppressor_summary:
            suppressor_summary = dict(
                (((entry.get("learning_control_state") or {}).get("runtime_suppressor_summary")) or {})
            )
        if not suppressor_summary:
            continue
        regime_key = str(
            entry.get("market_regime_key")
            or (((entry.get("learning_control_state") or {}).get("market_regime") or {}).get("regime_key"))
            or (((entry.get("learning_runtime") or {}).get("market_regime") or {}).get("regime_key"))
            or "unknown"
        ).strip() or "unknown"
        filtered.append(
            {
                "trade_date": entry_trade_date,
                "regime_key": regime_key,
                "suppressor_summary": suppressor_summary,
                "kill_switch_active": bool(((entry.get("kill_switch_state") or {}).get("active"))),
            }
        )

    def _summary_for(entries_for_scope: list[dict[str, object]]) -> dict[str, object]:
        scoped_entries = entries_for_scope[-max(1, int(lookback_entries)) :]
        suppressor_reason_counts: Counter[str] = Counter()
        suppressed_source_counts: Counter[str] = Counter()
        consecutive_heavy_days = 0
        for item in reversed(scoped_entries):
            if not _is_suppressor_heavy_day(dict(item.get("suppressor_summary", {}) or {})):
                break
            consecutive_heavy_days += 1
        recent_heavy_days = sum(
            1
            for item in scoped_entries
            if _is_suppressor_heavy_day(dict(item.get("suppressor_summary", {}) or {}))
        )
        for item in scoped_entries:
            suppressor_summary = dict(item.get("suppressor_summary", {}) or {})
            for key, value in dict(suppressor_summary.get("suppressor_reason_counts", {}) or {}).items():
                suppressor_reason_counts[str(key)] += int(value or 0)
            for key, value in dict(suppressor_summary.get("suppressed_source_counts", {}) or {}).items():
                suppressed_source_counts[str(key)] += int(value or 0)
        suppressed_ratios = [
            float((dict(item.get("suppressor_summary", {}) or {})).get("suppressed_ratio", 0.0) or 0.0)
            for item in scoped_entries
        ]
        return {
            "recent_entry_count": len(scoped_entries),
            "recent_heavy_days": recent_heavy_days,
            "consecutive_heavy_days": consecutive_heavy_days,
            "max_suppressed_ratio": 0.0 if not suppressed_ratios else round(max(suppressed_ratios), 6),
            "recent_trade_dates": [
                item.get("trade_date")
                for item in scoped_entries
                if item.get("trade_date")
            ],
            "suppressor_reason_counts": dict(sorted(suppressor_reason_counts.items())),
            "suppressed_source_counts": dict(sorted(suppressed_source_counts.items())),
        }

    recent_entries = filtered[-max(1, int(lookback_entries)) :]
    regimes: dict[str, dict[str, object]] = {}
    for regime_key in sorted({str(item.get("regime_key", "unknown")) for item in filtered}):
        regime_entries = [
            item
            for item in filtered
            if str(item.get("regime_key", "unknown")) == regime_key
        ]
        regimes[regime_key] = {
            "regime_key": regime_key,
            **_summary_for(regime_entries),
        }

    normalized_current_regime = str(current_regime_key or "").strip() or None
    current_regime_summary = (
        {}
        if normalized_current_regime is None
        else dict(regimes.get(normalized_current_regime, {}) or {})
    )
    global_summary = _summary_for(recent_entries)
    return {
        "available": bool(recent_entries),
        "history_path": str(candidate_path),
        "lookback_entries": max(1, int(lookback_entries)),
        **global_summary,
        "regimes": regimes,
        "current_regime_key": normalized_current_regime,
        "current_regime_available": bool(current_regime_summary),
        "current_regime_summary": current_regime_summary,
    }


def write_live_mode_override_from_ops_status(
    *,
    ops_status_path: Path,
    output_path: Path | None = None,
) -> dict[str, object]:
    output_path = output_path or _default_live_mode_override_path()
    payload = _load_json_payload(ops_status_path)
    blockers = list(payload.get("blockers", []) or [])
    active_blockers = [
        item
        for item in blockers
        if str(item).startswith("learning::")
    ]
    learning_state = dict(payload.get("learning", {}) or {})
    active = bool(active_blockers) or str(learning_state.get("status", "")).lower() == "blocked"
    override = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source_ops_status_path": str(ops_status_path),
        "trade_date_et": payload.get("trade_date_et"),
        "active": active,
        "mode": "force_global_no_action" if active else "normal",
        "blockers": active_blockers,
        "reason": (
            "learning_blockers_present"
            if active
            else "no_learning_blockers"
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(override, indent=2, sort_keys=True), encoding="utf-8")
    return {
        "output_path": str(output_path),
        "override": override,
    }


def _load_live_mode_override(
    *,
    trade_date: str,
    path: Path | None = None,
) -> dict[str, object]:
    candidate_path = (
        path
        or (
            _resolve_repo_path(os.getenv("TRADINGAGENTS_LIVE_MODE_OVERRIDE_PATH"))
            if os.getenv("TRADINGAGENTS_LIVE_MODE_OVERRIDE_PATH")
            else _default_live_mode_override_path()
        )
    )
    payload = _load_json_payload(candidate_path)
    if not payload:
        return {
            "path": str(candidate_path),
            "exists": False,
            "active": False,
            "reason": "missing_override_file",
        }
    active = bool(payload.get("active"))
    override_trade_date = str(payload.get("trade_date_et", "") or "")
    if active and override_trade_date and override_trade_date != str(trade_date):
        return {
            "path": str(candidate_path),
            "exists": True,
            "active": False,
            "reason": "trade_date_mismatch",
            "override_trade_date": override_trade_date,
        }
    return {
        "path": str(candidate_path),
        "exists": True,
        **payload,
    }


def build_learning_monitor_payload(
    *,
    experience_db_path: str | Path | None = None,
    meta_model_path: str | Path | None = None,
    challenger_model_path: str | Path | None = None,
    batch_summary_path: str | Path | None = None,
    run_tag_filter: str | None = None,
    action_scope: str = "all",
) -> dict[str, object]:
    from tradingagents.learning import build_learning_monitor_payload as _impl

    return _impl(
        experience_db_path=experience_db_path,
        meta_model_path=meta_model_path,
        challenger_model_path=challenger_model_path,
        batch_summary_path=batch_summary_path,
        run_tag_filter=run_tag_filter,
        action_scope=action_scope,
    )


_LEARNING_HARD_BLOCK_ALERT_KEYS = frozenset(
    {
        "learning_control_unavailable",
        "persistent_suppressor_pressure",
        "persistent_high_vol_breakout_failures",
    }
)
_LEARNING_KILL_SWITCH_REASON_KEYS = frozenset(
    {
        "learning_control_unavailable",
        "persistent_suppressor_pressure",
        "persistent_high_vol_breakout_failures",
    }
)
_LEARNING_GLOBAL_HALT_RISK_SCALE_FLOOR = 0.35


def _split_learning_alerts(
    alerts: list[dict[str, object]] | None,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    normalized_alerts: list[dict[str, object]] = []
    hard_block_alerts: list[dict[str, object]] = []
    risk_only_alerts: list[dict[str, object]] = []
    for item in list(alerts or []):
        alert = dict(item or {})
        normalized_alerts.append(alert)
        key = str(alert.get("key", "")).strip()
        severity = str(alert.get("severity", "")).strip().lower()
        if severity == "critical" or key in _LEARNING_HARD_BLOCK_ALERT_KEYS:
            hard_block_alerts.append(alert)
        else:
            risk_only_alerts.append(alert)
    return normalized_alerts, hard_block_alerts, risk_only_alerts


def _build_learning_control_state(
    *,
    provider,
    trade_date: str,
    experience_db_path: str | Path | None = None,
    meta_model_path: str | Path | None = None,
) -> dict[str, object]:
    try:
        from tradingagents.learning import infer_market_regime

        ops_env_path = Path(os.getenv("OPS_ENV_PATH", str(_repo_root() / "scripts" / "ops_daily.env")))
        ops_env = _read_env_assignments(ops_env_path)
        configured_batch_summary_path = (
            ops_env.get("BATCH_SUMMARY_PATH", "").strip()
            or os.getenv("BATCH_SUMMARY_PATH", "").strip()
        )
        disable_learning_batch_filter = str(
            ops_env.get("TRADINGAGENTS_LEARNING_MONITOR_DISABLE_BATCH_FILTER", "").strip()
            or os.getenv("TRADINGAGENTS_LEARNING_MONITOR_DISABLE_BATCH_FILTER", "").strip()
        ).lower() in {"1", "true", "yes", "on"}
        learning_action_scope = _resolve_learning_action_scope(ops_env=ops_env)
        status = build_learning_status(
            experience_db_path=experience_db_path,
            meta_model_path=meta_model_path,
            batch_summary_path=None if disable_learning_batch_filter else (configured_batch_summary_path or None),
            action_scope=learning_action_scope,
        )
        market_regime = infer_market_regime(provider=provider, trade_date=trade_date)
    except Exception as exc:
        unavailable_alert = {
            "severity": "critical",
            "key": "learning_control_unavailable",
            "message": (
                "Learning control state could not be built; block real orders until monitoring recovers."
            ),
        }
        return {
            "status": {"experience_summary": {}, "online_metrics": {"alerts": []}},
            "market_regime": {
                "regime_key": "unknown",
                "trend": "unknown",
                "high_volatility": False,
                "summary": f"market_regime=unknown error={exc}",
            },
            "recent_online_metrics": {},
            "alerts": [unavailable_alert],
            "suppressor_history_summary": {
                "available": False,
                "history_path": str(_default_learning_history_path()),
                "lookback_entries": 5,
                "recent_entry_count": 0,
                "recent_heavy_days": 0,
                "consecutive_heavy_days": 0,
                "max_suppressed_ratio": 0.0,
                "recent_trade_dates": [],
                "regimes": {},
                "current_regime_key": "unknown",
                "current_regime_available": False,
                "current_regime_summary": {},
            },
            "risk_scale": 1.0,
            "confidence_floor": None,
            "reasons": ["learning_control_unavailable"],
            "risk_only_learning_alerts": [],
            "hard_block_learning_alerts": [unavailable_alert],
        }
    online = dict((status.get("online_metrics") or {}).get("recent_30d", {}) or {})
    alerts = list((status.get("online_metrics") or {}).get("alerts", []) or [])
    suppressor_history_summary = _summarize_recent_learning_suppressor_history(
        trade_date=trade_date,
        current_regime_key=str(market_regime.get("regime_key") or ""),
    )
    gating_summary = dict(
        suppressor_history_summary.get("current_regime_summary")
        or suppressor_history_summary
        or {}
    )
    gating_reason_counts = dict(gating_summary.get("suppressor_reason_counts", {}) or {})
    current_regime_key = str(market_regime.get("regime_key") or "").strip().lower()
    actionable_count = int(online.get("actionable_count", 0) or 0)
    online_metric_penalties_enabled = actionable_count >= 20

    risk_scale = 1.0
    confidence_floor = None
    reasons: list[str] = []

    if market_regime.get("regime_key") == "high_volatility":
        risk_scale *= 0.65
        confidence_floor = 0.62
        reasons.append("high_volatility_regime")
    elif market_regime.get("regime_key") == "bear":
        risk_scale *= 0.8
        confidence_floor = 0.58
        reasons.append("bear_regime")

    if (
        online_metric_penalties_enabled
        and online.get("win_rate") is not None
        and float(online["win_rate"]) < 0.45
    ):
        risk_scale *= 0.65
        confidence_floor = max(confidence_floor or 0.0, 0.65)
        reasons.append("low_win_rate")
    if (
        online_metric_penalties_enabled
        and online.get("trend_capture_rate") is not None
        and float(online["trend_capture_rate"]) < 0.4
    ):
        risk_scale *= 0.8
        confidence_floor = max(confidence_floor or 0.0, 0.62)
        reasons.append("low_trend_capture")
    if (
        online_metric_penalties_enabled
        and online.get("false_breakout_rate") is not None
        and float(online["false_breakout_rate"]) > 0.35
    ):
        risk_scale *= 0.7
        confidence_floor = max(confidence_floor or 0.0, 0.66)
        reasons.append("high_false_breakout_rate")
    if (
        online_metric_penalties_enabled
        and
        online.get("avg_after_cost_directional_return") is not None
        and float(online["avg_after_cost_directional_return"]) < 0.0
    ):
        risk_scale *= 0.65
        confidence_floor = max(confidence_floor or 0.0, 0.65)
        reasons.append("negative_after_cost_return")
    if int(gating_summary.get("recent_heavy_days", 0) or 0) >= 2:
        risk_scale *= 0.85
        confidence_floor = max(confidence_floor or 0.0, 0.68)
        reasons.append("recent_suppressor_pressure")
        alerts.append(
            {
                "severity": "medium",
                "key": "recent_suppressor_pressure",
                "message": (
                    "Recent runs in the current regime show repeated suppressor-heavy conditions; keep risk reduced."
                    if suppressor_history_summary.get("current_regime_available")
                    else "Recent runs show repeated suppressor-heavy conditions; keep risk reduced."
                ),
            }
        )
    if int(gating_summary.get("consecutive_heavy_days", 0) or 0) >= 3:
        risk_scale *= 0.6
        confidence_floor = max(confidence_floor or 0.0, 0.72)
        reasons.append("persistent_suppressor_pressure")
        alerts.append(
            {
                "severity": "high",
                "key": "persistent_suppressor_pressure",
                "message": (
                    "Suppressor-heavy conditions persisted for 3 consecutive recent runs in the current regime."
                    if suppressor_history_summary.get("current_regime_available")
                    else "Suppressor-heavy conditions persisted for 3 consecutive recent runs."
                ),
            }
        )
    if (
        current_regime_key == "high_volatility"
        and int(gating_reason_counts.get("high_volatility_breakout_suppressed", 0) or 0) >= 2
    ):
        risk_scale *= 0.8
        confidence_floor = max(confidence_floor or 0.0, 0.7)
        reasons.append("recent_high_vol_breakout_failures")
        alerts.append(
            {
                "severity": "medium",
                "key": "recent_high_vol_breakout_failures",
                "message": "Recent high-volatility runs repeatedly suppressed breakout chases; keep breakout risk reduced.",
            }
        )
    if (
        current_regime_key == "high_volatility"
        and int(gating_reason_counts.get("high_volatility_breakout_suppressed", 0) or 0) >= 3
        and int(gating_summary.get("consecutive_heavy_days", 0) or 0) >= 2
    ):
        risk_scale *= 0.75
        confidence_floor = max(confidence_floor or 0.0, 0.72)
        reasons.append("persistent_high_vol_breakout_failures")
        alerts.append(
            {
                "severity": "high",
                "key": "persistent_high_vol_breakout_failures",
                "message": "High-volatility breakout failures persisted across recent same-regime runs.",
            }
        )
    if int(gating_reason_counts.get("fallback_signal_requires_stronger_edge", 0) or 0) >= 3:
        risk_scale *= 0.85
        confidence_floor = max(confidence_floor or 0.0, 0.68)
        reasons.append("recent_fallback_edge_failures")
        alerts.append(
            {
                "severity": "medium",
                "key": "recent_fallback_edge_failures",
                "message": "Recent runs show repeated weak fallback edges; keep fallback-driven exposure reduced.",
            }
        )
    if int(gating_reason_counts.get("weak_breakout_chase_suppressed", 0) or 0) >= 2:
        risk_scale *= 0.85
        confidence_floor = max(confidence_floor or 0.0, 0.69)
        reasons.append("recent_weak_breakout_chase_failures")
        alerts.append(
            {
                "severity": "medium",
                "key": "recent_weak_breakout_chase_failures",
                "message": "Recent runs repeatedly suppressed weak breakout chases; keep momentum entries selective.",
            }
        )

    risk_scale = max(0.35, min(1.0, risk_scale))
    alerts, hard_block_alerts, risk_only_alerts = _split_learning_alerts(alerts)
    control_state = {
        "status": status,
        "market_regime": market_regime,
        "recent_online_metrics": online,
        "alerts": alerts,
        "suppressor_history_summary": suppressor_history_summary,
        "risk_scale": round(risk_scale, 6),
        "confidence_floor": confidence_floor,
        "reasons": reasons,
        "risk_only_learning_alerts": risk_only_alerts,
        "hard_block_learning_alerts": hard_block_alerts,
    }
    control_state["portfolio_constraints"] = _derive_learning_portfolio_constraints(control_state)
    return control_state


def _summarize_learning_suppressor_runtime(signals: list) -> dict[str, object]:
    overlay_applied_count = 0
    suppressed_tickers: list[str] = []
    suppressor_reason_counts: Counter[str] = Counter()
    suppressed_source_counts: Counter[str] = Counter()

    for signal in list(signals or []):
        metadata = dict(getattr(signal, "metadata", {}) or {})
        overlay = dict(metadata.get("learning_overlay", {}) or {})
        if overlay.get("applied"):
            overlay_applied_count += 1
        suppressor_flags = [
            str(item).strip()
            for item in list(overlay.get("suppressor_flags", []) or [])
            if str(item).strip()
        ]
        suppressed = bool(overlay.get("failure_mode_suppressed")) or bool(suppressor_flags)
        if not suppressed:
            continue
        suppressed_tickers.append(str(getattr(signal, "ticker", "")).strip().upper())
        source = str(metadata.get("source", "unknown")).strip() or "unknown"
        suppressed_source_counts[source] += 1
        for flag in suppressor_flags:
            suppressor_reason_counts[flag] += 1

    suppressed_count = len(suppressed_tickers)
    denominator = overlay_applied_count or len(list(signals or []))
    suppressed_ratio = 0.0 if denominator <= 0 else round(suppressed_count / denominator, 6)
    return {
        "overlay_applied_count": overlay_applied_count,
        "suppressed_count": suppressed_count,
        "suppressed_ratio": suppressed_ratio,
        "suppressed_tickers": sorted(ticker for ticker in suppressed_tickers if ticker),
        "fallback_suppressed_count": int(suppressed_source_counts.get("fallback_rule", 0) or 0),
        "suppressed_source_counts": dict(sorted(suppressed_source_counts.items())),
        "suppressor_reason_counts": dict(sorted(suppressor_reason_counts.items())),
    }


def _apply_runtime_learning_suppressor_controls(
    learning_control_state: dict[str, object],
    learning_runtime: dict[str, object] | None,
) -> dict[str, object]:
    updated = dict(learning_control_state or {})
    suppressor_summary = dict((learning_runtime or {}).get("suppressor_summary", {}) or {})
    overlay_applied_count = int(suppressor_summary.get("overlay_applied_count", 0) or 0)
    suppressed_count = int(suppressor_summary.get("suppressed_count", 0) or 0)
    suppressed_ratio = float(suppressor_summary.get("suppressed_ratio", 0.0) or 0.0)
    reason_counts = dict(suppressor_summary.get("suppressor_reason_counts", {}) or {})

    updated["runtime_suppressor_summary"] = suppressor_summary
    if overlay_applied_count <= 0 or suppressed_count <= 0:
        return updated

    reasons = list(updated.get("reasons", []) or [])
    risk_scale = float(updated.get("risk_scale", 1.0) or 1.0)
    confidence_floor = updated.get("confidence_floor")
    runtime_reasons: list[str] = []

    if overlay_applied_count >= 3 and suppressed_count >= 3 and suppressed_ratio >= 0.75:
        risk_scale *= 0.55
        confidence_floor = max(float(confidence_floor or 0.0), 0.72)
        runtime_reasons.append("current_run_heavily_suppressed")
    elif overlay_applied_count >= 2 and suppressed_count >= 2 and suppressed_ratio >= 0.5:
        risk_scale *= 0.8
        confidence_floor = max(float(confidence_floor or 0.0), 0.68)
        runtime_reasons.append("current_run_suppressor_pressure")

    if int(reason_counts.get("high_volatility_breakout_suppressed", 0) or 0) >= 2:
        risk_scale *= 0.85
        confidence_floor = max(float(confidence_floor or 0.0), 0.7)
        runtime_reasons.append("current_run_high_vol_breakout_pressure")

    updated["risk_scale"] = round(max(0.35, min(1.0, risk_scale)), 6)
    updated["confidence_floor"] = confidence_floor
    updated["reasons"] = list(dict.fromkeys([*reasons, *runtime_reasons]))
    updated["portfolio_constraints"] = _derive_learning_portfolio_constraints(updated)
    return updated


def _derive_learning_portfolio_constraints(
    learning_control_state: dict[str, object],
) -> dict[str, object]:
    reasons = set(str(item) for item in list((learning_control_state or {}).get("reasons", []) or []))
    runtime_summary = dict((learning_control_state or {}).get("runtime_suppressor_summary", {}) or {})
    constraints = {
        "source_max_target_weight_hints": {},
        "source_max_confidences": {},
        "breakout_max_target_weight_hint": None,
        "breakout_max_confidence": None,
        "notes": [],
    }

    def _cap_source(source: str, *, weight: float | None = None, confidence: float | None = None, note: str) -> None:
        if weight is not None:
            current = constraints["source_max_target_weight_hints"].get(source)
            constraints["source_max_target_weight_hints"][source] = weight if current is None else min(current, weight)
        if confidence is not None:
            current_conf = constraints["source_max_confidences"].get(source)
            constraints["source_max_confidences"][source] = confidence if current_conf is None else min(current_conf, confidence)
        constraints["notes"].append(note)

    def _cap_breakout(*, weight: float | None = None, confidence: float | None = None, note: str) -> None:
        if weight is not None:
            current = constraints["breakout_max_target_weight_hint"]
            constraints["breakout_max_target_weight_hint"] = weight if current is None else min(current, weight)
        if confidence is not None:
            current_conf = constraints["breakout_max_confidence"]
            constraints["breakout_max_confidence"] = confidence if current_conf is None else min(current_conf, confidence)
        constraints["notes"].append(note)

    fallback_suppressed_count = int(runtime_summary.get("fallback_suppressed_count", 0) or 0)
    if "recent_fallback_edge_failures" in reasons or fallback_suppressed_count >= 2:
        _cap_source(
            "fallback_rule",
            weight=0.05,
            confidence=0.74,
            note="fallback_rule_capped_after_edge_failures",
        )
    if "current_run_heavily_suppressed" in reasons and fallback_suppressed_count >= 2:
        _cap_source(
            "fallback_rule",
            weight=0.04,
            confidence=0.7,
            note="fallback_rule_tightened_after_current_run_suppression",
        )
    if "recent_high_vol_breakout_failures" in reasons or "current_run_high_vol_breakout_pressure" in reasons:
        _cap_breakout(
            weight=0.06,
            confidence=0.74,
            note="breakout_positions_capped_after_high_vol_failures",
        )
    if "high_false_breakout_rate" in reasons:
        _cap_breakout(
            weight=0.04,
            confidence=0.7,
            note="breakout_positions_tightened_after_false_breakouts",
        )
    if "recent_weak_breakout_chase_failures" in reasons:
        _cap_breakout(
            weight=0.07,
            confidence=0.76,
            note="weak_breakout_chases_capped",
        )
    if "persistent_high_vol_breakout_failures" in reasons:
        _cap_breakout(
            weight=0.03,
            confidence=0.68,
            note="breakout_positions_tightened_after_persistent_high_vol_failures",
        )

    constraints["notes"] = list(dict.fromkeys(constraints["notes"]))
    return constraints


def _feature_snapshot_is_breakout_candidate_local(features: dict[str, object] | None) -> bool:
    features = dict(features or {})
    return bool(
        float(features.get("distance_from_high_20", -1.0) or -1.0) >= -0.015
        or float(features.get("return_5d", 0.0) or 0.0) >= 0.03
        or (
            float(features.get("ma_gap_5_20", 0.0) or 0.0) > 0
            and float(features.get("return_20d", 0.0) or 0.0) >= 0.05
        )
    )


def _apply_learning_portfolio_constraints_to_signals(
    signals: list,
    learning_control_state: dict[str, object],
) -> list:
    from tradingagents.signals import Signal, SignalRating

    constraints = dict(
        (learning_control_state or {}).get("portfolio_constraints")
        or _derive_learning_portfolio_constraints(learning_control_state or {})
    )
    if not constraints.get("notes"):
        return list(signals or [])

    buyish_ratings = {SignalRating.BUY, SignalRating.OVERWEIGHT}
    constrained_signals = []
    for signal in list(signals or []):
        metadata = dict(signal.metadata or {})
        source = str(metadata.get("source", "unknown") or "unknown").strip().lower()
        runtime_context = dict(metadata.get("learning_runtime_context", {}) or {})
        feature_snapshot = dict(runtime_context.get("feature_snapshot", {}) or {})
        breakout_candidate = (
            signal.rating in buyish_ratings
            and (
                _feature_snapshot_is_breakout_candidate_local(feature_snapshot)
                or "breakout" in str(signal.thesis or "").lower()
            )
        )

        target_weight_hint = signal.target_weight_hint
        confidence = float(signal.confidence)
        applied_notes: list[str] = []

        source_caps = dict(constraints.get("source_max_target_weight_hints", {}) or {})
        source_conf_caps = dict(constraints.get("source_max_confidences", {}) or {})
        if signal.rating in buyish_ratings and source in source_caps:
            source_cap = float(source_caps[source])
            target_weight_hint = source_cap if target_weight_hint is None else min(float(target_weight_hint), source_cap)
            applied_notes.append(f"source_cap::{source}")
        if signal.rating in buyish_ratings and source in source_conf_caps:
            confidence = min(confidence, float(source_conf_caps[source]))
            applied_notes.append(f"source_confidence_cap::{source}")

        breakout_cap = constraints.get("breakout_max_target_weight_hint")
        breakout_conf_cap = constraints.get("breakout_max_confidence")
        if breakout_candidate and signal.rating in buyish_ratings and breakout_cap is not None:
            breakout_cap_value = float(breakout_cap)
            target_weight_hint = (
                breakout_cap_value
                if target_weight_hint is None
                else min(float(target_weight_hint), breakout_cap_value)
            )
            applied_notes.append("breakout_weight_cap")
        if breakout_candidate and signal.rating in buyish_ratings and breakout_conf_cap is not None:
            confidence = min(confidence, float(breakout_conf_cap))
            applied_notes.append("breakout_confidence_cap")

        if not applied_notes:
            constrained_signals.append(signal)
            continue

        metadata["learning_portfolio_constraints"] = {
            "applied": True,
            "notes": list(dict.fromkeys(applied_notes)),
            "source": source,
            "breakout_candidate": breakout_candidate,
            "original_target_weight_hint": signal.target_weight_hint,
            "adjusted_target_weight_hint": target_weight_hint,
            "original_confidence": float(signal.confidence),
            "adjusted_confidence": round(max(0.0, min(confidence, 1.0)), 6),
        }
        constrained_signals.append(
            Signal(
                ticker=signal.ticker,
                rating=signal.rating,
                confidence=round(max(0.0, min(confidence, 1.0)), 6),
                entry_timing=signal.entry_timing,
                target_weight_hint=target_weight_hint,
                holding_horizon_days=signal.holding_horizon_days,
                stop_loss_pct=signal.stop_loss_pct,
                take_profit_pct=signal.take_profit_pct,
                thesis=signal.thesis,
                metadata=metadata,
            )
        )
    return constrained_signals


def _optional_float(value) -> float | None:
    try:
        if value is None:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _signal_id_for_trade_date(signal, *, trade_date: str) -> str:
    metadata = dict(signal.metadata or {})
    identity_payload = {
        "trade_date": str(trade_date),
        "ticker": str(signal.ticker),
        "rating": str(signal.rating.value),
        "entry_timing": str(signal.entry_timing.value),
        "holding_horizon_days": signal.holding_horizon_days,
        "source": str(metadata.get("source", "unknown") or "unknown"),
        "target_weight_hint": (
            None if signal.target_weight_hint is None else round(float(signal.target_weight_hint), 6)
        ),
        "thesis": str(signal.thesis or "").strip()[:160],
    }
    digest = hashlib.sha1(
        json.dumps(identity_payload, sort_keys=True, ensure_ascii=True).encode("utf-8")
    ).hexdigest()[:16]
    return f"sig_{str(trade_date).replace('-', '')}_{signal.ticker}_{digest}"


def _attach_signal_ids(
    signals: list,
    *,
    trade_date: str,
    channel: str,
) -> list:
    from tradingagents.signals import Signal

    updated_signals: list[Signal] = []
    for signal in list(signals or []):
        metadata = dict(signal.metadata or {})
        signal_id = str(metadata.get("signal_id", "") or "").strip()
        if not signal_id:
            signal_id = _signal_id_for_trade_date(signal, trade_date=trade_date)
        metadata["signal_id"] = signal_id
        metadata["signal_trace"] = {
            "trade_date": str(trade_date),
            "channel": str(channel),
            "source": str(metadata.get("source", "unknown") or "unknown"),
        }
        updated_signals.append(
            Signal(
                ticker=signal.ticker,
                rating=signal.rating,
                confidence=signal.confidence,
                entry_timing=signal.entry_timing,
                target_weight_hint=signal.target_weight_hint,
                holding_horizon_days=signal.holding_horizon_days,
                stop_loss_pct=signal.stop_loss_pct,
                take_profit_pct=signal.take_profit_pct,
                thesis=signal.thesis,
                metadata=metadata,
            )
        )
    return updated_signals


def _apply_native_long_quality_veto(
    signals: list,
    *,
    allocator_config,
) -> tuple[list, dict[str, object]]:
    from tradingagents.signals import EntryTiming, Signal, SignalRating

    if not bool(getattr(allocator_config, "enable_native_long_quality_veto", False)):
        return list(signals or []), {
            "enabled": False,
            "reason": "disabled",
            "veto_count": 0,
            "vetoed_tickers": [],
        }

    updated_signals = []
    vetoed_tickers: list[str] = []
    for signal in list(signals or []):
        metadata = dict(signal.metadata or {})
        source = str(metadata.get("source", "") or "").strip().lower()
        if source != "portfolio_manager" or signal.rating not in {SignalRating.BUY, SignalRating.OVERWEIGHT}:
            updated_signals.append(signal)
            continue
        flat_context_probe = dict(metadata.get("flat_context_probe", {}) or {})
        flat_context_probe_used = bool(flat_context_probe.get("used"))
        flat_context_quality_tier = str(
            flat_context_probe.get("quality_tier", "") or ""
        ).strip().lower()
        runtime_context = dict(metadata.get("learning_runtime_context", {}) or {})
        feature_snapshot = dict(runtime_context.get("feature_snapshot", {}) or {})
        market_regime = str(runtime_context.get("market_regime", "") or "").strip().lower()
        adaptive_candidate_context = dict(metadata.get("adaptive_candidate_context", {}) or {})
        adaptive_candidate_selected_external = bool(adaptive_candidate_context.get("selected_external"))
        adaptive_candidate_score = _optional_float(
            adaptive_candidate_context.get("selection_score", adaptive_candidate_context.get("score"))
        )
        native_long_quality = dict(metadata.get("native_long_quality", {}) or {})
        native_long_quality_tier = str(
            native_long_quality.get("tier", "") or ""
        ).strip().lower()
        native_long_quality_score = _optional_float(native_long_quality.get("score"))
        distance_from_high_20 = _optional_float(feature_snapshot.get("distance_from_high_20"))
        return_5d = _optional_float(feature_snapshot.get("return_5d"))
        return_10d = _optional_float(feature_snapshot.get("return_10d"))
        return_20d = _optional_float(feature_snapshot.get("return_20d"))
        ma_gap_5_20 = _optional_float(feature_snapshot.get("ma_gap_5_20"))
        ma_gap_20_60 = _optional_float(feature_snapshot.get("ma_gap_20_60"))
        volatility_20 = _optional_float(feature_snapshot.get("volatility_20"))
        flat_probe_breakout_guard_applied = (
            flat_context_probe_used
            and flat_context_quality_tier != "strong"
            and market_regime in {"bear", "high_volatility"}
            and ma_gap_20_60 is not None
            and float(ma_gap_20_60) <= -0.03
            and return_5d is not None
            and float(return_5d) >= 0.04
            and (
                (
                    distance_from_high_20 is not None
                    and float(distance_from_high_20) >= -0.03
                )
                or (return_10d is not None and float(return_10d) >= 0.06)
            )
        )
        adaptive_external_breakout_guard_applied = (
            adaptive_candidate_selected_external
            and market_regime in {"bear", "high_volatility"}
            and adaptive_candidate_score is not None
            and float(adaptive_candidate_score) >= 0.15
            and ma_gap_20_60 is not None
            and float(ma_gap_20_60) >= 0.08
            and volatility_20 is not None
            and float(volatility_20) >= 0.035
            and return_5d is not None
            and float(return_5d) >= 0.09
            and (
                (distance_from_high_20 is not None and float(distance_from_high_20) >= -0.04)
                or (ma_gap_5_20 is not None and float(ma_gap_5_20) >= 0.02)
            )
        )
        learning_context = dict(metadata.get("learning_context", {}) or {})
        preferred_direction = str(
            learning_context.get("preferred_direction", "") or ""
        ).strip().lower()
        learning_prediction = dict(metadata.get("learning_prediction", {}) or {})
        long_case = dict(learning_context.get("long_case", {}) or {})
        short_case = dict(learning_context.get("short_case", {}) or {})
        long_horizon_predictions = dict(long_case.get("horizon_predictions", {}) or {})
        short_horizon_predictions = dict(short_case.get("horizon_predictions", {}) or {})
        prediction_expected_return = float(learning_prediction.get("expected_return", 0.0) or 0.0)
        prediction_probability = float(learning_prediction.get("directional_success_probability", 0.0) or 0.0)
        long_expected_return = float(long_case.get("expected_return", 0.0) or 0.0)
        long_directional_probability = float(
            long_case.get("directional_success_probability", 0.0) or 0.0
        )
        short_expected_return = float(short_case.get("expected_return", 0.0) or 0.0)
        long_h10_expected_return = float(
            ((long_horizon_predictions.get("10") or {}).get("expected_return", 0.0) or 0.0)
        )
        short_h10_expected_return = float(
            ((short_horizon_predictions.get("10") or {}).get("expected_return", 0.0) or 0.0)
        )
        probability_edge = long_directional_probability - float(
            short_case.get("directional_success_probability", 0.0) or 0.0
        )
        expected_return_edge = long_expected_return - float(
            short_case.get("expected_return", 0.0) or 0.0
        )
        short_h10_edge = long_h10_expected_return - short_h10_expected_return
        strong_flat_bear_rally_guard_applied = (
            not adaptive_candidate_selected_external
            and native_long_quality_tier == "strong"
            and preferred_direction == "flat"
            and market_regime == "bear"
            and ma_gap_20_60 is not None
            and float(ma_gap_20_60) <= -0.015
            and volatility_20 is not None
            and float(volatility_20) <= 0.033
            and (
                (
                    distance_from_high_20 is not None
                    and float(distance_from_high_20) >= -0.04
                    and return_5d is not None
                    and float(return_5d) >= 0.03
                    and (return_20d is None or float(return_20d) >= 0.0)
                )
                or (
                    ma_gap_5_20 is not None
                    and float(ma_gap_5_20) >= 0.01
                    and distance_from_high_20 is not None
                    and float(distance_from_high_20) >= -0.09
                    and return_20d is not None
                    and float(return_20d) >= 0.05
                )
                or (
                    flat_context_probe_used
                    and flat_context_quality_tier != "strong"
                    and float(ma_gap_20_60) <= -0.05
                    and return_5d is not None
                    and float(return_5d) >= 0.0
                    and distance_from_high_20 is not None
                    and float(distance_from_high_20) >= -0.06
                )
            )
        )
        flat_probe_bear_extension_guard_applied = (
            flat_context_probe_used
            and flat_context_quality_tier != "strong"
            and market_regime == "bear"
            and native_long_quality_tier == "strong"
            and ma_gap_20_60 is not None
            and float(ma_gap_20_60) >= 0.07
            and ma_gap_5_20 is not None
            and float(ma_gap_5_20) >= 0.035
            and distance_from_high_20 is not None
            and float(distance_from_high_20) >= -0.02
            and return_20d is not None
            and float(return_20d) >= 0.08
            and volatility_20 is not None
            and float(volatility_20) <= 0.02
            and probability_edge <= 0.06
            and expected_return_edge <= 0.025
        )
        flat_probe_bear_pullback_guard_applied = (
            flat_context_probe_used
            and flat_context_quality_tier != "strong"
            and market_regime == "bear"
            and native_long_quality_tier == "strong"
            and ma_gap_20_60 is not None
            and float(ma_gap_20_60) <= -0.09
            and ma_gap_5_20 is not None
            and float(ma_gap_5_20) <= -0.03
            and return_20d is not None
            and float(return_20d) <= -0.04
            and return_5d is not None
            and float(return_5d) <= -0.03
            and volatility_20 is not None
            and float(volatility_20) <= 0.02
            and short_expected_return >= long_expected_return
        )
        native_long_deployable_floor_applied = (
            not adaptive_candidate_selected_external
            and not flat_context_probe_used
            and not bool((metadata.get("cross_sectional_selection") or {}).get("promoted"))
            and native_long_quality_tier == "strong"
            and preferred_direction == "flat"
            and market_regime == "bear"
            and long_directional_probability
            <= float(
                getattr(
                    allocator_config,
                    "native_long_quality_veto_flat_long_probability_max",
                    0.3,
                )
                or 0.3
            )
            and probability_edge
            <= float(
                getattr(
                    allocator_config,
                    "native_long_quality_veto_flat_probability_edge_max",
                    0.03,
                )
                or 0.03
            )
            and expected_return_edge
            <= float(
                getattr(
                    allocator_config,
                    "native_long_quality_veto_flat_expected_return_edge_max",
                    0.03,
                )
                or 0.03
            )
            and short_h10_edge
            <= float(
                getattr(
                    allocator_config,
                    "native_long_quality_veto_flat_short_h10_edge_max",
                    0.045,
                )
                or 0.045
            )
        )
        if (
            flat_context_probe_used
            and not flat_probe_breakout_guard_applied
            and not adaptive_external_breakout_guard_applied
            and not strong_flat_bear_rally_guard_applied
            and not flat_probe_bear_extension_guard_applied
            and not flat_probe_bear_pullback_guard_applied
        ):
            updated_signals.append(signal)
            continue
        if bool((metadata.get("cross_sectional_selection") or {}).get("promoted")):
            updated_signals.append(signal)
            continue

        if (
            preferred_direction != "flat"
            and not adaptive_external_breakout_guard_applied
        ):
            updated_signals.append(signal)
            continue

        should_veto = (
            flat_probe_breakout_guard_applied
            or adaptive_external_breakout_guard_applied
            or strong_flat_bear_rally_guard_applied
            or flat_probe_bear_extension_guard_applied
            or flat_probe_bear_pullback_guard_applied
            or native_long_deployable_floor_applied
            or (
            prediction_expected_return <= float(getattr(allocator_config, "native_long_quality_veto_prediction_expected_return_max", 0.02) or 0.02)
            and prediction_probability <= float(getattr(allocator_config, "native_long_quality_veto_prediction_probability_max", 0.2) or 0.2)
            and long_expected_return <= float(getattr(allocator_config, "native_long_quality_veto_long_expected_return_max", 0.01) or 0.01)
            and long_h10_expected_return <= float(getattr(allocator_config, "native_long_quality_veto_long_h10_expected_return_max", 0.01) or 0.01)
            and short_h10_expected_return <= float(getattr(allocator_config, "native_long_quality_veto_short_h10_expected_return_max", 0.01) or 0.01)
            )
        )
        if not should_veto:
            updated_signals.append(signal)
            continue

        metadata["native_long_quality_veto"] = {
            "applied": True,
            "reason": (
                "flat_context_breakout_guard"
                if flat_probe_breakout_guard_applied
                else (
                    "adaptive_external_breakout_guard"
                    if adaptive_external_breakout_guard_applied
                    else (
                        "strong_flat_bear_rally_guard"
                        if strong_flat_bear_rally_guard_applied
                        else (
                            "flat_probe_bear_extension_guard"
                            if flat_probe_bear_extension_guard_applied
                            else (
                                "flat_probe_bear_pullback_guard"
                                if flat_probe_bear_pullback_guard_applied
                                else (
                                    "native_long_deployable_floor"
                                    if native_long_deployable_floor_applied
                                    else "low_native_long_quality"
                                )
                            )
                        )
                    )
                )
            ),
            "prediction_expected_return": round(prediction_expected_return, 6),
            "prediction_probability": round(prediction_probability, 6),
            "long_expected_return": round(long_expected_return, 6),
            "long_directional_probability": round(long_directional_probability, 6),
            "long_h10_expected_return": round(long_h10_expected_return, 6),
            "short_h10_expected_return": round(short_h10_expected_return, 6),
            "native_long_quality_tier": native_long_quality_tier or None,
            "native_long_quality_score": (
                None
                if native_long_quality_score is None
                else round(float(native_long_quality_score), 6)
            ),
            "flat_probe_breakout_guard": {
                "applied": flat_probe_breakout_guard_applied,
                "market_regime": market_regime or None,
                "quality_tier": flat_context_quality_tier or None,
                "ma_gap_20_60": None if ma_gap_20_60 is None else round(float(ma_gap_20_60), 6),
                "return_5d": None if return_5d is None else round(float(return_5d), 6),
                "return_10d": None if return_10d is None else round(float(return_10d), 6),
                "distance_from_high_20": (
                    None
                    if distance_from_high_20 is None
                    else round(float(distance_from_high_20), 6)
                ),
                "volatility_20": None if volatility_20 is None else round(float(volatility_20), 6),
            },
            "adaptive_external_breakout_guard": {
                "applied": adaptive_external_breakout_guard_applied,
                "market_regime": market_regime or None,
                "adaptive_candidate_score": (
                    None
                    if adaptive_candidate_score is None
                    else round(float(adaptive_candidate_score), 6)
                ),
                "ma_gap_5_20": None if ma_gap_5_20 is None else round(float(ma_gap_5_20), 6),
                "ma_gap_20_60": None if ma_gap_20_60 is None else round(float(ma_gap_20_60), 6),
                "return_5d": None if return_5d is None else round(float(return_5d), 6),
                "return_10d": None if return_10d is None else round(float(return_10d), 6),
                "return_20d": None if return_20d is None else round(float(return_20d), 6),
                "distance_from_high_20": (
                    None
                    if distance_from_high_20 is None
                    else round(float(distance_from_high_20), 6)
                ),
                "volatility_20": None if volatility_20 is None else round(float(volatility_20), 6),
            },
            "strong_flat_bear_rally_guard": {
                "applied": strong_flat_bear_rally_guard_applied,
                "market_regime": market_regime or None,
                "preferred_direction": preferred_direction or None,
                "quality_tier": native_long_quality_tier or None,
                "quality_score": (
                    None
                    if native_long_quality_score is None
                    else round(float(native_long_quality_score), 6)
                ),
                "ma_gap_5_20": None if ma_gap_5_20 is None else round(float(ma_gap_5_20), 6),
                "ma_gap_20_60": None if ma_gap_20_60 is None else round(float(ma_gap_20_60), 6),
                "return_5d": None if return_5d is None else round(float(return_5d), 6),
                "return_20d": None if return_20d is None else round(float(return_20d), 6),
                "distance_from_high_20": (
                    None
                    if distance_from_high_20 is None
                    else round(float(distance_from_high_20), 6)
                ),
                "volatility_20": None if volatility_20 is None else round(float(volatility_20), 6),
                "flat_probe_used": flat_context_probe_used,
                "flat_probe_quality_tier": flat_context_quality_tier or None,
            },
            "flat_probe_bear_extension_guard": {
                "applied": flat_probe_bear_extension_guard_applied,
                "market_regime": market_regime or None,
                "quality_tier": flat_context_quality_tier or None,
                "native_long_quality_tier": native_long_quality_tier or None,
                "native_long_quality_score": (
                    None
                    if native_long_quality_score is None
                    else round(float(native_long_quality_score), 6)
                ),
                "distance_from_high_20": (
                    None
                    if distance_from_high_20 is None
                    else round(float(distance_from_high_20), 6)
                ),
                "ma_gap_5_20": None if ma_gap_5_20 is None else round(float(ma_gap_5_20), 6),
                "ma_gap_20_60": None if ma_gap_20_60 is None else round(float(ma_gap_20_60), 6),
                "return_20d": None if return_20d is None else round(float(return_20d), 6),
                "volatility_20": None if volatility_20 is None else round(float(volatility_20), 6),
                "probability_edge": round(float(probability_edge), 6),
                "expected_return_edge": round(float(expected_return_edge), 6),
            },
            "flat_probe_bear_pullback_guard": {
                "applied": flat_probe_bear_pullback_guard_applied,
                "market_regime": market_regime or None,
                "quality_tier": flat_context_quality_tier or None,
                "native_long_quality_tier": native_long_quality_tier or None,
                "native_long_quality_score": (
                    None
                    if native_long_quality_score is None
                    else round(float(native_long_quality_score), 6)
                ),
                "ma_gap_5_20": None if ma_gap_5_20 is None else round(float(ma_gap_5_20), 6),
                "ma_gap_20_60": None if ma_gap_20_60 is None else round(float(ma_gap_20_60), 6),
                "return_20d": None if return_20d is None else round(float(return_20d), 6),
                "return_5d": None if return_5d is None else round(float(return_5d), 6),
                "volatility_20": None if volatility_20 is None else round(float(volatility_20), 6),
                "long_expected_return": round(float(long_expected_return), 6),
                "short_expected_return": round(float(short_expected_return), 6),
            },
            "native_long_deployable_floor": {
                "applied": native_long_deployable_floor_applied,
                "market_regime": market_regime or None,
                "preferred_direction": preferred_direction or None,
                "quality_tier": native_long_quality_tier or None,
                "quality_score": (
                    None
                    if native_long_quality_score is None
                    else round(float(native_long_quality_score), 6)
                ),
                "long_directional_probability": round(float(long_directional_probability), 6),
                "short_directional_probability": round(
                    float(short_case.get("directional_success_probability", 0.0) or 0.0), 6
                ),
                "probability_edge": round(float(probability_edge), 6),
                "long_expected_return": round(float(long_expected_return), 6),
                "short_expected_return": round(float(short_case.get("expected_return", 0.0) or 0.0), 6),
                "expected_return_edge": round(float(expected_return_edge), 6),
                "long_h10_expected_return": round(float(long_h10_expected_return), 6),
                "short_h10_expected_return": round(float(short_h10_expected_return), 6),
                "short_h10_edge": round(float(short_h10_edge), 6),
                "max_long_probability": round(
                    float(
                        getattr(
                            allocator_config,
                            "native_long_quality_veto_flat_long_probability_max",
                            0.3,
                        )
                        or 0.3
                    ),
                    6,
                ),
                "max_probability_edge": round(
                    float(
                        getattr(
                            allocator_config,
                            "native_long_quality_veto_flat_probability_edge_max",
                            0.03,
                        )
                        or 0.03
                    ),
                    6,
                ),
                "max_expected_return_edge": round(
                    float(
                        getattr(
                            allocator_config,
                            "native_long_quality_veto_flat_expected_return_edge_max",
                            0.03,
                        )
                        or 0.03
                    ),
                    6,
                ),
                "max_short_h10_edge": round(
                    float(
                        getattr(
                            allocator_config,
                            "native_long_quality_veto_flat_short_h10_edge_max",
                            0.045,
                        )
                        or 0.045
                    ),
                    6,
                ),
            },
        }
        vetoed_tickers.append(signal.ticker)
        updated_signals.append(
            Signal(
                ticker=signal.ticker,
                rating=SignalRating.HOLD,
                confidence=min(float(signal.confidence), 0.5),
                entry_timing=EntryTiming.NO_ACTION,
                target_weight_hint=None,
                holding_horizon_days=signal.holding_horizon_days,
                stop_loss_pct=signal.stop_loss_pct,
                take_profit_pct=signal.take_profit_pct,
                thesis=str(signal.thesis or "")[:280],
                metadata=metadata,
            )
        )

    return updated_signals, {
        "enabled": True,
        "reason": "ok",
        "veto_count": len(vetoed_tickers),
        "vetoed_tickers": vetoed_tickers,
    }


def _apply_native_long_quality_tier_veto(
    signals: list,
    *,
    allocator_config,
) -> tuple[list, dict[str, object]]:
    from tradingagents.signals import EntryTiming, Signal, SignalRating

    if not bool(getattr(allocator_config, "enable_native_long_quality_tier_veto", False)):
        return list(signals or []), {
            "enabled": False,
            "reason": "disabled",
            "veto_count": 0,
            "vetoed_tickers": [],
        }

    updated_signals = []
    vetoed_tickers: list[str] = []
    for signal in list(signals or []):
        metadata = dict(signal.metadata or {})
        if str(metadata.get("source", "") or "").strip().lower() != "portfolio_manager":
            updated_signals.append(signal)
            continue
        if signal.rating not in {SignalRating.BUY, SignalRating.OVERWEIGHT}:
            updated_signals.append(signal)
            continue
        if bool((metadata.get("flat_context_probe") or {}).get("used")):
            updated_signals.append(signal)
            continue
        if bool((metadata.get("adaptive_candidate_context") or {}).get("selected_external")) or bool(
            (metadata.get("adaptive_universe") or {}).get("selected_external")
        ):
            updated_signals.append(signal)
            continue
        if bool((metadata.get("cross_sectional_selection") or {}).get("promoted")):
            updated_signals.append(signal)
            continue

        native_quality = dict(metadata.get("native_long_quality", {}) or {})
        if not bool(native_quality.get("used")):
            updated_signals.append(signal)
            continue

        native_quality_tier = str(native_quality.get("tier", "") or "").strip().lower()
        native_quality_score = _optional_float(native_quality.get("score"))
        canonicalization = dict(metadata.get("canonicalization", {}) or {})
        raw_confidence = _optional_float(canonicalization.get("raw_confidence"))
        if raw_confidence is None:
            raw_confidence = _optional_float(signal.confidence)

        learning_context = dict(metadata.get("learning_context", {}) or {})
        preferred_direction = str(
            learning_context.get("preferred_direction", "") or ""
        ).strip().lower()
        long_case = dict(learning_context.get("long_case", {}) or {})
        short_case = dict(learning_context.get("short_case", {}) or {})
        long_probability = _optional_float(long_case.get("directional_success_probability"))
        short_probability = _optional_float(short_case.get("directional_success_probability"))
        long_expected_return = _optional_float(long_case.get("expected_return"))
        long_horizon_predictions = dict(long_case.get("horizon_predictions", {}) or {})
        max_long_horizon_return = max(
            [
                float(long_expected_return or 0.0),
                *[
                    float((payload or {}).get("expected_return", 0.0) or 0.0)
                    for payload in long_horizon_predictions.values()
                ],
            ],
            default=float(long_expected_return or 0.0),
        )

        neutral_below_deployable_floor = (
            native_quality_tier == "neutral"
            and (
                native_quality_score is None
                or float(native_quality_score) < 0.035
                or raw_confidence is None
                or float(raw_confidence) < 0.72
                or preferred_direction != "long"
                or long_probability is None
                or float(long_probability) < 0.55
                or long_expected_return is None
                or float(long_expected_return) < 0.01
                or float(max_long_horizon_return) < 0.03
                or (
                    short_probability is not None
                    and long_probability is not None
                    and float(short_probability) > float(long_probability) - 0.08
                )
            )
        )
        if native_quality_tier not in {"fragile", "neutral"} or not (
            native_quality_tier == "fragile" or neutral_below_deployable_floor
        ):
            updated_signals.append(signal)
            continue

        metadata["native_long_quality_tier_veto"] = {
            "applied": True,
            "reason": (
                "fragile_native_long_quality_tier"
                if native_quality_tier == "fragile"
                else "neutral_native_long_below_deployable_floor"
            ),
            "tier": native_quality.get("tier"),
            "score": None if native_quality_score is None else round(float(native_quality_score), 6),
            "raw_confidence": None if raw_confidence is None else round(float(raw_confidence), 6),
            "preferred_direction": preferred_direction or None,
            "long_directional_probability": (
                None if long_probability is None else round(float(long_probability), 6)
            ),
            "short_directional_probability": (
                None if short_probability is None else round(float(short_probability), 6)
            ),
            "long_expected_return": (
                None if long_expected_return is None else round(float(long_expected_return), 6)
            ),
            "max_long_horizon_return": round(float(max_long_horizon_return), 6),
            "deployable_floor": {
                "applied": neutral_below_deployable_floor,
                "min_score": 0.035,
                "min_raw_confidence": 0.72,
                "required_preferred_direction": "long",
                "min_long_directional_probability": 0.55,
                "min_long_expected_return": 0.01,
                "min_max_long_horizon_return": 0.03,
                "max_short_probability_gap_vs_long": -0.08,
            },
        }
        vetoed_tickers.append(signal.ticker)
        updated_signals.append(
            Signal(
                ticker=signal.ticker,
                rating=SignalRating.HOLD,
                confidence=min(float(signal.confidence), 0.5),
                entry_timing=EntryTiming.NO_ACTION,
                target_weight_hint=None,
                holding_horizon_days=signal.holding_horizon_days,
                stop_loss_pct=signal.stop_loss_pct,
                take_profit_pct=signal.take_profit_pct,
                thesis=str(signal.thesis or "")[:280],
                metadata=metadata,
            )
        )

    return updated_signals, {
        "enabled": True,
        "reason": "ok",
        "veto_count": len(vetoed_tickers),
        "vetoed_tickers": vetoed_tickers,
    }


def _cross_sectional_long_selection_from_signals(
    signals: list,
    *,
    allocator_config,
    signal_mode: str | None = None,
) -> tuple[list, dict[str, object]]:
    from tradingagents.signals import EntryTiming, Signal, SignalRating

    normalized_signal_mode = str(signal_mode or "hybrid").strip().lower()
    if normalized_signal_mode == "fallback_only":
        return list(signals or []), {
            "enabled": False,
            "reason": "fallback_only_mode",
            "candidate_count": 0,
            "promotion_count": 0,
            "promoted_tickers": [],
        }

    signals = list(signals or [])
    if not signals:
        return [], {
            "enabled": False,
            "reason": "no_signals",
            "candidate_count": 0,
            "promotion_count": 0,
            "promoted_tickers": [],
        }

    blocked_sources = {"fallback_rule", "inverse_etf_hedge"}
    inverse_hedge_ticker = str(
        getattr(allocator_config, "inverse_hedge_ticker", "") or ""
    ).strip().upper()
    buyish_ratings = {SignalRating.BUY, SignalRating.OVERWEIGHT}
    desired_actionable_longs = min(
        max(1, min(int(getattr(allocator_config, "max_positions", 1) or 1), 3)),
        len(signals),
    )

    ranked_entries: list[dict[str, object]] = []
    rating_bias = {
        SignalRating.BUY: 0.0015,
        SignalRating.OVERWEIGHT: 0.0008,
        SignalRating.HOLD: 0.0,
        SignalRating.UNDERWEIGHT: -0.0008,
        SignalRating.SELL: -0.003,
    }

    for signal in signals:
        metadata = dict(signal.metadata or {})
        source = str(metadata.get("source", "unknown") or "unknown").strip().lower()
        learning_context = dict(metadata.get("learning_context", {}) or {})
        learning_prediction = dict(metadata.get("learning_prediction", {}) or {})
        runtime_context = dict(metadata.get("learning_runtime_context", {}) or {})
        feature_snapshot = dict(runtime_context.get("feature_snapshot", {}) or {})
        adaptive_meta = dict(metadata.get("adaptive_universe", {}) or {})
        long_case = dict(learning_context.get("long_case", {}) or {})
        short_case = dict(learning_context.get("short_case", {}) or {})
        preferred_direction = str(
            learning_context.get("preferred_direction", "unknown") or "unknown"
        ).strip().lower()
        adaptive_external = bool(adaptive_meta.get("selected_external"))
        adaptive_rank_raw = adaptive_meta.get("selected_rank")
        try:
            adaptive_rank = int(adaptive_rank_raw) if adaptive_rank_raw is not None else None
        except (TypeError, ValueError):
            adaptive_rank = None
        adaptive_score = _optional_float(adaptive_meta.get("score"))
        market_regime = str(runtime_context.get("market_regime", "") or "").strip().lower()
        distance_from_high_20 = _optional_float(
            feature_snapshot.get("distance_from_high_20", adaptive_meta.get("distance_from_high_20"))
        )
        return_5d = _optional_float(
            feature_snapshot.get("return_5d", adaptive_meta.get("return_5d"))
        )
        return_10d = _optional_float(
            feature_snapshot.get("return_10d", adaptive_meta.get("return_10d"))
        )
        return_20d = _optional_float(
            feature_snapshot.get("return_20d", adaptive_meta.get("return_20d"))
        )
        ma_gap_5_20 = _optional_float(feature_snapshot.get("ma_gap_5_20"))
        ma_gap_20_60 = _optional_float(feature_snapshot.get("ma_gap_20_60"))
        volatility_20 = _optional_float(
            feature_snapshot.get("volatility_20", adaptive_meta.get("volatility_20"))
        )
        canonicalization = dict(metadata.get("canonicalization", {}) or {})
        raw_confidence = _optional_float(canonicalization.get("raw_confidence"))
        prediction_expected_return = _optional_float(learning_prediction.get("expected_return"))

        long_probability = _optional_float(long_case.get("directional_success_probability"))
        long_expected_return = _optional_float(long_case.get("expected_return"))
        long_horizon_predictions = dict(long_case.get("horizon_predictions", {}) or {})
        max_long_horizon_return = max(
            [
                float(long_expected_return or 0.0),
                *[
                    float((payload or {}).get("expected_return", 0.0) or 0.0)
                    for payload in long_horizon_predictions.values()
                ],
            ],
            default=float(long_expected_return or 0.0),
        )
        if signal.rating in buyish_ratings:
            if long_probability is None:
                long_probability = _optional_float(
                    learning_prediction.get("directional_success_probability")
                )
            if long_expected_return is None:
                long_expected_return = _optional_float(
                    learning_prediction.get("expected_return")
                )

        short_probability = _optional_float(short_case.get("directional_success_probability"))
        short_expected_return = _optional_float(short_case.get("expected_return"))
        long_edge = (
            0.0
            if long_probability is None or long_expected_return is None
            else max(float(long_probability), 0.0) * max(float(long_expected_return), 0.0)
        )
        short_edge = (
            0.0
            if short_probability is None or short_expected_return is None
            else max(float(short_probability), 0.0) * max(float(short_expected_return), 0.0)
        )
        directional_edge = long_edge - short_edge

        confidence_multiplier = 0.75 + (float(signal.confidence) * 0.35)
        direction_multiplier = 1.08 if preferred_direction == "long" else 0.72 if preferred_direction == "short" else 0.96 if preferred_direction == "flat" else 1.0
        source_multiplier = 1.05 if source == "portfolio_manager" else 0.9 if source == "unknown" else 1.0
        score = max(long_edge, 0.0) * confidence_multiplier * direction_multiplier * source_multiplier
        score += float(rating_bias.get(signal.rating, 0.0))
        if adaptive_external and adaptive_score is not None and adaptive_score > 0:
            score += min(float(adaptive_score), 0.4) * 0.06
            if adaptive_rank is not None and adaptive_rank <= 3:
                score += max(0, 4 - int(adaptive_rank)) * 0.0015
        selective_source_promotable = (
            bool(getattr(allocator_config, "enable_selective_source_long_promotion", False))
            and source == "portfolio_manager"
            and signal.rating == SignalRating.HOLD
            and preferred_direction == "flat"
            and raw_confidence is not None
            and float(raw_confidence) >= 0.68
            and prediction_expected_return is not None
            and float(prediction_expected_return) >= 0.01
            and max_long_horizon_return >= 0.03
            and short_probability is not None
            and float(short_probability) <= 0.45
        )
        flat_preferred_but_short_case_stronger = (
            source == "portfolio_manager"
            and signal.rating == SignalRating.HOLD
            and preferred_direction == "flat"
            and directional_edge < 0.0
        )
        bearish_probe_promotable = (
            bool(getattr(allocator_config, "enable_selective_source_long_promotion", False))
            and source == "portfolio_manager"
            and signal.rating == SignalRating.HOLD
            and preferred_direction == "short"
            and raw_confidence is not None
            and float(raw_confidence) >= 0.72
            and prediction_expected_return is not None
            and float(prediction_expected_return) >= 0.012
            and long_probability is not None
            and float(long_probability) >= 0.14
            and long_expected_return is not None
            and float(long_expected_return) >= 0.015
            and max_long_horizon_return >= 0.035
            and short_probability is not None
            and float(short_probability) <= 0.82
            and short_expected_return is not None
            and float(short_expected_return) <= max(float(long_expected_return) + 0.012, 0.03)
            and directional_edge >= -0.012
        )
        if selective_source_promotable:
            score += min(max(float(prediction_expected_return or 0.0), 0.0), 0.05) * 0.12
            score += min(max(float(max_long_horizon_return), 0.0), 0.08) * 0.08
            score += 0.0025
        if flat_preferred_but_short_case_stronger:
            score -= 0.02
        if bearish_probe_promotable:
            score += min(max(float(prediction_expected_return or 0.0), 0.0), 0.05) * 0.14
            score += min(max(float(max_long_horizon_return), 0.0), 0.08) * 0.1
            score += 0.0028

        blocked_source = (
            source in blocked_sources
            or (inverse_hedge_ticker and signal.ticker == inverse_hedge_ticker)
        )
        strict_external_override_promotable = (
            adaptive_external
            and adaptive_score is not None
            and float(adaptive_score) >= 0.16
            and (adaptive_rank is None or int(adaptive_rank) <= 2)
            and long_probability is not None
            and long_expected_return is not None
            and float(long_probability) >= 0.5
            and float(long_expected_return) >= 0.006
            and directional_edge >= -0.001
            and preferred_direction != "short"
        )
        relaxed_external_override_promotable = (
            adaptive_external
            and source == "portfolio_manager"
            and adaptive_score is not None
            and float(adaptive_score) >= 0.24
            and (adaptive_rank is None or int(adaptive_rank) <= 2)
            and long_probability is not None
            and long_expected_return is not None
            and short_probability is not None
            and short_expected_return is not None
            and float(long_probability) >= 0.18
            and float(long_expected_return) >= 0.01
            and directional_edge >= 0.001
            and float(short_probability) <= float(long_probability) + 0.02
            and float(short_expected_return) <= max(float(long_expected_return) + 0.002, 0.006)
            and preferred_direction != "short"
            and distance_from_high_20 is not None
            and float(distance_from_high_20) <= -0.015
            and (return_10d is None or float(return_10d) <= 0.08)
            and (volatility_20 is None or float(volatility_20) <= 0.035)
        )
        capped_extended_external_promotable = (
            adaptive_external
            and source == "portfolio_manager"
            and adaptive_score is not None
            and float(adaptive_score) >= 0.24
            and (adaptive_rank is None or int(adaptive_rank) <= 1)
            and long_probability is not None
            and long_expected_return is not None
            and short_probability is not None
            and short_expected_return is not None
            and float(long_probability) >= 0.14
            and float(long_expected_return) >= 0.02
            and directional_edge >= 0.0
            and float(short_probability) <= float(long_probability) + 0.03
            and float(short_expected_return) <= max(float(long_expected_return) + 0.008, 0.012)
            and preferred_direction != "short"
            and (
                (distance_from_high_20 is not None and float(distance_from_high_20) > -0.015)
                or (return_10d is not None and float(return_10d) >= 0.10)
            )
            and (volatility_20 is None or float(volatility_20) <= 0.035)
        )
        external_override_promotable = (
            strict_external_override_promotable
            or relaxed_external_override_promotable
            or capped_extended_external_promotable
        )
        promotable = (
            not blocked_source
            and signal.rating != SignalRating.SELL
            and not flat_preferred_but_short_case_stronger
            and (
                external_override_promotable
                or selective_source_promotable
                or bearish_probe_promotable
                or (
                    long_probability is not None
                    and long_expected_return is not None
                    and float(long_probability)
                    >= (0.57 if signal.rating == SignalRating.UNDERWEIGHT else 0.55)
                    and float(long_expected_return)
                    >= (0.014 if signal.rating == SignalRating.UNDERWEIGHT else 0.01)
                    and directional_edge
                    >= (0.008 if signal.rating == SignalRating.UNDERWEIGHT else 0.006)
                    and preferred_direction != "short"
                )
            )
        )

        ranked_entries.append(
            {
                "signal": signal,
                "ticker": signal.ticker,
                "source": source,
                "score": score,
                "promotable": promotable,
                "blocked_source": blocked_source,
                "preferred_direction": preferred_direction,
                "long_probability": long_probability,
                "long_expected_return": long_expected_return,
                "directional_edge": directional_edge,
                "original_rating": signal.rating.value,
                "adaptive_external": adaptive_external,
                "adaptive_rank": adaptive_rank,
                "adaptive_score": adaptive_score,
                "external_override_promotable": external_override_promotable,
                "selective_source_promotable": selective_source_promotable,
                "bearish_probe_promotable": bearish_probe_promotable,
                "raw_confidence": raw_confidence,
                "prediction_expected_return": prediction_expected_return,
                "max_long_horizon_return": round(float(max_long_horizon_return), 6),
                "extended_external_capped": capped_extended_external_promotable
                and not (strict_external_override_promotable or relaxed_external_override_promotable),
            }
        )

    if not ranked_entries:
        return signals, {
            "enabled": False,
            "reason": "no_ranked_entries",
            "candidate_count": 0,
            "promotion_count": 0,
            "promoted_tickers": [],
        }

    ranked_entries.sort(key=lambda item: (-float(item["score"]), item["ticker"]))
    actionable_longs_before = sum(
        1
        for item in ranked_entries
        if not bool(item["blocked_source"])
        and item["signal"].rating in buyish_ratings
    )
    promotion_slots = max(0, desired_actionable_longs - actionable_longs_before)
    promotable_entries = [
        item
        for item in ranked_entries
        if bool(item["promotable"]) and item["signal"].rating not in buyish_ratings
    ]
    top_promotable_score = (
        float(promotable_entries[0]["score"])
        if promotable_entries
        else None
    )

    promoted_tickers: list[str] = []
    for item in promotable_entries:
        if len(promoted_tickers) >= promotion_slots:
            break
        if (
            top_promotable_score is not None
            and top_promotable_score > 0
            and float(item["score"]) < (top_promotable_score * 0.55)
            and not bool(item.get("adaptive_external"))
        ):
            continue
        promoted_tickers.append(str(item["ticker"]))

    promoted_set = set(promoted_tickers)
    updated_signals: list[Signal] = []
    final_rating_by_ticker: dict[str, str] = {}
    rank_by_ticker = {
        str(item["ticker"]): index
        for index, item in enumerate(ranked_entries, start=1)
    }
    entry_by_ticker = {
        str(item["ticker"]): item
        for item in ranked_entries
    }

    for signal in signals:
        entry = entry_by_ticker.get(signal.ticker)
        if entry is None:
            updated_signals.append(signal)
            final_rating_by_ticker[signal.ticker] = signal.rating.value
            continue

        metadata = dict(signal.metadata or {})
        selection_meta = {
            "enabled": True,
            "rank": rank_by_ticker[signal.ticker],
            "score": round(float(entry["score"]), 6),
            "source": entry["source"],
            "promotable": bool(entry["promotable"]),
            "promoted": signal.ticker in promoted_set,
            "blocked_source": bool(entry["blocked_source"]),
            "preferred_direction": entry["preferred_direction"],
            "adaptive_external": bool(entry.get("adaptive_external")),
            "adaptive_rank": entry.get("adaptive_rank"),
            "adaptive_score": (
                None
                if entry.get("adaptive_score") is None
                else round(float(entry["adaptive_score"]), 6)
            ),
            "external_override_promotable": bool(entry.get("external_override_promotable")),
            "selective_source_promotable": bool(entry.get("selective_source_promotable")),
            "bearish_probe_promotable": bool(entry.get("bearish_probe_promotable")),
            "raw_confidence": (
                None
                if entry.get("raw_confidence") is None
                else round(float(entry["raw_confidence"]), 6)
            ),
            "prediction_expected_return": (
                None
                if entry.get("prediction_expected_return") is None
                else round(float(entry["prediction_expected_return"]), 6)
            ),
            "max_long_horizon_return": round(float(entry.get("max_long_horizon_return") or 0.0), 6),
            "extended_external_capped": bool(entry.get("extended_external_capped")),
            "long_directional_probability": (
                None
                if entry["long_probability"] is None
                else round(float(entry["long_probability"]), 6)
            ),
            "long_expected_return": (
                None
                if entry["long_expected_return"] is None
                else round(float(entry["long_expected_return"]), 6)
            ),
            "directional_edge": round(float(entry["directional_edge"]), 6),
            "original_rating": signal.rating.value,
        }

        if signal.ticker not in promoted_set:
            metadata["cross_sectional_selection"] = selection_meta
            updated_signals.append(
                Signal(
                    ticker=signal.ticker,
                    rating=signal.rating,
                    confidence=signal.confidence,
                    entry_timing=signal.entry_timing,
                    target_weight_hint=signal.target_weight_hint,
                    holding_horizon_days=signal.holding_horizon_days,
                    stop_loss_pct=signal.stop_loss_pct,
                    take_profit_pct=signal.take_profit_pct,
                    thesis=signal.thesis,
                    metadata=metadata,
                )
            )
            final_rating_by_ticker[signal.ticker] = signal.rating.value
            continue

        blended_confidence = max(
            float(signal.confidence),
            min(
                0.82,
                max(
                    float(getattr(allocator_config, "min_confidence", 0.55) or 0.55) + 0.03,
                    (float(signal.confidence) * 0.55)
                    + (float(entry["long_probability"] or 0.55) * 0.45),
                ),
            ),
        )
        if bool(entry.get("selective_source_promotable")):
            blended_confidence = min(
                0.76,
                max(
                    blended_confidence,
                    float(entry.get("raw_confidence") or signal.confidence),
                    0.62,
                ),
            )
            promoted_weight_hint = min(
                float(getattr(allocator_config, "max_position_weight", 0.15) or 0.15),
                max(
                    float(signal.target_weight_hint or 0.0),
                    float(
                        getattr(
                            allocator_config,
                            "selective_source_long_promotion_target_weight",
                            0.03,
                        )
                        or 0.03
                    ),
                ),
            )
            position_action_hint = "full"
        elif bool(entry.get("bearish_probe_promotable")):
            blended_confidence = min(
                0.73,
                max(
                    blended_confidence,
                    float(entry.get("raw_confidence") or signal.confidence),
                    0.64,
                ),
            )
            promoted_weight_hint = min(
                float(getattr(allocator_config, "max_position_weight", 0.15) or 0.15),
                max(
                    float(signal.target_weight_hint or 0.0),
                    min(
                        0.03,
                        float(
                            getattr(
                                allocator_config,
                                "selective_source_long_promotion_target_weight",
                                0.03,
                            )
                            or 0.03
                        ),
                    ),
                ),
            )
            position_action_hint = "probe"
        else:
            promoted_weight_hint = min(
                float(getattr(allocator_config, "max_position_weight", 0.15) or 0.15),
                max(
                    float(signal.target_weight_hint or 0.0),
                    max(
                        0.04,
                        float(getattr(allocator_config, "max_position_weight", 0.15) or 0.15) * 0.4,
                    ),
                ),
            )
            position_action_hint = "full"
        if bool(entry.get("extended_external_capped")):
            promoted_weight_hint = min(promoted_weight_hint, 0.025)
            blended_confidence = min(max(blended_confidence, 0.66), 0.67)
            position_action_hint = "probe"
        if position_action_hint == "probe":
            promoted_holding_horizon_days = 3
            promoted_stop_loss_pct = 0.025
            promoted_take_profit_pct = 0.06
        else:
            promoted_holding_horizon_days = 5
            promoted_stop_loss_pct = 0.03
            promoted_take_profit_pct = 0.08
        selection_meta["final_rating"] = SignalRating.OVERWEIGHT.value
        selection_meta["promoted_confidence"] = round(blended_confidence, 6)
        selection_meta["promoted_target_weight_hint"] = round(promoted_weight_hint, 6)
        selection_meta["position_action_hint"] = position_action_hint
        selection_meta["exit_profile"] = {
            "holding_horizon_days": promoted_holding_horizon_days,
            "stop_loss_pct": round(promoted_stop_loss_pct, 6),
            "take_profit_pct": round(promoted_take_profit_pct, 6),
        }
        metadata["position_action_hint"] = position_action_hint
        metadata["cross_sectional_selection"] = selection_meta
        thesis = str(signal.thesis or "").strip()
        if position_action_hint == "probe":
            promoted_thesis = (
                thesis
                if "cross-sectional" in thesis.lower() and "probe" in thesis.lower()
                else (
                    f"{thesis} Cross-sectional selection opened a controlled probe long despite a defensive regime."
                    if thesis
                    else "Cross-sectional selection opened a controlled probe long despite a defensive regime."
                )
            )
        else:
            promoted_thesis = (
                thesis
                if "cross-sectional" in thesis.lower()
                else (
                    f"{thesis} Cross-sectional selection promoted this name into the same-day long slate."
                    if thesis
                    else "Cross-sectional selection promoted this name into the same-day long slate."
                )
            )
        updated_signals.append(
            Signal(
                ticker=signal.ticker,
                rating=SignalRating.OVERWEIGHT,
                confidence=round(max(0.0, min(blended_confidence, 1.0)), 6),
                entry_timing=EntryTiming.NEXT_OPEN,
                target_weight_hint=round(max(0.0, min(promoted_weight_hint, 1.0)), 6),
                holding_horizon_days=promoted_holding_horizon_days,
                stop_loss_pct=promoted_stop_loss_pct,
                take_profit_pct=promoted_take_profit_pct,
                thesis=promoted_thesis[:280],
                metadata=metadata,
            )
        )
        final_rating_by_ticker[signal.ticker] = SignalRating.OVERWEIGHT.value

    actionable_longs_after = sum(
        1
        for signal in updated_signals
        if signal.ticker != inverse_hedge_ticker and signal.rating in buyish_ratings
    )

    return updated_signals, {
        "enabled": True,
        "reason": "ok",
        "candidate_count": len(ranked_entries),
        "desired_actionable_longs": desired_actionable_longs,
        "actionable_longs_before": actionable_longs_before,
        "actionable_longs_after": actionable_longs_after,
        "promotion_slots_requested": promotion_slots,
        "promotion_count": len(promoted_tickers),
        "promoted_tickers": promoted_tickers,
        "top_ranked": [
            {
                "ticker": item["ticker"],
                "source": item["source"],
                "score": round(float(item["score"]), 6),
                "promotable": bool(item["promotable"]),
                "promoted": str(item["ticker"]) in promoted_set,
                "original_rating": item["original_rating"],
                "final_rating": final_rating_by_ticker.get(
                    str(item["ticker"]),
                    str(item["original_rating"]),
                ),
                "adaptive_external": bool(item.get("adaptive_external")),
                "adaptive_rank": item.get("adaptive_rank"),
                "adaptive_score": (
                    None
                    if item.get("adaptive_score") is None
                    else round(float(item["adaptive_score"]), 6)
                ),
                "external_override_promotable": bool(item.get("external_override_promotable")),
                "preferred_direction": item["preferred_direction"],
                "long_directional_probability": (
                    None
                    if item["long_probability"] is None
                    else round(float(item["long_probability"]), 6)
                ),
                "long_expected_return": (
                    None
                    if item["long_expected_return"] is None
                    else round(float(item["long_expected_return"]), 6)
                ),
                "directional_edge": round(float(item["directional_edge"]), 6),
            }
            for item in ranked_entries[:5]
        ],
    }


def _aggregate_learning_runtime_summary(
    learning_runtimes: list[dict[str, object]],
    *,
    refresh: dict[str, object] | None = None,
) -> dict[str, object]:
    suppressor_reason_counts: Counter[str] = Counter()
    suppressed_source_counts: Counter[str] = Counter()
    overlay_applied_count = 0
    suppressed_count = 0
    fallback_suppressed_count = 0
    suppressed_run_count = 0

    for item in list(learning_runtimes or []):
        suppressor_summary = dict(item.get("suppressor_summary", {}) or {})
        overlay_applied_count += int(suppressor_summary.get("overlay_applied_count", 0) or 0)
        run_suppressed_count = int(suppressor_summary.get("suppressed_count", 0) or 0)
        suppressed_count += run_suppressed_count
        fallback_suppressed_count += int(suppressor_summary.get("fallback_suppressed_count", 0) or 0)
        if run_suppressed_count > 0:
            suppressed_run_count += 1
        for key, value in dict(suppressor_summary.get("suppressor_reason_counts", {}) or {}).items():
            suppressor_reason_counts[str(key)] += int(value or 0)
        for key, value in dict(suppressor_summary.get("suppressed_source_counts", {}) or {}).items():
            suppressed_source_counts[str(key)] += int(value or 0)

    return {
        "model_loaded_runs": sum(1 for item in learning_runtimes if item.get("model_loaded")),
        "recorded_count": sum(int(item.get("recorded_count", 0) or 0) for item in learning_runtimes),
        "prediction_count": sum(int(item.get("prediction_count", 0) or 0) for item in learning_runtimes),
        "adjusted_count": sum(int(item.get("adjusted_count", 0) or 0) for item in learning_runtimes),
        "suppressor_summary": {
            "overlay_applied_count": overlay_applied_count,
            "suppressed_count": suppressed_count,
            "suppressed_run_count": suppressed_run_count,
            "suppressed_ratio": (
                0.0 if overlay_applied_count <= 0 else round(suppressed_count / overlay_applied_count, 6)
            ),
            "fallback_suppressed_count": fallback_suppressed_count,
            "suppressed_source_counts": dict(sorted(suppressed_source_counts.items())),
            "suppressor_reason_counts": dict(sorted(suppressor_reason_counts.items())),
        },
        "refresh": refresh,
    }


def _apply_learning_risk_controls(base_config, control_state: dict[str, object]):
    from tradingagents.portfolio import AllocationConfig

    scale = float(control_state.get("risk_scale", 1.0) or 1.0)
    confidence_floor = control_state.get("confidence_floor")
    max_positions = max(1, int(round(base_config.max_positions * scale)))
    max_weight = max(0.03, min(base_config.max_position_weight, base_config.max_position_weight * scale))
    total_exposure = max(0.2, min(base_config.total_long_exposure, base_config.total_long_exposure * scale))
    min_confidence = base_config.min_confidence
    if confidence_floor is not None:
        confidence_floor_value = float(confidence_floor)
        min_confidence = max(
            min_confidence,
            min(confidence_floor_value, float(base_config.min_confidence) + 0.02),
        )
    return AllocationConfig(
        max_positions=max_positions,
        max_position_weight=max_weight,
        total_long_exposure=total_exposure,
        min_confidence=min_confidence,
        min_rebalance_weight_delta=base_config.min_rebalance_weight_delta,
        probe_min_rebalance_weight_delta=base_config.probe_min_rebalance_weight_delta,
        flat_context_probe_target_weight_floor=base_config.flat_context_probe_target_weight_floor,
        strong_flat_context_probe_target_weight_floor=base_config.strong_flat_context_probe_target_weight_floor,
        enable_selective_hold_upgrade=base_config.enable_selective_hold_upgrade,
        selective_hold_upgrade_target_weight=base_config.selective_hold_upgrade_target_weight,
        enable_selective_source_long_promotion=base_config.enable_selective_source_long_promotion,
        selective_source_long_promotion_target_weight=base_config.selective_source_long_promotion_target_weight,
        enable_native_long_quality_veto=base_config.enable_native_long_quality_veto,
        native_long_quality_veto_prediction_expected_return_max=base_config.native_long_quality_veto_prediction_expected_return_max,
        native_long_quality_veto_long_expected_return_max=base_config.native_long_quality_veto_long_expected_return_max,
        native_long_quality_veto_long_h10_expected_return_max=base_config.native_long_quality_veto_long_h10_expected_return_max,
        native_long_quality_veto_short_h10_expected_return_max=base_config.native_long_quality_veto_short_h10_expected_return_max,
        native_long_quality_veto_prediction_probability_max=base_config.native_long_quality_veto_prediction_probability_max,
        native_long_quality_veto_flat_long_probability_max=base_config.native_long_quality_veto_flat_long_probability_max,
        native_long_quality_veto_flat_probability_edge_max=base_config.native_long_quality_veto_flat_probability_edge_max,
        native_long_quality_veto_flat_expected_return_edge_max=base_config.native_long_quality_veto_flat_expected_return_edge_max,
        native_long_quality_veto_flat_short_h10_edge_max=base_config.native_long_quality_veto_flat_short_h10_edge_max,
        enable_native_long_quality_tier_veto=base_config.enable_native_long_quality_tier_veto,
        min_expected_edge=base_config.min_expected_edge,
        base_transaction_cost_bps=base_config.base_transaction_cost_bps,
        fallback_additional_cost_bps=base_config.fallback_additional_cost_bps,
        min_avg_dollar_volume=base_config.min_avg_dollar_volume,
        volatility_target=base_config.volatility_target,
        correlation_threshold=base_config.correlation_threshold,
        correlation_penalty_strength=base_config.correlation_penalty_strength,
        min_correlation_multiplier=base_config.min_correlation_multiplier,
        enable_inverse_etf_hedge=base_config.enable_inverse_etf_hedge,
        inverse_hedge_ticker=base_config.inverse_hedge_ticker,
        max_inverse_hedge_weight=base_config.max_inverse_hedge_weight,
        inverse_hedge_trigger_score=base_config.inverse_hedge_trigger_score,
        inverse_hedge_trigger_ratio=base_config.inverse_hedge_trigger_ratio,
        enable_hold_pilot_positions=base_config.enable_hold_pilot_positions,
        hold_pilot_target_weight=base_config.hold_pilot_target_weight,
        hold_pilot_probability_threshold=base_config.hold_pilot_probability_threshold,
        hold_pilot_expected_return_threshold=base_config.hold_pilot_expected_return_threshold,
        hold_pilot_confidence_relaxation=base_config.hold_pilot_confidence_relaxation,
        enable_buyish_confidence_relief=base_config.enable_buyish_confidence_relief,
        buyish_confidence_relief_weight_cap=base_config.buyish_confidence_relief_weight_cap,
        buyish_confidence_relief_threshold=base_config.buyish_confidence_relief_threshold,
        buyish_confidence_relief_probability_threshold=base_config.buyish_confidence_relief_probability_threshold,
        buyish_confidence_relief_expected_return_threshold=base_config.buyish_confidence_relief_expected_return_threshold,
        buyish_confidence_relief_min_net_edge=base_config.buyish_confidence_relief_min_net_edge,
        enable_single_name_short_probe=base_config.enable_single_name_short_probe,
        total_short_exposure=base_config.total_short_exposure,
        max_short_positions=base_config.max_short_positions,
        max_short_probe_weight=base_config.max_short_probe_weight,
        short_probe_probability_threshold=base_config.short_probe_probability_threshold,
        short_probe_expected_return_threshold=base_config.short_probe_expected_return_threshold,
        short_probe_confidence_floor=base_config.short_probe_confidence_floor,
        short_probe_min_net_edge=base_config.short_probe_min_net_edge,
        rating_base_weights=dict(base_config.rating_base_weights),
    )


def _daily_benchmark_return(
    historical_provider,
    *,
    trade_date: str,
    benchmark_ticker: str = "SPY",
) -> float | None:
    try:
        previous_bar = historical_provider.get_latest_bar_on_or_before(
            benchmark_ticker,
            previous_calendar_date(trade_date),
        )
        current_bar = historical_provider.get_latest_bar_on_or_before(
            benchmark_ticker,
            trade_date,
        )
    except Exception:
        return None
    previous_close = None if previous_bar is None else previous_bar.get("close")
    current_close = None if current_bar is None else current_bar.get("close")
    if previous_close is None or current_close is None:
        return None
    previous_close = float(previous_close)
    current_close = float(current_close)
    if previous_close <= 0:
        return None
    return (current_close / previous_close) - 1.0


def _build_batch_accounting_summary(
    *,
    equity_curve: list[dict[str, object]],
    performance: object | None,
    turnover_summary: dict[str, object],
) -> dict[str, object]:
    if not equity_curve:
        return {
            "opening_nav": None,
            "closing_nav": None,
            "account_nav_total_return": None,
            "after_cost_total_return": None,
            "benchmark_total_return": None,
            "excess_total_return": None,
            "realized_pnl_total": None,
            "unrealized_pnl_final": None,
            "fees_paid_total": None,
            "weighted_avg_slippage_bps": turnover_summary.get("weighted_avg_slippage_bps"),
        }
    opening = dict(equity_curve[0] or {})
    closing = dict(equity_curve[-1] or {})
    opening_nav = float(opening.get("nav", 0.0) or 0.0)
    closing_nav = float(closing.get("nav", 0.0) or 0.0)
    return {
        "start_date": opening.get("snapshot_date"),
        "end_date": closing.get("snapshot_date"),
        "opening_nav": round(opening_nav, 6),
        "closing_nav": round(closing_nav, 6),
        "account_nav_total_return": (
            None if opening_nav <= 0 else round((closing_nav / opening_nav) - 1.0, 6)
        ),
        "after_cost_total_return": (
            None if performance is None else round(float(getattr(performance, "total_return", 0.0) or 0.0), 6)
        ),
        "benchmark_total_return": (
            None if performance is None else round(float(getattr(performance, "benchmark_total_return", 0.0) or 0.0), 6)
        ),
        "excess_total_return": (
            None if performance is None else round(float(getattr(performance, "excess_total_return", 0.0) or 0.0), 6)
        ),
        "realized_pnl_total": round(float(closing.get("realized_pnl", 0.0) or 0.0), 6),
        "unrealized_pnl_final": round(float(closing.get("unrealized_pnl", 0.0) or 0.0), 6),
        "fees_paid_total": round(float(closing.get("fees_paid", 0.0) or 0.0), 6),
        "weighted_avg_slippage_bps": (
            None
            if turnover_summary.get("weighted_avg_slippage_bps") is None
            else round(float(turnover_summary.get("weighted_avg_slippage_bps") or 0.0), 6)
        ),
    }


def _apply_learning_alert_gate(
    readiness_gate: dict[str, object],
    learning_control_state: dict[str, object],
) -> dict[str, object]:
    hard_alerts = list(learning_control_state.get("hard_block_learning_alerts", []) or [])
    if not hard_alerts:
        return {
            **readiness_gate,
            "learning_alert_blocked": False,
            "learning_alerts": learning_control_state.get("alerts", []),
        }

    return {
        **readiness_gate,
        "passed": False if readiness_gate.get("passed") is not False else False,
        "required_for_real_orders": True,
        "real_order_submission_allowed": False,
        "learning_alert_blocked": True,
        "learning_alerts": learning_control_state.get("alerts", []),
        "failed_checks": [
            *list(readiness_gate.get("failed_checks", []) or []),
            "learning_alerts",
        ],
    }


def _build_learning_kill_switch_state(
    learning_control_state: dict[str, object],
) -> dict[str, object]:
    risk_scale = float(learning_control_state.get("risk_scale", 1.0) or 1.0)
    hard_alerts = list(learning_control_state.get("hard_block_learning_alerts", []) or [])
    reasons = list(learning_control_state.get("reasons", []) or [])
    severe_reasons = [
        reason for reason in reasons if reason in _LEARNING_KILL_SWITCH_REASON_KEYS
    ]
    risk_scale_below_floor = (
        risk_scale <= _LEARNING_GLOBAL_HALT_RISK_SCALE_FLOOR and bool(severe_reasons)
    )
    kill_switch_active = bool(hard_alerts) or risk_scale_below_floor
    kill_reasons = list(reasons)
    if hard_alerts:
        kill_reasons.extend(
            [f"learning_alert::{item.get('key', 'unknown')}" for item in hard_alerts]
        )
    if risk_scale_below_floor:
        kill_reasons.append("risk_scale_below_floor")
    return {
        "active": kill_switch_active,
        "risk_scale": risk_scale,
        "reasons": list(dict.fromkeys(kill_reasons)),
        "alerts": list(learning_control_state.get("alerts", []) or []),
    }


def _merge_live_mode_override_into_kill_switch(
    kill_switch_state: dict[str, object],
    live_mode_override: dict[str, object],
) -> dict[str, object]:
    if not live_mode_override.get("active"):
        return kill_switch_state
    return {
        **kill_switch_state,
        "active": True,
        "reasons": list(
            dict.fromkeys(
                [
                    *list(kill_switch_state.get("reasons", []) or []),
                    "automation_live_mode_override",
                    *list(live_mode_override.get("blockers", []) or []),
                ]
            )
        ),
        "mode": live_mode_override.get("mode"),
        "override_path": live_mode_override.get("path"),
    }


def _apply_global_no_action_signals(
    signals: list,
    *,
    reason: str,
) -> list:
    from tradingagents.signals import EntryTiming, Signal, SignalRating

    adjusted = []
    for signal in list(signals or []):
        metadata = dict(signal.metadata)
        metadata["global_no_action"] = {
            "active": True,
            "reason": reason,
        }
        adjusted.append(
            Signal(
                ticker=signal.ticker,
                rating=SignalRating.HOLD,
                confidence=min(float(signal.confidence), 0.5),
                entry_timing=EntryTiming.NO_ACTION,
                target_weight_hint=None,
                holding_horizon_days=signal.holding_horizon_days,
                stop_loss_pct=signal.stop_loss_pct,
                take_profit_pct=signal.take_profit_pct,
                thesis=signal.thesis,
                metadata=metadata,
            )
        )
    return adjusted


def refresh_learning_artifacts(
    *,
    experience_db_path: str | Path | None = None,
    meta_model_path: str | Path | None = None,
    minimum_sample_count: int = 20,
    horizon_days: int | list[int] = 5,
    promotion_gate: LearningPromotionGateConfig | None = None,
) -> dict[str, object]:
    provider = _make_learning_historical_provider()
    return _refresh_learning_state(
        provider=provider,
        experience_db_path=experience_db_path,
        meta_model_path=meta_model_path,
        minimum_sample_count=minimum_sample_count,
        horizon_days=horizon_days,
        promotion_gate=promotion_gate,
    )


def make_graph_factory(
    *,
    historical_mode: bool = False,
    fast_mode: bool = False,
    selected_analysts: list[str] | None = None,
    config_overrides: dict | None = None,
):
    return _GraphFactoryCallable(
        historical_mode=historical_mode,
        fast_mode=fast_mode,
        selected_analysts=selected_analysts,
        config_overrides=config_overrides,
    )


def _normalize_fast_mode(value):
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "compressed"}:
            return "compressed"
        if lowered == "minimal":
            return "minimal"
        if lowered == "direct":
            return "direct"
        return False
    return "compressed" if value else False


def _comparison_fast_mode(value):
    normalized = _normalize_fast_mode(value)
    if normalized is False:
        return "compressed"
    return normalized


def _historical_primary_fast_mode(value):
    normalized = _normalize_fast_mode(value)
    if normalized == "compressed":
        return "minimal"
    return normalized


def _historical_primary_timeout_seconds(value):
    if value is None:
        return None
    timeout_seconds = int(value)
    if timeout_seconds <= 0:
        return timeout_seconds
    return max(timeout_seconds, 30)


def _experiments_root() -> Path:
    return _resolve_repo_path(DEFAULT_CONFIG.get("experiments_dir", "./experiments"))


def submit_graph_mode_compare_job(
    *,
    tickers: list[str],
    trade_dates: list[str],
    selected_analysts: list[str],
    optimized_mode: str,
    full_timeout_seconds: int,
    fast_timeout_seconds: int,
) -> dict:
    from tradingagents.experiments import CompareJobManager

    manager = CompareJobManager(_experiments_root())
    info = manager.submit(
        {
            "tickers": tickers,
            "trade_dates": trade_dates,
            "selected_analysts": selected_analysts,
            "optimized_mode": optimized_mode,
            "full_timeout_seconds": full_timeout_seconds,
            "fast_timeout_seconds": fast_timeout_seconds,
        }
    )
    return {
        "job_id": info.job_id,
        "job_dir": info.job_dir,
        "status": info.status.to_dict(),
    }


def get_graph_mode_compare_job_status(*, job_id: str) -> dict:
    from tradingagents.experiments import CompareJobManager

    manager = CompareJobManager(_experiments_root())
    status = manager.load_status(job_id)
    return status.to_dict()


def run_graph_mode_compare_job(*, job_dir: Path) -> dict:
    from tradingagents.experiments import CompareJobManager

    manager = CompareJobManager(_experiments_root())
    spec = json.loads((job_dir / "spec.json").read_text(encoding="utf-8"))
    manager.update_status(job_dir, state="running")
    try:
        result = run_graph_mode_compare(
            tickers=spec["tickers"],
            trade_dates=spec["trade_dates"],
            selected_analysts=spec["selected_analysts"],
            output_dir=job_dir,
            full_timeout_seconds=int(spec["full_timeout_seconds"]),
            fast_timeout_seconds=int(spec["fast_timeout_seconds"]),
            optimized_mode=spec["optimized_mode"],
        )
        manager.update_status(
            job_dir,
            state="completed",
            result_path=result["output_path"],
        )
        return result
    except Exception as exc:
        manager.update_status(job_dir, state="failed", error=str(exc))
        raise


def monitor_graph_mode_compare_job(
    *,
    job_id: str,
    poll_seconds: int,
    log_path: Path | None = None,
) -> dict:
    import time

    from tradingagents.experiments import CompareJobManager

    manager = CompareJobManager(_experiments_root())
    log_handle = None
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_handle = log_path.open("a", encoding="utf-8")

    def _emit(message: str) -> None:
        timestamp = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        line = f"[{timestamp}] {message}"
        print(line, flush=True)
        if log_handle is not None:
            log_handle.write(line + "\n")
            log_handle.flush()

    try:
        while True:
            status = manager.load_status(job_id)
            _emit(f"job_id={job_id} state={status.state} updated_at={status.updated_at_utc}")

            if status.state in {"completed", "failed"}:
                if status.result_path:
                    result_file = Path(status.result_path)
                    if not result_file.is_absolute():
                        result_file = _resolve_repo_path(result_file)
                    if result_file.exists():
                        payload = json.loads(result_file.read_text(encoding="utf-8"))
                        summary = payload.get("summary", {})
                        _emit(
                            "summary "
                            f"comparable={summary.get('comparable_cases')} "
                            f"exact={summary.get('exact_rating_agreement_rate')} "
                            f"direction={summary.get('direction_agreement_rate')} "
                            f"full_errors={summary.get('full_errors')} "
                            f"fast_errors={summary.get('fast_errors')} "
                            f"full_timeouts={summary.get('full_timeouts')} "
                            f"fast_timeouts={summary.get('fast_timeouts')}"
                        )
                if status.error:
                    _emit(f"terminal_error={status.error}")
                return status.to_dict()

            time.sleep(poll_seconds)
    finally:
        if log_handle is not None:
            log_handle.close()


def run_graph_mode_compare(
    *,
    tickers: list[str],
    trade_dates: list[str],
    selected_analysts: list[str],
    output_dir: Path,
    full_timeout_seconds: int,
    fast_timeout_seconds: int,
    optimized_mode: str = "compressed",
) -> dict:
    from tradingagents.experiments import GraphModeComparator

    optimized_mode = _comparison_fast_mode(optimized_mode)

    output_dir.mkdir(parents=True, exist_ok=True)
    comparator = GraphModeComparator(
        full_graph_factory=make_graph_factory(
            historical_mode=False,
            fast_mode=False,
            selected_analysts=selected_analysts,
        ),
        fast_graph_factory=make_graph_factory(
            historical_mode=False,
            fast_mode=optimized_mode,
            selected_analysts=selected_analysts,
        ),
        fast_mode_name=optimized_mode,
        full_timeout_seconds=full_timeout_seconds,
        fast_timeout_seconds=fast_timeout_seconds,
        preflight_check=lambda: validate_runtime_gateway_auth(
            allow_config_token=bool(os.getenv("TRADINGAGENTS_ALLOW_CONFIG_TOKEN"))
        ),
    )
    comparison = comparator.compare(
        tickers=tickers,
        trade_dates=trade_dates,
    )

    output_path = output_dir / "graph_mode_compare.json"
    output_path.write_text(__import__("json").dumps(comparison.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
    return {
        "comparison": comparison,
        "output_path": str(output_path.resolve()),
        "output_dir": str(output_dir.resolve()),
    }


def run_live_path_regression(
    *,
    tickers: list[str],
    trade_date: str,
    selected_analysts: list[str],
    output_dir: Path,
    timeout_seconds: int = 0,
) -> dict:
    from tradingagents.experiments import GraphModeComparator

    output_dir.mkdir(parents=True, exist_ok=True)
    comparator = GraphModeComparator(
        full_graph_factory=make_graph_factory(
            historical_mode=False,
            fast_mode=False,
            selected_analysts=selected_analysts,
            config_overrides={
                "enable_current_date_fast_analysts": False,
                "enable_current_date_investment_short_circuit": False,
                "enable_current_date_risk_short_circuit": False,
                "enable_current_date_independent_macro_news": True,
            },
        ),
        fast_graph_factory=make_graph_factory(
            historical_mode=False,
            fast_mode=False,
            selected_analysts=selected_analysts,
            config_overrides={
                "enable_current_date_fast_analysts": True,
                "enable_current_date_investment_short_circuit": True,
                "enable_current_date_risk_short_circuit": True,
                "enable_current_date_independent_macro_news": False,
            },
        ),
        fast_mode_name="optimized_live",
        full_timeout_seconds=timeout_seconds,
        fast_timeout_seconds=timeout_seconds,
        preflight_check=lambda: validate_runtime_gateway_auth(
            allow_config_token=bool(os.getenv("TRADINGAGENTS_ALLOW_CONFIG_TOKEN"))
        ),
    )
    comparison = comparator.compare(
        tickers=tickers,
        trade_dates=[trade_date],
    )
    payload = {
        "reference_mode_name": "strict_live_reference",
        "optimized_mode_name": "optimized_live",
        "reference_results": [result.to_dict() for result in comparison.full_results],
        "optimized_results": [result.to_dict() for result in comparison.fast_results],
        "summary": comparison.summary.to_dict(),
    }
    output_path = output_dir / "live_path_regression.json"
    output_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return {
        "comparison": comparison,
        "output_path": str(output_path.resolve()),
        "output_dir": str(output_dir.resolve()),
    }


def is_historical_trade_date(trade_date: str) -> bool:
    return is_historical_market_date(trade_date)


def previous_calendar_date(date_str: str) -> str:
    return (pd.Timestamp(date_str) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")


def summarize_signal_sources(signal_sources_by_date: list[dict[str, str]]) -> dict[str, int]:
    summary: dict[str, int] = {}
    for daily in signal_sources_by_date:
        for _ticker, source in daily.items():
            summary[source] = summary.get(source, 0) + 1
    return summary


def summarize_count_maps(count_maps: list[dict[str, int]]) -> dict[str, int]:
    summary: dict[str, int] = {}
    for mapping in count_maps:
        for key, value in mapping.items():
            summary[key] = summary.get(key, 0) + int(value)
    return summary


_EXECUTION_STAGE_KEYS = (
    "analyst_stage_duration_seconds",
    "investment_debate_duration_seconds",
    "trader_stage_duration_seconds",
    "risk_stage_duration_seconds",
    "total_duration_seconds",
)


def extract_execution_profiles(signal_metadata_by_ticker: dict[str, dict]) -> dict[str, dict]:
    profiles: dict[str, dict] = {}
    for ticker, metadata in (signal_metadata_by_ticker or {}).items():
        if not isinstance(metadata, dict):
            continue
        profile = metadata.get("execution_profile")
        if isinstance(profile, dict) and profile:
            profiles[ticker] = dict(profile)
    return profiles


def summarize_execution_profiles(execution_profiles_by_ticker: dict[str, dict]) -> dict[str, object]:
    if not execution_profiles_by_ticker:
        return {
            "tickers_with_profiles": 0,
            "avg_stage_duration_seconds": {},
            "max_stage_duration_seconds": {},
            "dominant_stage_by_ticker": {},
        }

    stage_values: dict[str, list[float]] = {}
    dominant_stage_by_ticker: dict[str, str] = {}
    for ticker, profile in execution_profiles_by_ticker.items():
        candidate_stages = []
        for key in _EXECUTION_STAGE_KEYS:
            value = profile.get(key)
            if value is None:
                continue
            numeric = float(value)
            stage_values.setdefault(key, []).append(numeric)
            if key != "total_duration_seconds":
                candidate_stages.append((key, numeric))
        if candidate_stages:
            dominant_stage_by_ticker[ticker] = max(candidate_stages, key=lambda item: item[1])[0]

    return {
        "tickers_with_profiles": len(execution_profiles_by_ticker),
        "avg_stage_duration_seconds": {
            key: round(sum(values) / len(values), 6)
            for key, values in stage_values.items()
        },
        "max_stage_duration_seconds": {
            key: round(max(values), 6)
            for key, values in stage_values.items()
        },
        "dominant_stage_by_ticker": dominant_stage_by_ticker,
    }


def summarize_prefetch_summaries(prefetch_summaries: list[dict[str, object]]) -> dict[str, object]:
    enabled_items = [
        summary
        for summary in prefetch_summaries
        if isinstance(summary, dict) and summary.get("enabled")
    ]
    if not enabled_items:
        return {
            "enabled_runs": 0,
            "total_task_count": 0,
            "total_completed_count": 0,
            "total_error_count": 0,
            "total_duration_seconds": 0.0,
        }

    return {
        "enabled_runs": len(enabled_items),
        "total_task_count": sum(int(item.get("task_count", 0) or 0) for item in enabled_items),
        "total_completed_count": sum(int(item.get("completed_count", 0) or 0) for item in enabled_items),
        "total_error_count": sum(int(item.get("error_count", 0) or 0) for item in enabled_items),
        "total_duration_seconds": round(
            sum(float(item.get("duration_seconds", 0.0) or 0.0) for item in enabled_items),
            6,
        ),
    }


def summarize_cross_sectional_selection(
    selection_summaries: list[dict[str, object]],
) -> dict[str, object]:
    enabled_items = [
        summary
        for summary in selection_summaries
        if isinstance(summary, dict) and summary.get("enabled")
    ]
    if not enabled_items:
        return {
            "enabled_days": 0,
            "days_with_promotions": 0,
            "total_promotion_count": 0,
            "avg_candidate_count": 0.0,
            "avg_actionable_longs_before": 0.0,
            "avg_actionable_longs_after": 0.0,
            "promoted_tickers": [],
            "promoted_ticker_counts": {},
        }

    promoted_ticker_counter: Counter[str] = Counter()
    days_with_promotions = 0
    total_promotion_count = 0
    for item in enabled_items:
        promotion_count = int(item.get("promotion_count", 0) or 0)
        total_promotion_count += promotion_count
        if promotion_count > 0:
            days_with_promotions += 1
        promoted_ticker_counter.update(
            str(ticker).strip().upper()
            for ticker in list(item.get("promoted_tickers", []) or [])
            if str(ticker).strip()
        )

    return {
        "enabled_days": len(enabled_items),
        "days_with_promotions": days_with_promotions,
        "promotion_day_ratio": round(days_with_promotions / len(enabled_items), 6),
        "total_promotion_count": total_promotion_count,
        "avg_candidate_count": round(
            sum(int(item.get("candidate_count", 0) or 0) for item in enabled_items)
            / len(enabled_items),
            6,
        ),
        "avg_actionable_longs_before": round(
            sum(
                int(item.get("actionable_longs_before", 0) or 0)
                for item in enabled_items
            )
            / len(enabled_items),
            6,
        ),
        "avg_actionable_longs_after": round(
            sum(
                int(item.get("actionable_longs_after", 0) or 0)
                for item in enabled_items
            )
            / len(enabled_items),
            6,
        ),
        "promoted_tickers": sorted(promoted_ticker_counter),
        "promoted_ticker_counts": dict(sorted(promoted_ticker_counter.items())),
    }


def _native_long_quality_summary_from_signals(signals: list) -> dict[str, object]:
    from tradingagents.signals import SignalRating

    tier_counts: Counter[str] = Counter()
    ticker_counts: Counter[str] = Counter()
    scores: list[float] = []
    buyish_count = 0
    for signal in list(signals or []):
        metadata = dict(getattr(signal, "metadata", {}) or {})
        quality = dict(metadata.get("native_long_quality", {}) or {})
        if not quality.get("used"):
            continue
        tier = str(quality.get("tier", "unknown") or "unknown").strip().lower()
        tier_counts[tier] += 1
        score_value = quality.get("score")
        if score_value is not None:
            scores.append(float(score_value))
        if getattr(signal, "rating", None) in {
            SignalRating.BUY,
            SignalRating.OVERWEIGHT,
        }:
            buyish_count += 1
            ticker_counts[str(getattr(signal, "ticker", "")).strip().upper()] += 1
    return {
        "used_count": sum(tier_counts.values()),
        "buyish_count": buyish_count,
        "tier_counts": dict(sorted(tier_counts.items())),
        "buyish_ticker_counts": dict(sorted(ticker_counts.items())),
        "avg_score": (0.0 if not scores else round(sum(scores) / len(scores), 6)),
        "max_score": (None if not scores else round(max(scores), 6)),
        "min_score": (None if not scores else round(min(scores), 6)),
    }


def summarize_native_long_quality(
    daily_summaries: list[dict[str, object]],
) -> dict[str, object]:
    enabled_items = [
        summary
        for summary in daily_summaries
        if isinstance(summary, dict) and int(summary.get("used_count", 0) or 0) > 0
    ]
    if not enabled_items:
        return {
            "enabled_days": 0,
            "days_with_buyish_quality": 0,
            "avg_buyish_count": 0.0,
            "tier_counts": {},
            "buyish_ticker_counts": {},
        }

    tier_counts = summarize_count_maps(
        [dict(item.get("tier_counts", {}) or {}) for item in enabled_items]
    )
    ticker_counts = summarize_count_maps(
        [dict(item.get("buyish_ticker_counts", {}) or {}) for item in enabled_items]
    )
    days_with_buyish_quality = sum(
        1 for item in enabled_items if int(item.get("buyish_count", 0) or 0) > 0
    )
    return {
        "enabled_days": len(enabled_items),
        "days_with_buyish_quality": days_with_buyish_quality,
        "avg_buyish_count": round(
            sum(int(item.get("buyish_count", 0) or 0) for item in enabled_items)
            / len(enabled_items),
            6,
        ),
        "tier_counts": dict(sorted(tier_counts.items())),
        "buyish_ticker_counts": dict(sorted(ticker_counts.items())),
        "avg_score": round(
            sum(float(item.get("avg_score", 0.0) or 0.0) for item in enabled_items)
            / len(enabled_items),
            6,
        ),
    }


def summarize_adaptive_universe(
    universe_summaries: list[dict[str, object]],
) -> dict[str, object]:
    enabled_items = [
        summary
        for summary in universe_summaries
        if isinstance(summary, dict) and summary.get("enabled")
    ]
    if not enabled_items:
        return {
            "enabled_days": 0,
            "days_with_external_expansion": 0,
            "avg_candidate_count": 0.0,
            "avg_selected_ticker_count": 0.0,
            "selected_external_ticker_counts": {},
            "selected_external_tickers": [],
        }

    external_counter: Counter[str] = Counter()
    days_with_external_expansion = 0
    for item in enabled_items:
        external = [
            str(ticker).strip().upper()
            for ticker in list(item.get("selected_external_tickers", []) or [])
            if str(ticker).strip()
        ]
        if external:
            days_with_external_expansion += 1
        external_counter.update(external)

    return {
        "enabled_days": len(enabled_items),
        "days_with_external_expansion": days_with_external_expansion,
        "external_expansion_day_ratio": round(
            days_with_external_expansion / len(enabled_items),
            6,
        ),
        "avg_candidate_count": round(
            sum(int(item.get("candidate_count", 0) or 0) for item in enabled_items)
            / len(enabled_items),
            6,
        ),
        "avg_selected_ticker_count": round(
            sum(len(list(item.get("selected_tickers", []) or [])) for item in enabled_items)
            / len(enabled_items),
            6,
        ),
        "selected_external_tickers": sorted(external_counter),
        "selected_external_ticker_counts": dict(sorted(external_counter.items())),
    }


def _step_result_metric(step_result: object, key: str) -> int:
    if step_result is None:
        return 0
    if isinstance(step_result, dict):
        value = step_result.get(key)
    else:
        value = getattr(step_result, key, None)
    if value is None:
        return 0
    return int(value)


def _step_result_execution_records(step_result: object) -> list[dict[str, object]]:
    if step_result is None:
        return []
    if isinstance(step_result, dict):
        value = step_result.get("execution_records")
    else:
        value = getattr(step_result, "execution_records", None)
    if not value:
        return []
    return [dict(item) for item in list(value) if isinstance(item, dict)]


def _result_risk_runtime(item: dict[str, object] | None) -> dict[str, object]:
    if not isinstance(item, dict):
        return {}
    return dict(item.get("risk_runtime", {}) or {})


def summarize_trade_activity(
    results: list[dict[str, object]],
    equity_curve: list[dict[str, object]],
    snapshot_store=None,
) -> dict[str, object]:
    completed_items = [
        item
        for item in results
        if isinstance(item, dict) and item.get("status") == "ok" and item.get("result") is not None
    ]
    step_results = [item.get("result") for item in completed_items]
    equity_rows = [item for item in equity_curve if isinstance(item, dict)]
    market_values: list[float] = []
    for item in equity_rows:
        snapshot_date = item.get("snapshot_date")
        gross_market_value = None
        if snapshot_store is not None and snapshot_date is not None:
            try:
                positions = list(snapshot_store.load_positions_for_date(str(snapshot_date)) or [])
            except Exception:
                positions = []
            gross_market_value = sum(
                abs(float(position.get("quantity", 0.0) or 0.0) * float(position.get("last_price", 0.0) or 0.0))
                for position in positions
            )
        market_values.append(
            float(item.get("market_value", 0.0) or 0.0)
            if gross_market_value is None
            else float(gross_market_value)
        )
    exposure_ratios = [
        (
            abs(float(item.get("market_value", 0.0) or 0.0))
            / float(item.get("nav", 0.0) or 0.0)
        )
        for item in equity_rows
        if float(item.get("nav", 0.0) or 0.0) > 0
    ]
    total_signal_count = sum(_step_result_metric(step_result, "signal_count") for step_result in step_results)
    total_target_count = sum(_step_result_metric(step_result, "target_count") for step_result in step_results)
    total_intent_count = sum(_step_result_metric(step_result, "intent_count") for step_result in step_results)
    total_execution_count = sum(_step_result_metric(step_result, "execution_count") for step_result in step_results)
    days_with_exposure = sum(1 for value in market_values if abs(value) > 1e-9)
    signal_dates: set[str] = set()
    target_dates: set[str] = set()
    intent_dates: set[str] = set()
    execution_dates: set[str] = set()
    for index, item in enumerate(completed_items):
        trade_key = str(item.get("trade_date") or f"__step_{index}__")
        step_result = item.get("result")
        if _step_result_metric(step_result, "signal_count") > 0:
            signal_dates.add(trade_key)
        if _step_result_metric(step_result, "target_count") > 0:
            target_dates.add(trade_key)
        if _step_result_metric(step_result, "intent_count") > 0:
            intent_dates.add(trade_key)
        if _step_result_metric(step_result, "execution_count") > 0:
            execution_dates.add(trade_key)

    exposure_dates = {
        str(item.get("snapshot_date"))
        for item, market_value in zip(equity_rows, market_values)
        if item.get("snapshot_date") is not None and abs(float(market_value or 0.0)) > 1e-9
    }
    trade_evidence_dates = intent_dates | execution_dates | exposure_dates
    total_days = max(len(equity_rows), len(completed_items), 1)
    had_exposure = days_with_exposure > 0
    had_intents = total_intent_count > 0
    had_executions = total_execution_count > 0
    return {
        "available": True,
        "completed_days": len(completed_items),
        "equity_days": len(equity_rows),
        "days_with_signals": len(signal_dates),
        "days_with_targets": len(target_dates),
        "days_with_intents": len(intent_dates),
        "days_with_executions": len(execution_dates),
        "days_with_exposure": days_with_exposure,
        "days_with_trade_evidence": len(trade_evidence_dates),
        "total_signal_count": total_signal_count,
        "total_target_count": total_target_count,
        "total_intent_count": total_intent_count,
        "total_execution_count": total_execution_count,
        "had_intents": had_intents,
        "had_executions": had_executions,
        "had_exposure": had_exposure,
        "has_trade_evidence": had_intents or had_executions or had_exposure,
        "trade_evidence_day_ratio": round(len(trade_evidence_dates) / total_days, 6),
        "execution_day_ratio": round(len(execution_dates) / total_days, 6),
        "avg_gross_exposure_ratio": round(
            0.0 if not exposure_ratios else sum(exposure_ratios) / len(exposure_ratios),
            6,
        ),
        "avg_active_gross_exposure_ratio": round(
            0.0
            if not exposure_ratios
            else sum(value for value in exposure_ratios if value > 1e-9)
            / max(sum(1 for value in exposure_ratios if value > 1e-9), 1),
            6,
        ),
        "max_gross_exposure_ratio": round(
            0.0 if not exposure_ratios else max(exposure_ratios),
            6,
        ),
        "final_gross_exposure_ratio": round(
            0.0
            if not exposure_ratios
            else exposure_ratios[-1],
            6,
        ),
        "max_market_value": (0.0 if not market_values else max(market_values)),
        "final_market_value": (0.0 if not market_values else market_values[-1]),
    }


def summarize_beta_hedge_runtime(
    results: list[dict[str, object]],
) -> tuple[list[dict[str, object]], dict[str, object]]:
    rows: list[dict[str, object]] = []
    hedge_tickers: set[str] = set()
    projected_beta_values: list[float] = []
    abs_projected_beta_values: list[float] = []
    pre_cap_beta_values: list[float] = []
    beta_scaling_values: list[float] = []
    beta_cap_triggered_days = 0
    hedge_days = 0
    hedge_weights: list[float] = []

    for item in results:
        if not isinstance(item, dict) or item.get("status") != "ok" or item.get("result") is None:
            continue
        trade_date = str(item.get("trade_date", "") or "")
        risk_runtime = _result_risk_runtime(item)
        hedge_summary = dict(risk_runtime.get("hedge_summary", {}) or {})
        projected_beta = risk_runtime.get("projected_portfolio_beta")
        net_beta_before_cap = risk_runtime.get("net_beta_before_cap")
        beta_scaling_factor = risk_runtime.get("beta_scaling_factor")
        beta_cap_triggered = bool(risk_runtime.get("beta_cap_triggered"))
        hedge_target_weight = float(hedge_summary.get("target_weight", 0.0) or 0.0)
        hedge_target_count = int(hedge_summary.get("target_count", 0) or 0)
        row = {
            "trade_date": trade_date,
            "projected_portfolio_beta": (
                None if projected_beta is None else round(float(projected_beta), 6)
            ),
            "net_beta_before_cap": (
                None if net_beta_before_cap is None else round(float(net_beta_before_cap), 6)
            ),
            "beta_cap_triggered": beta_cap_triggered,
            "beta_scaling_factor": (
                None if beta_scaling_factor is None else round(float(beta_scaling_factor), 6)
            ),
            "hedge_target_count": hedge_target_count,
            "hedge_target_weight": round(hedge_target_weight, 6),
            "hedge_tickers": list(hedge_summary.get("tickers", []) or []),
        }
        rows.append(row)

        if projected_beta is not None:
            projected_beta_values.append(float(projected_beta))
            abs_projected_beta_values.append(abs(float(projected_beta)))
        if net_beta_before_cap is not None:
            pre_cap_beta_values.append(float(net_beta_before_cap))
        if beta_scaling_factor is not None:
            beta_scaling_values.append(float(beta_scaling_factor))
        if beta_cap_triggered:
            beta_cap_triggered_days += 1
        if hedge_target_count > 0 or hedge_target_weight > 1e-9:
            hedge_days += 1
        if hedge_target_weight > 1e-9:
            hedge_weights.append(hedge_target_weight)
        hedge_tickers.update(str(item).strip().upper() for item in hedge_summary.get("tickers", []) or [])

    day_count = len(rows)
    summary = {
        "available": True,
        "day_count": day_count,
        "avg_projected_portfolio_beta": (
            None if not projected_beta_values else round(sum(projected_beta_values) / len(projected_beta_values), 6)
        ),
        "max_projected_portfolio_beta": (
            None if not projected_beta_values else round(max(projected_beta_values), 6)
        ),
        "avg_abs_projected_portfolio_beta": (
            None if not abs_projected_beta_values else round(sum(abs_projected_beta_values) / len(abs_projected_beta_values), 6)
        ),
        "avg_net_beta_before_cap": (
            None if not pre_cap_beta_values else round(sum(pre_cap_beta_values) / len(pre_cap_beta_values), 6)
        ),
        "max_net_beta_before_cap": (
            None if not pre_cap_beta_values else round(max(pre_cap_beta_values), 6)
        ),
        "beta_cap_triggered_days": beta_cap_triggered_days,
        "beta_cap_triggered_ratio": (
            0.0 if day_count <= 0 else round(beta_cap_triggered_days / day_count, 6)
        ),
        "avg_beta_scaling_factor": (
            None if not beta_scaling_values else round(sum(beta_scaling_values) / len(beta_scaling_values), 6)
        ),
        "hedge_days": hedge_days,
        "hedge_day_ratio": 0.0 if day_count <= 0 else round(hedge_days / day_count, 6),
        "avg_hedge_target_weight": (
            0.0 if not hedge_weights else round(sum(hedge_weights) / len(hedge_weights), 6)
        ),
        "max_hedge_target_weight": (
            0.0 if not hedge_weights else round(max(hedge_weights), 6)
        ),
        "hedge_tickers": sorted(hedge_tickers),
    }
    return rows, summary


def summarize_turnover_summary(
    results: list[dict[str, object]],
    equity_curve: list[dict[str, object]],
) -> dict[str, object]:
    step_results = [
        item.get("result")
        for item in results
        if isinstance(item, dict) and item.get("status") == "ok" and item.get("result") is not None
    ]
    execution_records = [
        record
        for step_result in step_results
        for record in _step_result_execution_records(step_result)
    ]
    if not execution_records:
        return {
            "available": True,
            "total_fill_count": 0,
            "days_with_fills": 0,
            "gross_notional": 0.0,
            "buy_notional": 0.0,
            "sell_notional": 0.0,
            "total_fees": 0.0,
            "weighted_avg_slippage_bps": 0.0,
            "fee_bps_on_notional": 0.0,
            "avg_daily_turnover": 0.0,
            "avg_daily_turnover_ratio": 0.0,
            "max_daily_turnover_ratio": 0.0,
        }

    equity_rows = [item for item in equity_curve if isinstance(item, dict)]
    nav_by_date = {
        str(item.get("snapshot_date")): float(item.get("nav", 0.0) or 0.0)
        for item in equity_rows
        if item.get("snapshot_date") is not None
    }
    daily_notionals: dict[str, float] = {}
    buy_notional = 0.0
    sell_notional = 0.0
    gross_notional = 0.0
    total_fees = 0.0
    weighted_slippage_numerator = 0.0
    days_with_fills: set[str] = set()

    for record in execution_records:
        snapshot_date = str(record.get("snapshot_date", "") or "")
        notional = abs(float(record.get("notional", 0.0) or 0.0))
        fees = float(record.get("fees", 0.0) or 0.0)
        slippage_bps = float(record.get("slippage_bps", 0.0) or 0.0)
        side = str(record.get("side", "") or "").lower()

        gross_notional += notional
        total_fees += fees
        weighted_slippage_numerator += notional * slippage_bps
        if snapshot_date:
            days_with_fills.add(snapshot_date)
            daily_notionals[snapshot_date] = daily_notionals.get(snapshot_date, 0.0) + notional
        if side == "buy":
            buy_notional += notional
        elif side == "sell":
            sell_notional += notional

    turnover_ratios = [
        (daily_notionals[snapshot_date] / nav_by_date[snapshot_date])
        for snapshot_date in sorted(daily_notionals)
        if nav_by_date.get(snapshot_date, 0.0) > 0
    ]
    daily_denominator = max(len(equity_rows), 1)
    return {
        "available": True,
        "total_fill_count": len(execution_records),
        "days_with_fills": len(days_with_fills),
        "gross_notional": round(gross_notional, 6),
        "buy_notional": round(buy_notional, 6),
        "sell_notional": round(sell_notional, 6),
        "total_fees": round(total_fees, 6),
        "weighted_avg_slippage_bps": round(
            0.0 if gross_notional <= 0 else weighted_slippage_numerator / gross_notional,
            6,
        ),
        "fee_bps_on_notional": round(
            0.0 if gross_notional <= 0 else (total_fees / gross_notional) * 10000.0,
            6,
        ),
        "avg_daily_turnover": round(gross_notional / daily_denominator, 6),
        "avg_daily_turnover_ratio": round(
            0.0 if not turnover_ratios else sum(turnover_ratios) / len(turnover_ratios),
            6,
        ),
        "max_daily_turnover_ratio": round(
            0.0 if not turnover_ratios else max(turnover_ratios),
            6,
        ),
    }


def summarize_cost_stress_summary(
    results: list[dict[str, object]],
    equity_curve: list[dict[str, object]],
    benchmark_curve: list[dict[str, object]],
    *,
    extra_slippage_bps: int = 10,
    extra_fee_per_trade: float = 0.0,
) -> dict[str, object]:
    from tradingagents.backtest import compute_performance_summary, stress_transaction_costs

    step_results = [
        item.get("result")
        for item in results
        if isinstance(item, dict) and item.get("status") == "ok" and item.get("result") is not None
    ]
    execution_records = [
        {
            "snapshot_date": record.get("snapshot_date"),
            "notional": float(record.get("notional", 0.0) or 0.0),
        }
        for step_result in step_results
        for record in _step_result_execution_records(step_result)
    ]
    if not equity_curve:
        return {
            "available": False,
            "assumptions": {
                "extra_slippage_bps": int(extra_slippage_bps),
                "extra_fee_per_trade": float(extra_fee_per_trade),
            },
        }

    stressed_curve = stress_transaction_costs(
        equity_curve,
        execution_records,
        extra_slippage_bps=extra_slippage_bps,
        extra_fee_per_trade=extra_fee_per_trade,
    )
    stressed_rows = [
        {
            "snapshot_date": row.snapshot_date.strftime("%Y-%m-%d"),
            "nav": float(row.stressed_nav),
        }
        for row in stressed_curve.itertuples(index=False)
    ]
    stressed_performance = compute_performance_summary(stressed_rows, benchmark_curve)
    total_stress_cost = float(stressed_curve["stress_cost"].sum()) if "stress_cost" in stressed_curve.columns else 0.0
    final_stressed_nav = (
        float(stressed_curve["stressed_nav"].iloc[-1])
        if not stressed_curve.empty
        else 0.0
    )
    return {
        "available": True,
        "assumptions": {
            "extra_slippage_bps": int(extra_slippage_bps),
            "extra_fee_per_trade": float(extra_fee_per_trade),
        },
        "trade_count": len(execution_records),
        "total_additional_stress_cost": round(total_stress_cost, 6),
        "final_stressed_nav": round(final_stressed_nav, 6),
        "performance": asdict(stressed_performance),
    }


def _normalized_trade_activity_summary(summary: dict[str, object]) -> dict[str, object]:
    trade_activity = dict(summary.get("trade_activity", {}) or {})
    if not trade_activity:
        return {
            "available": False,
            "had_intents": False,
            "had_executions": False,
            "had_exposure": False,
            "has_trade_evidence": False,
        }

    had_intents = bool(
        trade_activity.get("had_intents")
        or int(trade_activity.get("total_intent_count", 0) or 0) > 0
    )
    had_executions = bool(
        trade_activity.get("had_executions")
        or int(trade_activity.get("total_execution_count", 0) or 0) > 0
    )
    had_exposure = bool(
        trade_activity.get("had_exposure")
        or int(trade_activity.get("days_with_exposure", 0) or 0) > 0
        or abs(float(trade_activity.get("max_market_value", 0.0) or 0.0)) > 1e-9
        or abs(float(trade_activity.get("final_market_value", 0.0) or 0.0)) > 1e-9
    )
    has_trade_evidence = bool(
        trade_activity.get("has_trade_evidence")
        or had_intents
        or had_executions
        or had_exposure
    )
    return {
        **trade_activity,
        "available": True,
        "had_intents": had_intents,
        "had_executions": had_executions,
        "had_exposure": had_exposure,
        "has_trade_evidence": has_trade_evidence,
    }


def _summary_performance_metrics(summary: dict[str, object]) -> dict[str, object]:
    return dict(
        summary.get("after_cost_performance", summary.get("performance", {})) or {}
    )


def _comparison_is_inconclusive_no_trades(*summaries: dict[str, object]) -> bool:
    activities = [_normalized_trade_activity_summary(summary) for summary in summaries]
    completed_counts = [int(summary.get("completed_count", 0) or 0) for summary in summaries]
    if not activities or not all(item["available"] for item in activities):
        return False
    if not all(count > 0 for count in completed_counts):
        return False
    return all(not item["has_trade_evidence"] for item in activities)


def build_watchlist_summary(
    *,
    signals: list,
    signal_sources: dict[str, str],
    signal_errors: dict[str, str],
    execution_profiles_by_ticker: dict[str, dict],
    orders: list[dict],
    cross_sectional_selection: dict[str, object] | None = None,
    adaptive_universe: dict[str, object] | None = None,
    learning_runtime: dict[str, object] | None = None,
    learning_control_state: dict[str, object] | None = None,
    kill_switch_state: dict[str, object] | None = None,
    live_mode_override: dict[str, object] | None = None,
) -> dict[str, object]:
    rows = []
    rating_counts: dict[str, int] = {}
    source_counts: dict[str, int] = {}
    order_map = {str(item.get("ticker", "")).strip().upper(): item for item in orders}
    actionable_tickers: list[str] = []
    no_action_tickers: list[str] = []
    hedge_tickers: list[str] = []
    hedge_order_count = 0
    hedge_target_weight = 0.0

    for signal in signals:
        ticker = signal.ticker
        rating = signal.rating.value
        source = signal_sources.get(ticker, signal.metadata.get("source", "unknown"))
        rating_counts[rating] = rating_counts.get(rating, 0) + 1
        source_counts[source] = source_counts.get(source, 0) + 1
        order_payload = order_map.get(ticker, {})
        row = {
            "ticker": ticker,
            "rating": rating,
            "confidence": round(float(signal.confidence), 6),
            "entry_timing": signal.entry_timing.value,
            "source": source,
            "target_weight_hint": signal.target_weight_hint,
            "order_side": order_payload.get("side"),
            "order_quantity_hint": order_payload.get("quantity_hint"),
            "learning_suppressed": bool(
                ((signal.metadata or {}).get("learning_overlay", {}) or {}).get("failure_mode_suppressed")
            ),
            "learning_suppressor_flags": list(
                (((signal.metadata or {}).get("learning_overlay", {}) or {}).get("suppressor_flags", []) or [])
            ),
            "cross_sectional_promoted": bool(
                (((signal.metadata or {}).get("cross_sectional_selection", {}) or {}).get("promoted"))
            ),
            "cross_sectional_rank": (
                ((signal.metadata or {}).get("cross_sectional_selection", {}) or {}).get("rank")
            ),
            "cross_sectional_score": (
                ((signal.metadata or {}).get("cross_sectional_selection", {}) or {}).get("score")
            ),
            "adaptive_external_candidate": bool(
                (((signal.metadata or {}).get("adaptive_universe", {}) or {}).get("selected_external"))
            ),
            "adaptive_selected_rank": (
                ((signal.metadata or {}).get("adaptive_universe", {}) or {}).get("selected_rank")
            ),
            "adaptive_score": (
                ((signal.metadata or {}).get("adaptive_universe", {}) or {}).get("score")
            ),
            "adaptive_external_override_applied": bool(
                (((signal.metadata or {}).get("adaptive_external_override", {}) or {}).get("applied"))
            ),
            "adaptive_external_override_expected_return": (
                ((signal.metadata or {}).get("adaptive_external_override", {}) or {}).get("expected_return")
            ),
            "is_hedge": source == "inverse_etf_hedge",
        }
        rows.append(row)
        if source == "inverse_etf_hedge":
            hedge_tickers.append(ticker)
            hedge_target_weight += float(signal.target_weight_hint or 0.0)
            if order_payload:
                hedge_order_count += 1
        if signal.entry_timing.value == "no_action" or rating == "HOLD":
            no_action_tickers.append(ticker)
        else:
            actionable_tickers.append(ticker)

    rows.sort(key=lambda item: (-float(item["confidence"]), item["ticker"]))
    slowest_tickers = sorted(
        (
            {
                "ticker": ticker,
                "total_duration_seconds": round(float(profile.get("total_duration_seconds", 0.0) or 0.0), 6),
            }
            for ticker, profile in execution_profiles_by_ticker.items()
        ),
        key=lambda item: (-item["total_duration_seconds"], item["ticker"]),
    )[:5]

    return {
        "ticker_count": len(rows),
        "signal_count": len(rows),
        "error_count": len(signal_errors),
        "rating_counts": rating_counts,
        "source_counts": source_counts,
        "hedge_summary": {
            "signal_count": len(hedge_tickers),
            "order_count": hedge_order_count,
            "tickers": sorted(dict.fromkeys(hedge_tickers)),
            "target_weight_hint_sum": round(hedge_target_weight, 6),
        },
        "actionable_tickers": sorted(actionable_tickers),
        "no_action_tickers": sorted(no_action_tickers),
        "order_count": len(orders),
        "order_tickers": sorted(order_map.keys()),
        "rows": rows,
        "top_conviction": rows[:5],
        "slowest_tickers": slowest_tickers,
        "cross_sectional_selection": dict(cross_sectional_selection or {}),
        "adaptive_universe": dict(adaptive_universe or {}),
        "suppressor_summary": dict((learning_runtime or {}).get("suppressor_summary", {}) or {}),
        "learning_control_state": dict(learning_control_state or {}),
        "kill_switch_state": dict(kill_switch_state or {}),
        "live_mode_override": dict(live_mode_override or {}),
        "global_no_action_active": bool((kill_switch_state or {}).get("active")),
    }


def write_learning_snapshot_artifacts(
    *,
    output_dir: Path,
    learning_status: dict[str, object],
    learning_runtime: dict[str, object] | None = None,
    learning_control_state: dict[str, object] | None = None,
    kill_switch_state: dict[str, object] | None = None,
    trade_date: str | None = None,
) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    snapshot_json_path = output_dir / "learning_metrics_snapshot.json"
    snapshot_md_path = output_dir / "learning_metrics_snapshot.md"
    history_path = _default_learning_history_path()
    payload = {
        "trade_date": trade_date,
        "learning_status": dict(learning_status or {}),
        "learning_runtime": dict(learning_runtime or {}),
        "learning_control_state": dict(learning_control_state or {}),
        "kill_switch_state": dict(kill_switch_state or {}),
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source_output_dir": str(output_dir),
    }
    snapshot_json_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    recent_online = dict(
        (((learning_status or {}).get("online_metrics") or {}).get("recent_30d") or {})
    )
    lines = [
        f"# Learning Metrics Snapshot{'' if trade_date is None else f' - {trade_date}'}",
        "",
        f"- experience_total: {((learning_status or {}).get('experience_summary') or {}).get('total_experiences')}",
        f"- labeled_experiences: {((learning_status or {}).get('experience_summary') or {}).get('labeled_experiences')}",
        f"- champion_score: {(((learning_status or {}).get('champion') or {}).get('validation_summary') or {}).get('score')}",
        f"- challenger_score: {(((learning_status or {}).get('challenger') or {}).get('validation_summary') or {}).get('score')}",
        f"- recent_win_rate: {recent_online.get('win_rate')}",
        f"- recent_trend_capture_rate: {recent_online.get('trend_capture_rate')}",
        f"- recent_false_breakout_rate: {recent_online.get('false_breakout_rate')}",
        f"- risk_scale: {(learning_control_state or {}).get('risk_scale')}",
        f"- current_run_suppressed_count: {(((learning_runtime or {}).get('suppressor_summary') or {}).get('suppressed_count'))}",
        f"- current_run_suppressor_reasons: {(((learning_runtime or {}).get('suppressor_summary') or {}).get('suppressor_reason_counts'))}",
        f"- kill_switch_active: {(kill_switch_state or {}).get('active')}",
        f"- kill_switch_reasons: {(kill_switch_state or {}).get('reasons')}",
        "",
    ]
    snapshot_md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    history_path.parent.mkdir(parents=True, exist_ok=True)
    history_entry = {
        "generated_at_utc": payload["generated_at_utc"],
        "trade_date": trade_date,
        "source_output_dir": str(output_dir),
        "snapshot_json_path": str(snapshot_json_path),
        "snapshot_md_path": str(snapshot_md_path),
        "market_regime_key": str(
            ((learning_control_state or {}).get("market_regime") or {}).get("regime_key")
            or ((learning_runtime or {}).get("market_regime") or {}).get("regime_key")
            or "unknown"
        ),
        "recent_online_metrics": recent_online,
        "runtime_suppressor_summary": dict(((learning_runtime or {}).get("suppressor_summary", {}) or {})),
        "learning_control_state": dict(learning_control_state or {}),
        "kill_switch_state": dict(kill_switch_state or {}),
        "alert_count": len((((learning_status or {}).get("online_metrics") or {}).get("alerts") or [])),
    }
    with history_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(history_entry, sort_keys=True) + "\n")
    return {
        "learning_metrics_snapshot_json": str(snapshot_json_path),
        "learning_metrics_snapshot_md": str(snapshot_md_path),
        "learning_metrics_history_jsonl": str(history_path),
    }


def write_watchlist_summary_artifacts(
    *,
    summary: dict[str, object],
    output_dir: Path,
) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_json_path = output_dir / "watchlist_summary.json"
    summary_csv_path = output_dir / "watchlist_summary.csv"

    summary_json_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    rows = list(summary.get("rows", []) or [])
    fieldnames = [
        "ticker",
        "rating",
        "confidence",
        "entry_timing",
        "source",
        "target_weight_hint",
        "order_side",
        "order_quantity_hint",
    ]
    with summary_csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})

    return {
        "watchlist_summary_json": str(summary_json_path),
        "watchlist_summary_csv": str(summary_csv_path),
    }


def write_live_operator_artifacts(
    *,
    output_dir: Path,
    trade_date: str,
    watchlist_summary: dict[str, object],
    watchlist_artifact_paths: dict[str, str],
    reconciliation_summary: dict[str, object],
    reconciliation_artifact_paths: dict[str, str],
    readiness_gate: dict[str, object],
    submission: dict | None,
    approval_request_id: str | None,
    approval_status: str | None,
    order_count: int,
    signal_runtime: dict[str, object],
    risk_runtime: dict[str, object],
    learning_control_state: dict[str, object] | None = None,
    kill_switch_state: dict[str, object] | None = None,
    live_mode_override: dict[str, object] | None = None,
    mainline_status: dict[str, object] | None = None,
) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    operator_packet_path = output_dir / "operator_packet.json"
    operator_summary_path = output_dir / "operator_summary.md"

    packet = {
        "trade_date": trade_date,
        "approval_request_id": approval_request_id,
        "approval_status": approval_status,
        "order_count": order_count,
        "readiness_gate": readiness_gate,
        "submission": submission,
        "watchlist_summary": watchlist_summary,
        "watchlist_artifact_paths": watchlist_artifact_paths,
        "reconciliation_summary": reconciliation_summary,
        "reconciliation_artifact_paths": reconciliation_artifact_paths,
        "signal_runtime": {
            "signal_generation_duration_seconds": signal_runtime.get("signal_generation_duration_seconds"),
            "snapshot_prefetch_summary": signal_runtime.get("snapshot_prefetch_summary", {}),
            "execution_profile_summary": signal_runtime.get("execution_profile_summary", {}),
            "learning_runtime": {
                "prediction_count": ((signal_runtime.get("learning_runtime") or {}).get("prediction_count")),
                "adjusted_count": ((signal_runtime.get("learning_runtime") or {}).get("adjusted_count")),
                "suppressor_summary": (
                    ((signal_runtime.get("learning_runtime") or {}).get("suppressor_summary", {}) or {})
                ),
            },
        },
        "risk_runtime": risk_runtime,
        "learning_control_state": dict(learning_control_state or {}),
        "kill_switch_state": dict(kill_switch_state or {}),
        "live_mode_override": dict(live_mode_override or {}),
        "mainline_status": dict(mainline_status or {}),
    }
    operator_packet_path.write_text(
        json.dumps(packet, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    top_conviction = list(watchlist_summary.get("top_conviction", []) or [])
    hedge_summary = dict(watchlist_summary.get("hedge_summary", {}) or {})
    lines = [
        f"# Live Operator Summary - {trade_date}",
        "",
        f"- approval_request_id: {approval_request_id}",
        f"- approval_status: {approval_status}",
        f"- order_count: {order_count}",
        f"- readiness_gate_passed: {readiness_gate.get('passed')}",
        f"- signal_generation_duration_seconds: {signal_runtime.get('signal_generation_duration_seconds')}",
        f"- learning_suppressed_count: {(((signal_runtime.get('learning_runtime') or {}).get('suppressor_summary') or {}).get('suppressed_count'))}",
        f"- learning_suppressor_reasons: {(((signal_runtime.get('learning_runtime') or {}).get('suppressor_summary') or {}).get('suppressor_reason_counts'))}",
        f"- kill_switch_active: {(kill_switch_state or {}).get('active')}",
        f"- kill_switch_reasons: {(kill_switch_state or {}).get('reasons')}",
        f"- live_mode_override_active: {(live_mode_override or {}).get('active')}",
        f"- learning_risk_scale: {(learning_control_state or {}).get('risk_scale')}",
        f"- projected_portfolio_beta: {risk_runtime.get('projected_portfolio_beta')}",
        f"- beta_cap_triggered: {risk_runtime.get('beta_cap_triggered')}",
        f"- mainline_status: {(mainline_status or {}).get('status')}",
        f"- mainline_phase: {(mainline_status or {}).get('current_phase')}",
        f"- mainline_selected_candidate: {(mainline_status or {}).get('selected_candidate_label')}",
        f"- mainline_selected_candidate_ready: {(mainline_status or {}).get('selected_candidate_comparison_mainline_ready')}",
        f"- mainline_ready_candidate_labels: {(mainline_status or {}).get('mainline_ready_candidate_labels')}",
        "",
        "## Watchlist Summary",
        "",
        f"- ticker_count: {watchlist_summary.get('ticker_count')}",
        f"- rating_counts: {watchlist_summary.get('rating_counts')}",
        f"- actionable_tickers: {watchlist_summary.get('actionable_tickers')}",
        f"- no_action_tickers: {watchlist_summary.get('no_action_tickers')}",
        f"- hedge_summary: {hedge_summary}",
        "",
        "## Reconciliation",
        "",
        f"- status: {reconciliation_summary.get('status')}",
        f"- anomaly_flags: {reconciliation_summary.get('anomaly_flags')}",
        "",
        "## Top Conviction",
        "",
    ]
    if top_conviction:
        for item in top_conviction:
            lines.append(
                f"- {item.get('ticker')}: rating={item.get('rating')} confidence={item.get('confidence')} source={item.get('source')}"
            )
    else:
        lines.append("- none")

    lines.extend(
        [
            "",
            "## Artifact Paths",
            "",
            f"- watchlist_summary_json: {watchlist_artifact_paths.get('watchlist_summary_json')}",
            f"- watchlist_summary_csv: {watchlist_artifact_paths.get('watchlist_summary_csv')}",
            f"- reconciliation_report_json: {reconciliation_artifact_paths.get('reconciliation_report_json')}",
            f"- reconciliation_report_md: {reconciliation_artifact_paths.get('reconciliation_report_md')}",
            f"- operator_packet_json: {operator_packet_path}",
            "",
        ]
    )
    operator_summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "operator_packet_json": str(operator_packet_path),
        "operator_summary_md": str(operator_summary_path),
    }


def _account_state_snapshot_dict(account) -> dict[str, float]:
    return {
        "cash": float(account.cash),
        "market_value": float(account.market_value),
        "nav": float(account.nav),
        "realized_pnl": float(account.realized_pnl),
        "unrealized_pnl": float(account.unrealized_pnl),
        "fees_paid": float(account.fees_paid),
    }


def _account_state_positions_list(account) -> list[dict]:
    return [
        {
            "ticker": position.ticker,
            "quantity": float(position.quantity),
            "average_cost": float(position.average_cost),
            "last_price": None if position.last_price is None else float(position.last_price),
        }
        for position in account.positions.values()
    ]


def _project_account_state_for_reconciliation(
    *,
    account,
    intents: list,
    prices: dict[str, float],
    as_of: str,
):
    from tradingagents.portfolio import Fill

    projected_account = copy.deepcopy(account)
    for intent in list(intents or []):
        quantity = float(intent.quantity_hint or 0.0)
        if quantity <= 0:
            continue
        price = prices.get(intent.ticker) or (
            None
            if intent.ticker not in projected_account.positions
            else projected_account.positions[intent.ticker].last_price
        )
        if price is None or float(price) <= 0:
            continue
        projected_account.apply_fill(
            Fill(
                ticker=intent.ticker,
                side=intent.side,
                quantity=quantity,
                price=float(price),
                timestamp=as_of,
                fees=0.0,
                slippage_bps=0,
                metadata=dict((intent.signal.metadata or {})),
            )
        )
    projected_account.mark_to_market(prices, as_of=as_of)
    return projected_account


def build_reconciliation_summary(
    *,
    broker_snapshot: dict,
    broker_positions: list[dict],
    internal_account,
    projected_account=None,
) -> dict[str, object]:
    from tradingagents.live import compare_account_snapshots, compare_positions

    internal_snapshot = _account_state_snapshot_dict(internal_account)
    internal_positions = _account_state_positions_list(internal_account)
    snapshot_diff = compare_account_snapshots(internal_snapshot, broker_snapshot)
    position_diffs = compare_positions(internal_positions, broker_positions)

    anomaly_flags = []
    if abs(snapshot_diff.nav_diff) > 1e-6:
        anomaly_flags.append("nav_mismatch")
    if abs(snapshot_diff.cash_diff) > 1e-6:
        anomaly_flags.append("cash_mismatch")
    if any(abs(item.quantity_diff) > 1e-6 for item in position_diffs):
        anomaly_flags.append("position_quantity_mismatch")
    if any(abs(item.average_cost_diff) > 1e-6 for item in position_diffs):
        anomaly_flags.append("position_average_cost_mismatch")

    summary = {
        "status": "matched" if not anomaly_flags else "needs_review",
        "anomaly_flags": anomaly_flags,
        "account_snapshot_difference": {
            "cash_diff": snapshot_diff.cash_diff,
            "market_value_diff": snapshot_diff.market_value_diff,
            "nav_diff": snapshot_diff.nav_diff,
            "realized_pnl_diff": snapshot_diff.realized_pnl_diff,
            "unrealized_pnl_diff": snapshot_diff.unrealized_pnl_diff,
            "fees_paid_diff": snapshot_diff.fees_paid_diff,
        },
        "position_differences": [
            {
                "ticker": item.ticker,
                "quantity_diff": item.quantity_diff,
                "average_cost_diff": item.average_cost_diff,
                "last_price_diff": item.last_price_diff,
            }
            for item in position_diffs
        ],
        "broker_position_count": len(broker_positions),
        "internal_position_count": len(internal_positions),
    }
    if projected_account is not None:
        projected_snapshot = _account_state_snapshot_dict(projected_account)
        projected_positions = _account_state_positions_list(projected_account)
        projected_snapshot_diff = compare_account_snapshots(
            projected_snapshot,
            broker_snapshot,
        )
        projected_position_diffs = compare_positions(
            projected_positions,
            broker_positions,
        )
        projected_flags = []
        if abs(projected_snapshot_diff.nav_diff) > 1e-6:
            projected_flags.append("nav_mismatch")
        if abs(projected_snapshot_diff.cash_diff) > 1e-6:
            projected_flags.append("cash_mismatch")
        if any(abs(item.quantity_diff) > 1e-6 for item in projected_position_diffs):
            projected_flags.append("position_quantity_mismatch")
        if any(abs(item.average_cost_diff) > 1e-6 for item in projected_position_diffs):
            projected_flags.append("position_average_cost_mismatch")
        summary["projected_target_difference"] = {
            "status": "matched" if not projected_flags else "needs_rebalance",
            "anomaly_flags": projected_flags,
            "account_snapshot_difference": {
                "cash_diff": projected_snapshot_diff.cash_diff,
                "market_value_diff": projected_snapshot_diff.market_value_diff,
                "nav_diff": projected_snapshot_diff.nav_diff,
                "realized_pnl_diff": projected_snapshot_diff.realized_pnl_diff,
                "unrealized_pnl_diff": projected_snapshot_diff.unrealized_pnl_diff,
                "fees_paid_diff": projected_snapshot_diff.fees_paid_diff,
            },
            "position_differences": [
                {
                    "ticker": item.ticker,
                    "quantity_diff": item.quantity_diff,
                    "average_cost_diff": item.average_cost_diff,
                    "last_price_diff": item.last_price_diff,
                }
                for item in projected_position_diffs
            ],
            "broker_position_count": len(broker_positions),
            "target_position_count": len(projected_positions),
        }
    return summary


def write_reconciliation_artifacts(
    *,
    output_dir: Path,
    reconciliation_summary: dict[str, object],
) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    report_json_path = output_dir / "reconciliation_report.json"
    report_md_path = output_dir / "reconciliation_report.md"
    report_json_path.write_text(
        json.dumps(reconciliation_summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    lines = [
        "# Reconciliation Report",
        "",
        f"- status: {reconciliation_summary.get('status')}",
        f"- anomaly_flags: {reconciliation_summary.get('anomaly_flags')}",
        f"- broker_position_count: {reconciliation_summary.get('broker_position_count')}",
        f"- internal_position_count: {reconciliation_summary.get('internal_position_count')}",
        "",
        "## Account Snapshot Difference",
        "",
        f"- {reconciliation_summary.get('account_snapshot_difference')}",
        "",
        "## Position Differences",
        "",
    ]
    position_diffs = list(reconciliation_summary.get("position_differences", []) or [])
    if position_diffs:
        for item in position_diffs:
            lines.append(f"- {item}")
    else:
        lines.append("- none")
    projected_target_difference = dict(
        reconciliation_summary.get("projected_target_difference", {}) or {}
    )
    if projected_target_difference:
        lines.extend(
            [
                "",
                "## Projected Target Difference",
                "",
                f"- status: {projected_target_difference.get('status')}",
                f"- anomaly_flags: {projected_target_difference.get('anomaly_flags')}",
                f"- broker_position_count: {projected_target_difference.get('broker_position_count')}",
                f"- target_position_count: {projected_target_difference.get('target_position_count')}",
                f"- {projected_target_difference.get('account_snapshot_difference')}",
            ]
        )
    report_md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "reconciliation_report_json": str(report_json_path),
        "reconciliation_report_md": str(report_md_path),
    }


def build_live_readiness_report_from_artifacts(
    *,
    batch_summary_path: Path,
    shadow_db_path: Path | None = None,
    shadow_recent_days: int | None = None,
    reference_time_utc: dt.datetime | None = None,
):
    from tradingagents.live import DriftRecord, evaluate_live_readiness, summarize_drift
    from tradingagents.storage import ShadowStore
    from tradingagents.signals import OrderSide

    summary = json.loads(batch_summary_path.read_text(encoding="utf-8"))
    drift_summary = None
    if shadow_db_path is not None and shadow_db_path.exists():
        store = ShadowStore(str(shadow_db_path))
        measured_at_from = None
        if shadow_recent_days is not None and shadow_recent_days > 0:
            reference_time_utc = reference_time_utc or dt.datetime.now(dt.timezone.utc)
            measured_at_from = (
                reference_time_utc - dt.timedelta(days=int(shadow_recent_days))
            ).strftime("%Y-%m-%dT%H:%M:%SZ")
        drifts = _filter_shadow_drifts_to_same_market_date(
            store.load_drifts(measured_at_from=measured_at_from)
        )
        if drifts:
            drift_summary = summarize_drift(
                [
                    DriftRecord(
                        ticker=item["ticker"],
                        side=OrderSide(item["side"]),
                        measured_at=item["measured_at"],
                        expected_price=float(item["expected_price"]),
                        observed_price=float(item["observed_price"]),
                        raw_drift_bps=float(item["raw_drift_bps"]),
                        adverse_drift_bps=float(item["adverse_drift_bps"]),
                        generated_at=item.get("generated_at"),
                    )
                    for item in drifts
                ]
            )
        else:
            shadow_cycle_journal_path = shadow_db_path.parent / "shadow_cycle_journal.jsonl"
            if shadow_cycle_journal_path.exists():
                for entry in _read_recent_jsonl_entries(shadow_cycle_journal_path, limit=50):
                    if str(entry.get("mode", "")).lower() != "measure":
                        continue
                    if str(entry.get("status", "")).lower() != "ok":
                        continue
                    measured_at = str(entry.get("measured_at", "") or "")
                    if measured_at_from and measured_at and measured_at < measured_at_from:
                        continue
                    measure_result = dict(entry.get("measure_result") or {})
                    if bool(measure_result.get("no_proposal_batch")):
                        drift_summary = summarize_drift([])
                        break

    report = evaluate_live_readiness(
        batch_summary=summary,
        drift_summary=drift_summary,
    )
    return summary, report


_READINESS_REMEDIATION_MAP = {
    "completed_days": {
        "priority": "high",
        "action": "Extend paper/shadow validation until the minimum completed-day gate is satisfied.",
    },
    "total_return": {
        "priority": "high",
        "action": "Do not proceed to live; improve or re-validate the strategy until sample-out return is non-negative.",
    },
    "sharpe": {
        "priority": "high",
        "action": "Improve risk-adjusted performance before go-live; review signal quality, turnover, and risk controls.",
    },
    "max_drawdown": {
        "priority": "high",
        "action": "Tighten deterministic risk controls or reduce exposure until drawdown is within the live threshold.",
    },
    "fallback_ratio": {
        "priority": "medium",
        "action": "Reduce fallback dependence by stabilizing primary graph/runtime dependencies before live deployment.",
    },
    "after_cost_excess_return": {
        "priority": "high",
        "action": "Do not proceed to live until after-cost excess return versus SPY is non-negative on the validation window.",
    },
    "avg_daily_turnover_ratio": {
        "priority": "medium",
        "action": "Reduce turnover with tighter rebalance thresholds, lower exposure, or slower holding horizons before live deployment.",
    },
    "stressed_after_cost_excess_return": {
        "priority": "high",
        "action": "Improve robustness under higher slippage assumptions before live deployment; current edge does not survive cost stress.",
    },
    "shadow_drift": {
        "priority": "high",
        "action": "Collect more shadow drift data and verify that live execution assumptions remain within tolerance.",
    },
}

_CHECKLIST_REMEDIATION_MAP = {
    "risk_limits": {
        "priority": "high",
        "action": "Document and approve concrete live risk limits before any funded deployment.",
    },
    "kill_switch": {
        "priority": "high",
        "action": "Test the emergency stop workflow end-to-end and record the operator procedure.",
    },
    "paper_validation": {
        "priority": "high",
        "action": "Complete the paper validation window and attach the latest readiness report.",
    },
    "shadow_validation": {
        "priority": "high",
        "action": "Complete shadow-live drift validation and attach the reconciliation-ready drift summary.",
    },
    "capital_limit": {
        "priority": "medium",
        "action": "Set and approve the maximum initial live capital allocation.",
    },
    "manual_approval": {
        "priority": "high",
        "action": "Keep manual approval enabled and verify the approval queue workflow before any live order submission.",
    },
}

_RECONCILIATION_REMEDIATION_MAP = {
    "nav_mismatch": {
        "priority": "high",
        "action": "Resolve broker-vs-internal NAV mismatch before any live submission.",
    },
    "cash_mismatch": {
        "priority": "high",
        "action": "Resolve broker-vs-internal cash mismatch and verify settlement assumptions.",
    },
    "position_quantity_mismatch": {
        "priority": "high",
        "action": "Reconcile broker position quantities against internal state before go-live.",
    },
    "position_average_cost_mismatch": {
        "priority": "medium",
        "action": "Review average-cost reconciliation logic and broker accounting differences.",
    },
}

_LIVE_PATH_REGRESSION_REMEDIATION_MAP = {
    "missing_live_path_regression": {
        "priority": "high",
        "action": "Run compare-live-paths for the current trade date and attach the regression artifact to the go-live package.",
    },
    "comparable_cases": {
        "priority": "high",
        "action": "Ensure the strict reference and optimized live paths both complete successfully on current-date inputs.",
    },
    "exact_rating_agreement": {
        "priority": "high",
        "action": "Investigate the current-date strategy split until strict and optimized live ratings match exactly.",
    },
    "direction_agreement": {
        "priority": "high",
        "action": "Investigate current-date path drift until optimized live preserves the same directional bias as the strict reference.",
    },
    "mode_errors": {
        "priority": "high",
        "action": "Resolve current-date live-path execution errors before considering go-live.",
    },
    "mode_timeouts": {
        "priority": "high",
        "action": "Resolve current-date live-path timeouts before considering go-live.",
    },
}

_LEARNING_REMEDIATION_MAP = {
    "learning_alerts": {
        "priority": "high",
        "action": "Review recent learning alerts and suspend funded trading until win-rate and false-breakout metrics recover.",
    },
    "learning_kill_switch": {
        "priority": "high",
        "action": "Keep kill-switch active and do not allow real orders until learning risk controls disengage.",
    },
}


def build_go_live_remediation_plan(
    *,
    failed_readiness_checks: list[str],
    failed_checklist_items: list[str],
    failed_reconciliation_flags: list[str] | None = None,
    failed_live_path_regression_checks: list[str] | None = None,
    failed_learning_checks: list[str] | None = None,
) -> list[dict[str, str]]:
    actions: list[dict[str, str]] = []
    for check_name in failed_readiness_checks:
        mapping = _READINESS_REMEDIATION_MAP.get(
            check_name,
            {
                "priority": "medium",
                "action": "Review the failed readiness check and add a concrete remediation task before go-live.",
            },
        )
        actions.append(
            {
                "category": "readiness",
                "key": check_name,
                "priority": mapping["priority"],
                "action": mapping["action"],
            }
        )

    for item_key in failed_checklist_items:
        mapping = _CHECKLIST_REMEDIATION_MAP.get(
            item_key,
            {
                "priority": "medium",
                "action": "Complete the checklist item and document the operator sign-off.",
            },
        )
        actions.append(
            {
                "category": "checklist",
                "key": item_key,
                "priority": mapping["priority"],
                "action": mapping["action"],
            }
        )

    for flag in (failed_reconciliation_flags or []):
        mapping = _RECONCILIATION_REMEDIATION_MAP.get(
            flag,
            {
                "priority": "medium",
                "action": "Review reconciliation anomalies and clear them before go-live.",
            },
        )
        actions.append(
            {
                "category": "reconciliation",
                "key": flag,
                "priority": mapping["priority"],
                "action": mapping["action"],
            }
        )

    for check_name in (failed_live_path_regression_checks or []):
        mapping = _LIVE_PATH_REGRESSION_REMEDIATION_MAP.get(
            check_name,
            {
                "priority": "medium",
                "action": "Review current-date live-path regression differences before go-live.",
            },
        )
        actions.append(
            {
                "category": "live_path_regression",
                "key": check_name,
                "priority": mapping["priority"],
                "action": mapping["action"],
            }
        )

    for check_name in (failed_learning_checks or []):
        mapping = _LEARNING_REMEDIATION_MAP.get(
            check_name,
            {
                "priority": "medium",
                "action": "Review learning-engine degradation before go-live.",
            },
        )
        actions.append(
            {
                "category": "learning",
                "key": check_name,
                "priority": mapping["priority"],
                "action": mapping["action"],
            }
        )

    priority_order = {"high": 0, "medium": 1, "low": 2}
    actions.sort(key=lambda item: (priority_order.get(item["priority"], 9), item["category"], item["key"]))
    return actions


def build_live_path_regression_gate(
    *,
    compare_live_regression_path: Path | None,
) -> dict[str, object]:
    if compare_live_regression_path is None or not compare_live_regression_path.exists():
        return {
            "enabled": compare_live_regression_path is not None,
            "path": None if compare_live_regression_path is None else str(compare_live_regression_path),
            "passed": False,
            "failed_checks": ["missing_live_path_regression"],
            "summary": {},
        }

    payload = json.loads(compare_live_regression_path.read_text(encoding="utf-8"))
    summary = dict(payload.get("summary", {}) or {})
    failed_checks: list[str] = []
    if int(summary.get("comparable_cases", 0) or 0) < 1:
        failed_checks.append("comparable_cases")
    if float(summary.get("exact_rating_agreement_rate", 0.0) or 0.0) < 1.0:
        failed_checks.append("exact_rating_agreement")
    if float(summary.get("direction_agreement_rate", 0.0) or 0.0) < 1.0:
        failed_checks.append("direction_agreement")
    if int(summary.get("full_errors", 0) or 0) > 0 or int(summary.get("fast_errors", 0) or 0) > 0:
        failed_checks.append("mode_errors")
    if int(summary.get("full_timeouts", 0) or 0) > 0 or int(summary.get("fast_timeouts", 0) or 0) > 0:
        failed_checks.append("mode_timeouts")
    return {
        "enabled": True,
        "path": str(compare_live_regression_path),
        "passed": len(failed_checks) == 0,
        "failed_checks": failed_checks,
        "summary": summary,
    }


def build_go_live_package(
    *,
    output_dir: Path,
    batch_summary_path: Path,
    shadow_db_path: Path | None = None,
    shadow_recent_days: int | None = None,
    readiness_report_path: Path | None = None,
    compare_live_regression_path: Path | None = None,
    live_smoke_result_path: Path | None = None,
    checklist_path: Path | None = None,
    mainline_state_path: Path | None = None,
) -> dict:
    from tradingagents.live import LiveReadinessReport, LiveTradingChecklist

    output_dir.mkdir(parents=True, exist_ok=True)
    repo_root = _repo_root()
    current_time_utc = dt.datetime.now(dt.timezone.utc)

    batch_summary = json.loads(batch_summary_path.read_text(encoding="utf-8"))
    if readiness_report_path is not None and readiness_report_path.exists():
        readiness_report = LiveReadinessReport.read_json(str(readiness_report_path))
        effective_readiness_report_path = readiness_report_path
    else:
        _summary, readiness_report = build_live_readiness_report_from_artifacts(
            batch_summary_path=batch_summary_path,
            shadow_db_path=shadow_db_path,
            shadow_recent_days=shadow_recent_days,
        )
        effective_readiness_report_path = output_dir / "live_readiness_report.json"
        readiness_report.write_json(str(effective_readiness_report_path))

    checklist = (
        LiveTradingChecklist.read_json(str(checklist_path))
        if checklist_path is not None and checklist_path.exists()
        else LiveTradingChecklist.default()
    )
    readiness_gate = _apply_readiness_gate_to_checklist(
        checklist,
        readiness_report_path=effective_readiness_report_path,
    )
    if checklist_path is not None:
        checklist_path.parent.mkdir(parents=True, exist_ok=True)
        checklist.write_json(str(checklist_path))
    live_smoke_result = (
        json.loads(live_smoke_result_path.read_text(encoding="utf-8"))
        if live_smoke_result_path is not None and live_smoke_result_path.exists()
        else {}
    )
    mainline_status = (
        _load_json_payload(mainline_state_path)
        if mainline_state_path is not None and mainline_state_path.exists()
        else {}
    )
    trade_date_et = str(live_smoke_result.get("trade_date") or "").strip()
    if not trade_date_et:
        trade_date_et = current_time_utc.astimezone(ZoneInfo("America/New_York")).strftime("%Y-%m-%d")
    live_approval_recovery_history_path = _default_live_approval_recovery_log_path(repo_root=repo_root)
    live_approval_recovery_summary = _summarize_live_approval_recovery_history(
        history_path=live_approval_recovery_history_path,
        current_time_utc=current_time_utc,
        trade_date_et=trade_date_et,
    )

    readiness_failed = [check.name for check in readiness_report.checks if not check.passed]
    checklist_failed = [item.key for item in checklist.items if not item.completed]
    reconciliation_summary = live_smoke_result.get("reconciliation_summary") or {}
    reconciliation_failed = list(reconciliation_summary.get("anomaly_flags", []) or [])
    projected_target_difference = dict(
        (reconciliation_summary.get("projected_target_difference") or {}) or {}
    )
    learning_control_state = dict(live_smoke_result.get("learning_control_state", {}) or {})
    kill_switch_state = dict(live_smoke_result.get("kill_switch_state", {}) or {})
    learning_failed: list[str] = []
    if list(learning_control_state.get("hard_block_learning_alerts", []) or []):
        learning_failed.append("learning_alerts")
    if bool(kill_switch_state.get("active")):
        learning_failed.append("learning_kill_switch")
    live_path_regression = build_live_path_regression_gate(
        compare_live_regression_path=compare_live_regression_path,
    )
    remediation_plan = build_go_live_remediation_plan(
        failed_readiness_checks=readiness_failed,
        failed_checklist_items=checklist_failed,
        failed_reconciliation_flags=reconciliation_failed,
        failed_live_path_regression_checks=list(live_path_regression.get("failed_checks", []) or []),
        failed_learning_checks=learning_failed,
    )
    overall_status = (
        "eligible_for_small_capital_go_live"
        if (
            readiness_report.passed
            and checklist.is_ready()
            and not reconciliation_failed
            and bool(live_path_regression.get("passed"))
        )
        else "not_ready"
    )

    package = {
        "generated_at_utc": current_time_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "overall_status": overall_status,
        "doc_path": str((repo_root / "GO_LIVE_CHECKLIST_ZH.md").resolve()),
        "batch_summary_path": str(batch_summary_path),
        "shadow_db_path": None if shadow_db_path is None else str(shadow_db_path),
        "shadow_recent_days": shadow_recent_days,
        "readiness_report_path": str(effective_readiness_report_path),
        "compare_live_regression_path": None if compare_live_regression_path is None else str(compare_live_regression_path),
        "checklist_path": None if checklist_path is None else str(checklist_path),
        "live_smoke_result_path": None if live_smoke_result_path is None else str(live_smoke_result_path),
        "mainline_state_path": None if mainline_state_path is None else str(mainline_state_path),
        "live_approval_recovery_history_path": str(live_approval_recovery_history_path),
        "readiness_report": readiness_report.to_dict(),
        "readiness_gate": readiness_gate,
        "live_path_regression": live_path_regression,
        "checklist": checklist.to_dict(),
        "checklist_ready": checklist.is_ready(),
        "failed_readiness_checks": readiness_failed,
        "failed_checklist_items": checklist_failed,
        "failed_reconciliation_flags": reconciliation_failed,
        "failed_learning_checks": learning_failed,
        "remediation_plan": remediation_plan,
        "live_approval_recovery_summary": live_approval_recovery_summary,
        "mainline_status": {
            "status": mainline_status.get("status"),
            "current_phase": mainline_status.get("current_phase") or mainline_status.get("stage"),
            "selected_candidate_label": mainline_status.get("selected_candidate_label"),
            "selected_candidate_comparison_mainline_ready": mainline_status.get("selected_candidate_comparison_mainline_ready"),
            "mainline_ready_candidate_labels": list(mainline_status.get("mainline_ready_candidate_labels", []) or []),
            "eligible_for_promotion": mainline_status.get("eligible_for_promotion"),
            "comparison_eligible_for_promotion": mainline_status.get("comparison_eligible_for_promotion"),
            "mainline_objective_gate": dict(mainline_status.get("mainline_objective_gate", {}) or {}),
        },
        "batch_summary_excerpt": {
            "completed_count": batch_summary.get("completed_count"),
            "error_count": batch_summary.get("error_count"),
            "performance": batch_summary.get("performance"),
            "snapshot_prefetch_summary": batch_summary.get("snapshot_prefetch_summary"),
            "signal_pipeline_summary": batch_summary.get("signal_pipeline_summary"),
        },
        "live_smoke_excerpt": {
            "trade_date": live_smoke_result.get("trade_date"),
            "approval_status": live_smoke_result.get("approval_status"),
            "watchlist_summary": live_smoke_result.get("watchlist_summary"),
            "watchlist_artifact_paths": live_smoke_result.get("watchlist_artifact_paths"),
            "reconciliation_summary": live_smoke_result.get("reconciliation_summary"),
            "projected_target_difference": projected_target_difference,
            "reconciliation_artifact_paths": live_smoke_result.get("reconciliation_artifact_paths"),
            "operator_artifact_paths": live_smoke_result.get("operator_artifact_paths"),
            "learning_control_state": learning_control_state,
            "kill_switch_state": kill_switch_state,
            "signal_runtime": {
                "signal_generation_duration_seconds": (live_smoke_result.get("signal_runtime") or {}).get("signal_generation_duration_seconds"),
                "snapshot_prefetch_summary": (live_smoke_result.get("signal_runtime") or {}).get("snapshot_prefetch_summary"),
                "execution_profile_summary": (live_smoke_result.get("signal_runtime") or {}).get("execution_profile_summary"),
                "learning_runtime": {
                    "prediction_count": (((live_smoke_result.get("signal_runtime") or {}).get("learning_runtime") or {}).get("prediction_count")),
                    "adjusted_count": (((live_smoke_result.get("signal_runtime") or {}).get("learning_runtime") or {}).get("adjusted_count")),
                    "suppressor_summary": (
                        ((((live_smoke_result.get("signal_runtime") or {}).get("learning_runtime") or {}).get("suppressor_summary", {}) or {}))
                    ),
                },
            },
        },
    }

    package_json_path = output_dir / "go_live_package.json"
    package_md_path = output_dir / "go_live_summary.md"
    package_json_path.write_text(json.dumps(package, indent=2, sort_keys=True), encoding="utf-8")

    lines = [
        f"# Go-Live Package - {package['generated_at_utc']}",
        "",
        f"- overall_status: {overall_status}",
        f"- readiness_passed: {readiness_report.passed}",
        f"- checklist_ready: {checklist.is_ready()}",
        f"- failed_readiness_checks: {readiness_failed}",
        f"- failed_checklist_items: {checklist_failed}",
        f"- failed_reconciliation_flags: {reconciliation_failed}",
        f"- remediation_count: {len(remediation_plan)}",
        "",
        "## Source Paths",
        "",
        f"- doc_path: {package['doc_path']}",
        f"- batch_summary_path: {package['batch_summary_path']}",
        f"- shadow_db_path: {package['shadow_db_path']}",
        f"- readiness_report_path: {package['readiness_report_path']}",
        f"- compare_live_regression_path: {package['compare_live_regression_path']}",
        f"- checklist_path: {package['checklist_path']}",
        f"- live_smoke_result_path: {package['live_smoke_result_path']}",
        f"- mainline_state_path: {package['mainline_state_path']}",
        f"- live_approval_recovery_history_path: {package['live_approval_recovery_history_path']}",
        "",
        "## Live Path Regression",
        "",
        f"- passed: {live_path_regression.get('passed')}",
        f"- failed_checks: {live_path_regression.get('failed_checks')}",
        f"- summary: {live_path_regression.get('summary')}",
        "",
        "## Live Smoke",
        "",
        f"- approval_status: {package['live_smoke_excerpt'].get('approval_status')}",
        f"- watchlist_summary: {package['live_smoke_excerpt'].get('watchlist_summary')}",
        f"- reconciliation_summary: {package['live_smoke_excerpt'].get('reconciliation_summary')}",
        f"- projected_target_difference: {package['live_smoke_excerpt'].get('projected_target_difference')}",
        f"- mainline_status: {package['mainline_status'].get('status')}",
        f"- mainline_phase: {package['mainline_status'].get('current_phase')}",
        f"- mainline_selected_candidate: {package['mainline_status'].get('selected_candidate_label')}",
        f"- mainline_selected_candidate_ready: {package['mainline_status'].get('selected_candidate_comparison_mainline_ready')}",
        f"- mainline_ready_candidate_labels: {package['mainline_status'].get('mainline_ready_candidate_labels')}",
        "",
        "## Live Approval Recovery",
        "",
        f"- status: {package['live_approval_recovery_summary'].get('status')}",
        f"- recent_entry_count: {package['live_approval_recovery_summary'].get('recent_entry_count')}",
        f"- recent_confirm_count: {package['live_approval_recovery_summary'].get('recent_confirm_count')}",
        f"- recent_reopen_count: {package['live_approval_recovery_summary'].get('recent_reopen_count')}",
        f"- current_trade_date_entry_count: {package['live_approval_recovery_summary'].get('current_trade_date_entry_count')}",
        f"- repeated_request_ids: {package['live_approval_recovery_summary'].get('repeated_request_ids')}",
        f"- latest_entry: {package['live_approval_recovery_summary'].get('latest_entry')}",
        "",
        "## Remediation Plan",
        "",
    ]
    if remediation_plan:
        for item in remediation_plan:
            lines.append(
                f"- [{item['priority']}] {item['category']}::{item['key']} -> {item['action']}"
            )
    else:
        lines.append("- none")
    lines.extend(
        [
        "",
        "## Live Artifact Paths",
        "",
        f"- watchlist_artifact_paths: {package['live_smoke_excerpt'].get('watchlist_artifact_paths')}",
        f"- reconciliation_artifact_paths: {package['live_smoke_excerpt'].get('reconciliation_artifact_paths')}",
        f"- operator_artifact_paths: {package['live_smoke_excerpt'].get('operator_artifact_paths')}",
        "",
        ]
    )
    package_md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "overall_status": overall_status,
        "go_live_package_json": str(package_json_path),
        "go_live_summary_md": str(package_md_path),
        "readiness_report_path": str(effective_readiness_report_path),
    }


def _round_to_step(value: float, *, step: float) -> float:
    if step <= 0:
        return round(value, 2)
    return round(round(value / step) * step, 2)


def _recommend_portfolio_beta_threshold(
    *,
    current_value: float,
    beta_summary: dict[str, object],
    performance: dict[str, object],
    live_risk_runtime: dict[str, object],
    shadow_capture_runtime: dict[str, object],
) -> dict[str, object]:
    trigger_ratio = float(beta_summary.get("beta_cap_triggered_ratio", 0.0) or 0.0)
    avg_abs_beta = float(beta_summary.get("avg_abs_projected_portfolio_beta", 0.0) or 0.0)
    max_beta = float(beta_summary.get("max_projected_portfolio_beta", 0.0) or 0.0)
    live_beta = live_risk_runtime.get("projected_portfolio_beta")
    shadow_beta = shadow_capture_runtime.get("projected_portfolio_beta")
    excess_return = float(performance.get("excess_total_return", 0.0) or 0.0)
    max_drawdown = abs(float(performance.get("max_drawdown", 0.0) or 0.0))

    action = "keep"
    suggested = float(current_value)
    reasons: list[str] = []

    if trigger_ratio >= 0.35 and (excess_return <= 0.0 or max_drawdown >= 0.08):
        action = "tighten"
        suggested = max(0.35, current_value - 0.10)
        reasons.append("beta_cap_triggered_frequently_with_weak_sample_out_performance")
    elif max_beta <= current_value * 0.45 and avg_abs_beta <= current_value * 0.35:
        action = "tighten"
        suggested = max(0.35, current_value - 0.05)
        reasons.append("observed_beta_is_well_below_the_current_limit")

    if live_beta is not None and float(live_beta) > current_value + 1e-9:
        action = "tighten"
        suggested = max(0.35, min(suggested, current_value - 0.10))
        reasons.append("live_projected_beta_exceeded_current_limit")
    if shadow_beta is not None and float(shadow_beta) > current_value + 1e-9:
        action = "tighten"
        suggested = max(0.35, min(suggested, current_value - 0.10))
        reasons.append("shadow_projected_beta_exceeded_current_limit")

    suggested = _round_to_step(suggested, step=0.05)
    if abs(suggested - current_value) < 1e-9:
        action = "keep"

    return {
        "parameter": "max_portfolio_beta",
        "current": round(float(current_value), 2),
        "suggested": round(float(suggested), 2),
        "action": action,
        "reasons": list(dict.fromkeys(reasons)) or ["insufficient_evidence_to_change_beta_limit"],
    }


def _recommend_inverse_hedge_weight_threshold(
    *,
    current_value: float,
    beta_summary: dict[str, object],
    live_smoke_result: dict[str, object],
    shadow_summary: dict[str, object],
) -> dict[str, object]:
    trigger_ratio = float(beta_summary.get("beta_cap_triggered_ratio", 0.0) or 0.0)
    hedge_day_ratio = float(beta_summary.get("hedge_day_ratio", 0.0) or 0.0)
    max_hedge_target_weight = float(beta_summary.get("max_hedge_target_weight", 0.0) or 0.0)
    drift_count = int((shadow_summary or {}).get("drift_count", 0) or 0)
    shadow_mean_drift = float(
        (((shadow_summary or {}).get("drift_summary") or {}).get("mean_adverse_drift_bps", 0.0) or 0.0)
    )
    live_hedge_summary = dict(
        ((live_smoke_result.get("watchlist_summary") or {}).get("hedge_summary", {})) or {}
    )

    action = "keep"
    suggested = float(current_value)
    reasons: list[str] = []

    if shadow_mean_drift > 25.0 and (hedge_day_ratio > 0.0 or int(live_hedge_summary.get("signal_count", 0) or 0) > 0):
        action = "tighten"
        suggested = max(0.05, current_value - 0.02)
        reasons.append("shadow_drift_is_high_while_hedges_are_active")
    elif trigger_ratio >= 0.25 and hedge_day_ratio == 0.0:
        action = "loosen"
        suggested = min(0.20, current_value + 0.03)
        reasons.append("beta_caps_trigger_without_any_hedge_participation")
    elif (
        trigger_ratio >= 0.25
        and hedge_day_ratio > 0.0
        and max_hedge_target_weight >= current_value * 0.9
        and shadow_mean_drift <= 15.0
    ):
        action = "loosen"
        suggested = min(0.20, current_value + 0.02)
        reasons.append("hedge_hits_current_weight_ceiling_while_drift_remains_controlled")

    if action == "loosen" and drift_count < 1:
        action = "keep"
        suggested = current_value
        reasons.append("insufficient_shadow_drift_samples_to_support_looser_hedge_limits")

    suggested = _round_to_step(suggested, step=0.01)
    if abs(suggested - current_value) < 1e-9:
        action = "keep"

    return {
        "parameter": "max_inverse_hedge_weight",
        "current": round(float(current_value), 2),
        "suggested": round(float(suggested), 2),
        "action": action,
        "reasons": list(dict.fromkeys(reasons)) or ["insufficient_evidence_to_change_hedge_weight_limit"],
    }


def build_risk_calibration_report(
    *,
    batch_summary_path: Path,
    output_path: Path | None = None,
    live_smoke_result_path: Path | None = None,
    shadow_capture_result_path: Path | None = None,
    shadow_summary_path: Path | None = None,
    current_max_portfolio_beta: float = 0.55,
    current_max_inverse_hedge_weight: float = 0.12,
) -> dict[str, object]:
    batch_summary = json.loads(batch_summary_path.read_text(encoding="utf-8"))
    live_smoke_result = (
        json.loads(live_smoke_result_path.read_text(encoding="utf-8"))
        if live_smoke_result_path is not None and live_smoke_result_path.exists()
        else {}
    )
    shadow_capture_result = (
        json.loads(shadow_capture_result_path.read_text(encoding="utf-8"))
        if shadow_capture_result_path is not None and shadow_capture_result_path.exists()
        else {}
    )
    shadow_summary = (
        json.loads(shadow_summary_path.read_text(encoding="utf-8"))
        if shadow_summary_path is not None and shadow_summary_path.exists()
        else {}
    )

    beta_summary = dict(batch_summary.get("beta_hedge_summary", {}) or {})
    performance = dict(
        batch_summary.get("after_cost_performance", batch_summary.get("performance", {})) or {}
    )
    live_risk_runtime = dict(live_smoke_result.get("risk_runtime", {}) or {})
    shadow_capture_runtime = dict(shadow_capture_result.get("risk_runtime", {}) or {})

    beta_recommendation = _recommend_portfolio_beta_threshold(
        current_value=current_max_portfolio_beta,
        beta_summary=beta_summary,
        performance=performance,
        live_risk_runtime=live_risk_runtime,
        shadow_capture_runtime=shadow_capture_runtime,
    )
    hedge_recommendation = _recommend_inverse_hedge_weight_threshold(
        current_value=current_max_inverse_hedge_weight,
        beta_summary=beta_summary,
        live_smoke_result=live_smoke_result,
        shadow_summary=shadow_summary,
    )

    report = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "artifact_paths": {
            "batch_summary_path": str(batch_summary_path),
            "live_smoke_result_path": None if live_smoke_result_path is None else str(live_smoke_result_path),
            "shadow_capture_result_path": None if shadow_capture_result_path is None else str(shadow_capture_result_path),
            "shadow_summary_path": None if shadow_summary_path is None else str(shadow_summary_path),
        },
        "observed": {
            "paper_beta_hedge_summary": beta_summary,
            "paper_performance": performance,
            "live_risk_runtime": live_risk_runtime,
            "live_watchlist_hedge_summary": (
                ((live_smoke_result.get("watchlist_summary") or {}).get("hedge_summary", {})) or {}
            ),
            "shadow_capture_risk_runtime": shadow_capture_runtime,
            "shadow_drift_summary": dict((shadow_summary.get("drift_summary") or {}) or {}),
        },
        "recommendations": {
            "max_portfolio_beta": beta_recommendation,
            "max_inverse_hedge_weight": hedge_recommendation,
        },
        "suggested_parameter_overrides": {
            "max_portfolio_beta": beta_recommendation["suggested"],
            "max_inverse_hedge_weight": hedge_recommendation["suggested"],
        },
        "validation_guidance": [
            "Run another 20 to 40 executable paper days after changing risk limits.",
            "Compare projected beta, hedge day ratio, and after-cost excess return before promoting new limits.",
            "Do not loosen hedge limits if shadow mean adverse drift exceeds 25 bps.",
        ],
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")

    return report


def build_paper_attribution_report(
    *,
    batch_summary_path: Path,
    snapshots_db_path: Path | None = None,
    output_path: Path | None = None,
) -> dict[str, object]:
    batch_summary = json.loads(batch_summary_path.read_text(encoding="utf-8"))
    db_path = snapshots_db_path or (batch_summary_path.parent / "paper_snapshots.db")

    if not db_path.exists():
        raise FileNotFoundError(f"Snapshot DB not found: {db_path}")

    import sqlite3

    with sqlite3.connect(db_path) as connection:
        equity_rows = connection.execute(
            """
            SELECT snapshot_date, cash, market_value, nav, realized_pnl, unrealized_pnl, fees_paid
            FROM account_snapshots
            ORDER BY snapshot_date
            """
        ).fetchall()
        position_rows = connection.execute(
            """
            SELECT snapshot_date, ticker, quantity, average_cost, last_price, holding_days, metadata_json
            FROM position_snapshots
            ORDER BY snapshot_date, ticker
            """
        ).fetchall()

    risk_history = list(batch_summary.get("risk_runtime_history", []) or [])
    risk_by_date = {
        str(item.get("trade_date")): dict(item)
        for item in risk_history
        if item.get("trade_date") is not None
    }
    hedge_tickers = {
        str(item).strip().upper()
        for item in ((batch_summary.get("beta_hedge_summary") or {}).get("hedge_tickers", []) or [])
        if str(item).strip()
    }
    if not hedge_tickers:
        hedge_tickers = {"SH"}

    positions_by_date: dict[str, dict[str, dict[str, float]]] = {}
    for snapshot_date, ticker, quantity, average_cost, last_price, holding_days, metadata_json in position_rows:
        positions_by_date.setdefault(str(snapshot_date), {})[str(ticker).upper()] = {
            "quantity": float(quantity),
            "average_cost": float(average_cost),
            "last_price": 0.0 if last_price is None else float(last_price),
            "holding_days": int(holding_days),
            "metadata": {} if metadata_json in {None, ""} else json.loads(metadata_json),
        }

    equity_curve: list[dict[str, object]] = []
    ticker_pnl: dict[str, float] = {}
    stock_leg_pnl = 0.0
    hedge_leg_pnl = 0.0

    previous_positions: dict[str, dict[str, float]] = {}
    previous_nav: float | None = None
    previous_realized_pnl: float | None = None
    previous_unrealized_pnl: float | None = None
    previous_fees_paid: float | None = None
    for snapshot_date, cash, market_value, nav, realized_pnl, unrealized_pnl, fees_paid in equity_rows:
        date_key = str(snapshot_date)
        current_positions = positions_by_date.get(date_key, {})
        daily_ticker_pnl: dict[str, float] = {}
        position_change_events: list[dict[str, object]] = []
        all_tickers = sorted(set(previous_positions) | set(current_positions))
        for ticker in all_tickers:
            previous_position = previous_positions.get(ticker)
            current_position = current_positions.get(ticker)
            previous_last_price = 0.0 if previous_position is None else float(previous_position.get("last_price", 0.0) or 0.0)
            current_last_price = 0.0 if current_position is None else float(current_position.get("last_price", 0.0) or 0.0)
            previous_quantity = 0.0 if previous_position is None else float(previous_position.get("quantity", 0.0) or 0.0)
            current_quantity = 0.0 if current_position is None else float(current_position.get("quantity", 0.0) or 0.0)

            daily_pnl = 0.0
            if previous_position is not None:
                daily_pnl += previous_quantity * (current_last_price - previous_last_price)
            if previous_position is None and current_position is not None:
                average_cost = float(current_position.get("average_cost", 0.0) or 0.0)
                daily_pnl += current_quantity * (current_last_price - average_cost)
            daily_ticker_pnl[ticker] = daily_pnl
            ticker_pnl[ticker] = ticker_pnl.get(ticker, 0.0) + daily_pnl
            if ticker in hedge_tickers:
                hedge_leg_pnl += daily_pnl
            else:
                stock_leg_pnl += daily_pnl

            quantity_delta = current_quantity - previous_quantity
            if abs(quantity_delta) > 1e-9 or (
                previous_position is not None and current_position is None
            ):
                change_type = None
                if previous_position is None and current_position is not None:
                    change_type = "opened"
                elif previous_position is not None and current_position is None:
                    change_type = "closed"
                elif previous_quantity == 0 and current_quantity != 0:
                    change_type = "opened"
                elif previous_quantity != 0 and current_quantity == 0:
                    change_type = "closed"
                elif previous_quantity * current_quantity < 0:
                    change_type = "reversed"
                elif abs(current_quantity) > abs(previous_quantity):
                    change_type = "increased"
                elif abs(current_quantity) < abs(previous_quantity):
                    change_type = "reduced"
                if change_type is not None:
                    reference_position = current_position or previous_position or {}
                    reference_metadata = dict(reference_position.get("metadata", {}) or {})
                    position_change_events.append(
                        {
                            "ticker": ticker,
                            "change_type": change_type,
                            "previous_quantity": round(previous_quantity, 6),
                            "current_quantity": round(current_quantity, 6),
                            "quantity_delta": round(quantity_delta, 6),
                            "signal_id": reference_metadata.get("signal_id"),
                            "source": reference_metadata.get("source"),
                            "opened_signal_rating": reference_metadata.get("opened_signal_rating"),
                            "is_hedge_position": bool(reference_metadata.get("is_hedge_position")),
                        }
                    )

        gross_exposure_ratio = 0.0
        if float(nav) > 0:
            gross_exposure_ratio = sum(
                abs(float(position.get("quantity", 0.0) or 0.0) * float(position.get("last_price", 0.0) or 0.0))
                for position in current_positions.values()
            ) / float(nav)

        hedge_market_value = sum(
            float(position.get("quantity", 0.0) or 0.0) * float(position.get("last_price", 0.0) or 0.0)
            for ticker, position in current_positions.items()
            if ticker in hedge_tickers
        )
        hedge_weight = 0.0 if float(nav) <= 0 else hedge_market_value / float(nav)
        position_trace = []
        for ticker, position in sorted(current_positions.items()):
            market_value_for_ticker = (
                float(position.get("quantity", 0.0) or 0.0)
                * float(position.get("last_price", 0.0) or 0.0)
            )
            metadata = dict(position.get("metadata", {}) or {})
            position_trace.append(
                {
                    "ticker": ticker,
                    "quantity": round(float(position.get("quantity", 0.0) or 0.0), 6),
                    "average_cost": round(float(position.get("average_cost", 0.0) or 0.0), 6),
                    "last_price": round(float(position.get("last_price", 0.0) or 0.0), 6),
                    "market_value": round(market_value_for_ticker, 6),
                    "holding_days": int(position.get("holding_days", 0) or 0),
                    "signal_id": metadata.get("signal_id"),
                    "source": metadata.get("source"),
                    "opened_signal_rating": metadata.get("opened_signal_rating"),
                    "is_hedge_position": bool(metadata.get("is_hedge_position")),
                }
            )
        equity_curve.append(
            {
                "snapshot_date": date_key,
                "nav": float(nav),
                "cash": float(cash),
                "market_value": float(market_value),
                "realized_pnl": float(realized_pnl),
                "unrealized_pnl": float(unrealized_pnl),
                "fees_paid": float(fees_paid),
                "daily_realized_pnl_change": (
                    None
                    if previous_realized_pnl is None
                    else round(float(realized_pnl) - float(previous_realized_pnl), 6)
                ),
                "daily_unrealized_pnl_change": (
                    None
                    if previous_unrealized_pnl is None
                    else round(float(unrealized_pnl) - float(previous_unrealized_pnl), 6)
                ),
                "daily_fees_paid_change": (
                    None
                    if previous_fees_paid is None
                    else round(float(fees_paid) - float(previous_fees_paid), 6)
                ),
                "daily_return": (
                    None
                    if previous_nav is None or float(previous_nav) <= 0
                    else round((float(nav) / float(previous_nav)) - 1.0, 6)
                ),
                "gross_exposure_ratio": round(gross_exposure_ratio, 6),
                "hedge_weight": round(hedge_weight, 6),
                "projected_portfolio_beta": (
                    None
                    if date_key not in risk_by_date
                    else risk_by_date[date_key].get("projected_portfolio_beta")
                ),
                "daily_ticker_pnl": {
                    ticker: round(value, 6)
                    for ticker, value in daily_ticker_pnl.items()
                    if abs(value) > 1e-9
                },
                "daily_position_changes": position_change_events,
                "positions": position_trace,
            }
        )
        previous_positions = current_positions
        previous_nav = float(nav)
        previous_realized_pnl = float(realized_pnl)
        previous_unrealized_pnl = float(unrealized_pnl)
        previous_fees_paid = float(fees_paid)

    attribution = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "artifact_paths": {
            "batch_summary_path": str(batch_summary_path),
            "snapshots_db_path": str(db_path),
        },
        "accounting_summary": dict(batch_summary.get("accounting_summary", {}) or {}),
        "summary": {
            "completed_count": int(batch_summary.get("completed_count", 0) or 0),
            "signal_source_summary": dict(batch_summary.get("signal_source_summary", {}) or {}),
            "trade_activity": dict(batch_summary.get("trade_activity", {}) or {}),
            "beta_hedge_summary": dict(batch_summary.get("beta_hedge_summary", {}) or {}),
            "after_cost_performance": dict(
                batch_summary.get("after_cost_performance", batch_summary.get("performance", {})) or {}
            ),
        },
        "pnl_attribution": {
            "stock_leg_pnl": round(stock_leg_pnl, 6),
            "hedge_leg_pnl": round(hedge_leg_pnl, 6),
            "combined_leg_pnl": round(stock_leg_pnl + hedge_leg_pnl, 6),
            "ticker_pnl": {
                ticker: round(value, 6)
                for ticker, value in sorted(ticker_pnl.items())
                if abs(value) > 1e-9
            },
            "top_contributors": [
                {"ticker": ticker, "pnl": round(value, 6)}
                for ticker, value in sorted(ticker_pnl.items(), key=lambda item: item[1], reverse=True)[:5]
            ],
            "top_detractors": [
                {"ticker": ticker, "pnl": round(value, 6)}
                for ticker, value in sorted(ticker_pnl.items(), key=lambda item: item[1])[:5]
            ],
        },
        "risk_trace": equity_curve,
        "interpretation": {
            "primary_signal_source": max(
                dict(batch_summary.get("signal_source_summary", {}) or {}) or {"unknown": 0},
                key=lambda key: (batch_summary.get("signal_source_summary", {}) or {}).get(key, 0),
            ),
            "regime_comment": (
                "Current sample is dominated by hedge-led exposure."
                if abs(hedge_leg_pnl) >= abs(stock_leg_pnl)
                else "Current sample is dominated by stock-leg exposure."
            ),
        },
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(attribution, indent=2, sort_keys=True), encoding="utf-8")

    return attribution


def build_adaptive_override_validation_report(
    *,
    batch_summary_path: Path,
    output_path: Path | None = None,
) -> dict[str, object]:
    batch_summary = json.loads(batch_summary_path.read_text(encoding="utf-8"))
    allocation_paths = dict(batch_summary.get("allocation_diagnostics_paths", {}) or {})

    if not allocation_paths:
        raise ValueError("Batch summary does not contain allocation_diagnostics_paths.")

    from tradingagents.dataflows import HistoricalDataProvider

    provider = HistoricalDataProvider(
        config=build_runtime_graph_config(
            historical_mode=True,
            fast_mode=True,
            require_api_key=False,
        )
    )

    events: list[dict[str, object]] = []
    applied_without_intent: list[dict[str, object]] = []
    by_ticker: dict[str, dict[str, object]] = {}

    for trade_date, path_value in sorted(allocation_paths.items()):
        diagnostics_path = _resolve_repo_path(path_value)
        if not diagnostics_path.exists():
            continue
        payload = json.loads(diagnostics_path.read_text(encoding="utf-8"))
        for row in list(payload.get("rows", []) or []):
            signal_payload = dict(row.get("signal", {}) or {})
            metadata = dict(signal_payload.get("metadata", {}) or {})
            override = dict(metadata.get("adaptive_external_override", {}) or {})
            if not override.get("applied"):
                continue

            ticker = str(row.get("ticker", "")).strip().upper()
            intent = dict(row.get("final_intent", {}) or {})
            if not intent:
                applied_without_intent.append(
                    {
                        "trade_date": trade_date,
                        "ticker": ticker,
                        "suppression_reasons": list(row.get("suppression_reasons", []) or []),
                        "override": override,
                    }
                )
                continue

            side = str(intent.get("side", "BUY") or "BUY").upper()
            quantity_hint = float(intent.get("quantity_hint", 0.0) or 0.0)
            execution_bar = provider.get_next_bar_after(ticker, trade_date)
            open_price = float(execution_bar["open"])
            close_price = float(execution_bar["close"])
            direction = 1.0 if side == "BUY" else -1.0
            markout_return = 0.0 if open_price <= 0 else direction * ((close_price / open_price) - 1.0)
            markout_pnl = quantity_hint * direction * (close_price - open_price)
            event = {
                "trade_date": trade_date,
                "ticker": ticker,
                "side": side,
                "quantity_hint": round(quantity_hint, 6),
                "execution_open": round(open_price, 6),
                "execution_close": round(close_price, 6),
                "markout_return": round(markout_return, 6),
                "markout_pnl": round(markout_pnl, 6),
                "win": bool(markout_pnl > 0),
                "override": override,
                "suppression_reasons": list(row.get("suppression_reasons", []) or []),
            }
            events.append(event)

            ticker_summary = by_ticker.setdefault(
                ticker,
                {
                    "event_count": 0,
                    "win_count": 0,
                    "markout_pnl": 0.0,
                    "markout_returns": [],
                },
            )
            ticker_summary["event_count"] = int(ticker_summary["event_count"]) + 1
            ticker_summary["win_count"] = int(ticker_summary["win_count"]) + (1 if event["win"] else 0)
            ticker_summary["markout_pnl"] = float(ticker_summary["markout_pnl"]) + float(markout_pnl)
            ticker_summary["markout_returns"].append(float(markout_return))

    evaluated_count = len(events)
    win_count = sum(1 for item in events if item["win"])
    total_markout_pnl = sum(float(item["markout_pnl"]) for item in events)
    avg_markout_return = (
        0.0
        if not events
        else sum(float(item["markout_return"]) for item in events) / len(events)
    )

    report = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "artifact_paths": {
            "batch_summary_path": str(batch_summary_path),
            "allocation_diagnostics_paths": allocation_paths,
        },
        "summary": {
            "applied_override_count": int(
                ((batch_summary.get("adaptive_external_override_summary") or {}).get("applied_count", 0) or 0)
            ),
            "executed_override_count": evaluated_count,
            "applied_without_intent_count": len(applied_without_intent),
            "win_count": win_count,
            "win_rate": 0.0 if evaluated_count == 0 else round(win_count / evaluated_count, 6),
            "avg_markout_return": round(avg_markout_return, 6),
            "total_markout_pnl": round(total_markout_pnl, 6),
        },
        "events": events,
        "applied_without_intent": applied_without_intent,
        "by_ticker": {
            ticker: {
                "event_count": int(item["event_count"]),
                "win_count": int(item["win_count"]),
                "win_rate": 0.0
                if int(item["event_count"]) == 0
                else round(int(item["win_count"]) / int(item["event_count"]), 6),
                "total_markout_pnl": round(float(item["markout_pnl"]), 6),
                "avg_markout_return": round(
                    0.0
                    if not item["markout_returns"]
                    else sum(float(value) for value in item["markout_returns"]) / len(item["markout_returns"]),
                    6,
                ),
            }
            for ticker, item in sorted(by_ticker.items())
        },
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")

    return report


def _external_candidate_experience_index(
    experience_db_path: Path,
) -> dict[tuple[str, str, str], dict[str, object]]:
    import sqlite3

    if not experience_db_path.exists():
        return {}

    with sqlite3.connect(experience_db_path) as connection:
        rows = connection.execute(
            """
            SELECT trade_date, ticker, run_tag, prediction_json, label_json, labels_json, context_json
            FROM signal_experiences
            ORDER BY id ASC
            """
        ).fetchall()

    index: dict[tuple[str, str, str], dict[str, object]] = {}
    for trade_date, ticker, run_tag, prediction_json, label_json, labels_json, context_json in rows:
        key = (
            str(trade_date),
            str(ticker).strip().upper(),
            str(run_tag or "").strip(),
        )
        try:
            prediction = json.loads(prediction_json or "{}")
        except Exception:
            prediction = {}
        try:
            label = json.loads(label_json or "{}")
        except Exception:
            label = {}
        try:
            labels = json.loads(labels_json or "{}")
        except Exception:
            labels = {}
        try:
            context = json.loads(context_json or "{}")
        except Exception:
            context = {}
        if not label and isinstance(labels, dict):
            label = (
                dict(labels.get("5", {}) or {})
                or next((dict(value) for value in labels.values() if isinstance(value, dict)), {})
            )
        index[key] = {
            "prediction": prediction,
            "label": label,
            "context": context,
        }
    return index


def build_external_candidate_failure_report(
    *,
    batch_summary_path: Path,
    experience_db_path: Path | None = None,
    output_path: Path | None = None,
) -> dict[str, object]:
    batch_summary = json.loads(batch_summary_path.read_text(encoding="utf-8"))
    signal_paths = dict(batch_summary.get("signal_diagnostics_paths", {}) or {})
    allocation_paths = dict(batch_summary.get("allocation_diagnostics_paths", {}) or {})
    if not signal_paths:
        raise ValueError("Batch summary does not contain signal_diagnostics_paths.")

    artifact_paths = _learning_artifact_paths(
        experience_db_path=experience_db_path,
    )
    experience_index = _external_candidate_experience_index(
        Path(artifact_paths["experience_db_path"])
    )
    run_tag = str(batch_summary_path.parent.resolve())

    events: list[dict[str, object]] = []
    by_ticker: dict[str, dict[str, object]] = {}
    failure_reason_counts: Counter[str] = Counter()
    external_candidate_tickers_seen: set[str] = set()

    for trade_date, signal_path_value in sorted(signal_paths.items()):
        signal_path = _resolve_repo_path(signal_path_value)
        allocation_path = _resolve_repo_path(allocation_paths.get(trade_date, ""))
        if not signal_path.exists():
            continue
        signal_payload = json.loads(signal_path.read_text(encoding="utf-8"))
        allocation_payload = (
            {}
            if not allocation_path.exists()
            else json.loads(allocation_path.read_text(encoding="utf-8"))
        )
        allocation_rows_by_ticker = {
            str(item.get("ticker", "")).strip().upper(): dict(item)
            for item in list(allocation_payload.get("rows", []) or [])
            if str(item.get("ticker", "")).strip()
        }

        for row in list(signal_payload.get("rows", []) or []):
            ticker = str(row.get("ticker", "")).strip().upper()
            if not ticker:
                continue
            adaptive_universe = dict(row.get("adaptive_universe", {}) or {})
            adaptive_candidate_context = dict(row.get("adaptive_candidate_context", {}) or {})
            selected_external = bool(adaptive_universe.get("selected_external")) or bool(
                adaptive_candidate_context.get("selected_external")
            )
            allocation_row = allocation_rows_by_ticker.get(ticker, {})
            forced_exit = bool(allocation_row.get("forced_exit_intent"))
            if selected_external:
                external_candidate_tickers_seen.add(ticker)
            if not selected_external and not (forced_exit and ticker in external_candidate_tickers_seen):
                continue

            final_trade_signal = dict(row.get("final_trade_signal", {}) or {})
            signal_metadata = dict(final_trade_signal.get("metadata", {}) or {})
            cross_sectional = dict(signal_metadata.get("cross_sectional_selection", {}) or {})
            adaptive_meta = dict(signal_metadata.get("adaptive_candidate_context", {}) or adaptive_candidate_context)
            suppression_reasons = list(allocation_row.get("suppression_reasons", []) or [])
            for reason in suppression_reasons:
                failure_reason_counts[str(reason)] += 1

            experience = dict(experience_index.get((str(trade_date), ticker, run_tag), {}) or {})
            prediction = dict(experience.get("prediction", {}) or {})
            label = dict(experience.get("label", {}) or {})

            event = {
                "trade_date": trade_date,
                "ticker": ticker,
                "selected_external": selected_external,
                "selected_rank": adaptive_universe.get("selected_rank"),
                "selection_score": adaptive_candidate_context.get("selection_score"),
                "adaptive_score": adaptive_universe.get("score"),
                "final_rating": row.get("final_rating"),
                "final_confidence": final_trade_signal.get("confidence"),
                "target_weight_hint": final_trade_signal.get("target_weight_hint"),
                "position_action_hint": signal_metadata.get("position_action_hint"),
                "intent_generated": bool(allocation_row.get("final_intent")),
                "forced_exit": bool(allocation_row.get("forced_exit_intent")),
                "suppression_reasons": suppression_reasons,
                "cross_sectional_selection": cross_sectional,
                "adaptive_candidate_context": adaptive_meta,
                "predicted_expected_return": prediction.get("expected_return"),
                "predicted_directional_probability": prediction.get("directional_success_probability"),
                "after_cost_directional_return": label.get("after_cost_directional_return"),
                "after_cost_directional_success": label.get("after_cost_directional_success"),
                "market_regime": dict(experience.get("context", {}) or {}).get("market_regime"),
            }
            events.append(event)

            ticker_summary = by_ticker.setdefault(
                ticker,
                {
                    "selected_count": 0,
                    "event_count": 0,
                    "intent_count": 0,
                    "forced_exit_count": 0,
                    "buyish_count": 0,
                    "selection_scores": [],
                    "predicted_expected_returns": [],
                    "predicted_directional_probabilities": [],
                    "after_cost_directional_returns": [],
                    "failure_reason_counts": Counter(),
                    "selected_dates": [],
                },
            )
            ticker_summary["event_count"] += 1
            ticker_summary["selected_count"] += 1 if selected_external else 0
            ticker_summary["intent_count"] += 1 if event["intent_generated"] else 0
            ticker_summary["forced_exit_count"] += 1 if event["forced_exit"] else 0
            ticker_summary["buyish_count"] += 1 if str(event["final_rating"]) in {"BUY", "OVERWEIGHT"} else 0
            if event["selection_score"] is not None:
                ticker_summary["selection_scores"].append(float(event["selection_score"]))
            if event["predicted_expected_return"] is not None:
                ticker_summary["predicted_expected_returns"].append(float(event["predicted_expected_return"]))
            if event["predicted_directional_probability"] is not None:
                ticker_summary["predicted_directional_probabilities"].append(float(event["predicted_directional_probability"]))
            if event["after_cost_directional_return"] is not None:
                ticker_summary["after_cost_directional_returns"].append(float(event["after_cost_directional_return"]))
            if selected_external:
                ticker_summary["selected_dates"].append(trade_date)
            for reason in suppression_reasons:
                ticker_summary["failure_reason_counts"][str(reason)] += 1

    report = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "artifact_paths": {
            "batch_summary_path": str(batch_summary_path),
            "experience_db_path": artifact_paths["experience_db_path"],
            "signal_diagnostics_paths": signal_paths,
            "allocation_diagnostics_paths": allocation_paths,
        },
        "summary": {
            "external_candidate_event_count": len(events),
            "ticker_count": len(by_ticker),
            "intent_generated_count": sum(1 for item in events if item["intent_generated"]),
            "forced_exit_count": sum(1 for item in events if item["forced_exit"]),
            "buyish_count": sum(1 for item in events if str(item["final_rating"]) in {"BUY", "OVERWEIGHT"}),
            "failure_reason_counts": dict(sorted(failure_reason_counts.items())),
        },
        "events": events,
        "by_ticker": {
            ticker: {
                "event_count": int(item["event_count"]),
                "selected_count": int(item["selected_count"]),
                "intent_count": int(item["intent_count"]),
                "forced_exit_count": int(item["forced_exit_count"]),
                "buyish_count": int(item["buyish_count"]),
                "avg_selection_score": (
                    None
                    if not item["selection_scores"]
                    else round(sum(item["selection_scores"]) / len(item["selection_scores"]), 6)
                ),
                "avg_predicted_expected_return": (
                    None
                    if not item["predicted_expected_returns"]
                    else round(sum(item["predicted_expected_returns"]) / len(item["predicted_expected_returns"]), 6)
                ),
                "avg_predicted_directional_probability": (
                    None
                    if not item["predicted_directional_probabilities"]
                    else round(sum(item["predicted_directional_probabilities"]) / len(item["predicted_directional_probabilities"]), 6)
                ),
                "avg_after_cost_directional_return": (
                    None
                    if not item["after_cost_directional_returns"]
                    else round(sum(item["after_cost_directional_returns"]) / len(item["after_cost_directional_returns"]), 6)
                ),
                "failure_reason_counts": dict(sorted(item["failure_reason_counts"].items())),
                "selected_dates": list(item["selected_dates"]),
            }
            for ticker, item in sorted(by_ticker.items())
        },
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")

    return report


def build_false_breakout_report(
    *,
    experience_db_path: Path | None = None,
    recent_days: int = 30,
    horizon_days: int | None = None,
    run_tag_filter: str | None = None,
    batch_summary_path: Path | None = None,
    output_path: Path | None = None,
) -> dict[str, object]:
    from tradingagents.learning import (
        ExperienceStore,
        LearningPrediction,
        PRIMARY_LABEL_HORIZON,
        build_learning_monitor_payload,
    )

    artifact_paths = _learning_artifact_paths(
        experience_db_path=experience_db_path,
    )
    resolved_experience_db_path = Path(artifact_paths["experience_db_path"])
    store = ExperienceStore(str(resolved_experience_db_path))
    labeled = list(store.load_labeled())
    signal_diagnostic_rating_index: dict[tuple[str, str, str], str] = {}
    signal_diagnostic_actionable_index: dict[tuple[str, str, str], bool] = {}
    if batch_summary_path is not None and Path(batch_summary_path).exists():
        batch_summary = json.loads(Path(batch_summary_path).read_text(encoding="utf-8"))
        signal_diagnostics_paths = dict(batch_summary.get("signal_diagnostics_paths", {}) or {})
        for trade_date, signal_path_value in signal_diagnostics_paths.items():
            signal_path = _resolve_repo_path(signal_path_value)
            if not signal_path.exists():
                continue
            signal_payload = json.loads(signal_path.read_text(encoding="utf-8"))
            for row in list(signal_payload.get("rows", []) or []):
                ticker = str(row.get("ticker", "")).strip().upper()
                if not ticker:
                    continue
                final_trade_signal = dict(row.get("final_trade_signal", {}) or {})
                final_trade_metadata = dict(final_trade_signal.get("metadata", {}) or {})
                signal_id = str(final_trade_metadata.get("signal_id", "") or "").strip()
                final_rating = str(
                    final_trade_signal.get("rating") or row.get("final_rating") or ""
                ).strip().upper()
                key = (str(trade_date), ticker, signal_id)
                signal_diagnostic_rating_index[key] = final_rating
                signal_diagnostic_actionable_index[key] = final_rating in {"BUY", "OVERWEIGHT"}
                fallback_key = (str(trade_date), ticker, "")
                signal_diagnostic_rating_index.setdefault(fallback_key, final_rating)
                signal_diagnostic_actionable_index.setdefault(
                    fallback_key,
                    final_rating in {"BUY", "OVERWEIGHT"},
                )

    if horizon_days is None:
        monitor_payload = build_learning_monitor_payload(
            experience_db_path=resolved_experience_db_path,
            meta_model_path=artifact_paths["meta_model_path"],
            challenger_model_path=artifact_paths["challenger_meta_model_path"],
        )
        effective_horizon_days = int(
            monitor_payload.get("primary_horizon_days", PRIMARY_LABEL_HORIZON) or PRIMARY_LABEL_HORIZON
        )
    else:
        effective_horizon_days = int(horizon_days)

    trade_dates = sorted({str(item.trade_date) for item in labeled if item.trade_date})
    if trade_dates:
        reference_date = pd.Timestamp(trade_dates[-1])
        threshold = reference_date - pd.Timedelta(days=max(int(recent_days), 1))
        recent_labeled = [
            item
            for item in labeled
            if pd.Timestamp(item.trade_date) >= threshold
        ]
    else:
        recent_labeled = []

    resolved_run_tag_filter = (
        None
        if batch_summary_path is None
        else str(Path(batch_summary_path).resolve().parent)
    )
    if run_tag_filter:
        resolved_run_tag_filter = str(run_tag_filter)

    events: list[dict[str, object]] = []
    by_ticker: dict[str, dict[str, object]] = {}
    by_source: Counter[str] = Counter()
    by_regime: Counter[str] = Counter()
    by_channel: Counter[str] = Counter()
    by_run_tag: Counter[str] = Counter()
    adjusted_rating_counts: Counter[str] = Counter()

    for item in recent_labeled:
        if resolved_run_tag_filter and str(item.run_tag) != resolved_run_tag_filter:
            continue
        adjusted_signal_payload = dict(item.adjusted_signal_payload or item.signal_payload or {})
        signal_payload = dict(item.signal_payload or {})
        adjusted_rating = str(adjusted_signal_payload.get("rating", "") or "").upper()
        if adjusted_rating not in {"BUY", "OVERWEIGHT"}:
            continue

        feature_values = dict(item.feature_values or {})
        thesis = str(
            adjusted_signal_payload.get("thesis")
            or signal_payload.get("thesis")
            or ""
        ).strip().lower()
        if not (
            _feature_snapshot_is_breakout_candidate_local(feature_values)
            or "breakout" in thesis
        ):
            continue

        label = item.labels_by_horizon.get(effective_horizon_days) or item.label
        if label is None or label.after_cost_directional_return is None:
            continue
        if float(label.after_cost_directional_return) > -0.01:
            continue

        adjusted_metadata = dict(adjusted_signal_payload.get("metadata", {}) or {})
        signal_metadata = dict(signal_payload.get("metadata", {}) or {})
        prediction_payload = dict(item.prediction or {})
        prediction = None if not prediction_payload else LearningPrediction.from_dict(prediction_payload)
        market_regime = str((item.context or {}).get("market_regime", "unknown") or "unknown")
        source = str(
            adjusted_metadata.get("source")
            or signal_metadata.get("source")
            or "unknown"
        ).strip().lower()
        diagnostic_key = (
            str(item.trade_date),
            str(item.ticker).strip().upper(),
            str(item.signal_id or "").strip(),
        )
        diagnostic_final_rating = signal_diagnostic_rating_index.get(
            diagnostic_key,
            signal_diagnostic_rating_index.get(
                (str(item.trade_date), str(item.ticker).strip().upper(), ""),
            ),
        )
        actionable_after_runtime_veto = signal_diagnostic_actionable_index.get(
            diagnostic_key,
            signal_diagnostic_actionable_index.get(
                (str(item.trade_date), str(item.ticker).strip().upper(), ""),
                adjusted_rating in {"BUY", "OVERWEIGHT"},
            ),
        )

        event = {
            "trade_date": str(item.trade_date),
            "ticker": str(item.ticker),
            "channel": str(item.channel),
            "run_tag": str(item.run_tag),
            "signal_id": item.signal_id,
            "market_regime": market_regime,
            "source": source,
            "original_rating": str(signal_payload.get("rating", "") or "").upper(),
            "adjusted_rating": adjusted_rating,
            "diagnostic_final_rating": diagnostic_final_rating,
            "actionable_after_runtime_veto": bool(actionable_after_runtime_veto),
            "original_confidence": (
                None if signal_payload.get("confidence") is None else float(signal_payload.get("confidence"))
            ),
            "adjusted_confidence": (
                None
                if adjusted_signal_payload.get("confidence") is None
                else float(adjusted_signal_payload.get("confidence"))
            ),
            "target_weight_hint": adjusted_signal_payload.get("target_weight_hint"),
            "position_action_hint": adjusted_metadata.get("position_action_hint"),
            "holding_horizon_days": adjusted_signal_payload.get("holding_horizon_days"),
            "stop_loss_pct": adjusted_signal_payload.get("stop_loss_pct"),
            "take_profit_pct": adjusted_signal_payload.get("take_profit_pct"),
            "predicted_directional_probability": (
                None if prediction is None else prediction.directional_success_probability
            ),
            "predicted_expected_return": (
                None if prediction is None else prediction.expected_return
            ),
            "predicted_sample_count": (
                None if prediction is None else prediction.sample_count
            ),
            "after_cost_directional_return": float(label.after_cost_directional_return),
            "after_cost_directional_success": label.after_cost_directional_success,
            "forward_return": float(label.forward_return),
            "max_favorable_excursion": label.max_favorable_excursion,
            "max_adverse_excursion": label.max_adverse_excursion,
            "estimated_round_trip_cost_bps": label.estimated_round_trip_cost_bps,
            "learning_overlay_notes": list(
                (((adjusted_metadata.get("learning_overlay") or {}).get("notes")) or [])
            ),
            "learning_suppressor_flags": list(
                (((adjusted_metadata.get("learning_overlay") or {}).get("suppressor_flags")) or [])
            ),
            "feature_snapshot": {
                key: feature_values.get(key)
                for key in (
                    "return_5d",
                    "return_20d",
                    "ma_gap_5_20",
                    "ma_gap_20_60",
                    "distance_from_high_20",
                    "distance_from_low_20",
                    "volatility_20",
                    "signal_confidence",
                )
                if key in feature_values
            },
        }
        events.append(event)
        adjusted_rating_counts[adjusted_rating] += 1

        ticker_summary = by_ticker.setdefault(
            event["ticker"],
            {
                "count": 0,
                "actionable_count": 0,
                "after_cost_directional_returns": [],
                "predicted_expected_returns": [],
                "market_regimes": Counter(),
                "sources": Counter(),
                "channels": Counter(),
            },
        )
        ticker_summary["count"] += 1
        ticker_summary["actionable_count"] += 1 if actionable_after_runtime_veto else 0
        ticker_summary["after_cost_directional_returns"].append(event["after_cost_directional_return"])
        if event["predicted_expected_return"] is not None:
            ticker_summary["predicted_expected_returns"].append(float(event["predicted_expected_return"]))
        ticker_summary["market_regimes"][market_regime] += 1
        ticker_summary["sources"][source] += 1
        ticker_summary["channels"][event["channel"]] += 1
        by_source[source] += 1
        by_regime[market_regime] += 1
        by_channel[event["channel"]] += 1
        by_run_tag[str(item.run_tag)] += 1

    events.sort(
        key=lambda item: (
            item["trade_date"],
            float(item["after_cost_directional_return"]),
            item["ticker"],
        )
    )

    report = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "artifact_paths": {
            "experience_db_path": str(resolved_experience_db_path),
            "meta_model_path": artifact_paths["meta_model_path"],
            "challenger_meta_model_path": artifact_paths["challenger_meta_model_path"],
        },
        "parameters": {
            "recent_days": int(recent_days),
            "horizon_days": int(effective_horizon_days),
            "run_tag_filter": resolved_run_tag_filter,
            "batch_summary_path": None if batch_summary_path is None else str(Path(batch_summary_path)),
        },
        "summary": {
            "recent_labeled_count": len(recent_labeled),
            "false_breakout_count": len(events),
            "actionable_false_breakout_count": sum(
                1 for item in events if bool(item["actionable_after_runtime_veto"])
            ),
            "ticker_count": len(by_ticker),
            "actionable_ticker_count": sum(
                1 for item in by_ticker.values() if int(item["actionable_count"]) > 0
            ),
            "by_source": dict(sorted(by_source.items())),
            "by_regime": dict(sorted(by_regime.items())),
            "by_channel": dict(sorted(by_channel.items())),
            "by_run_tag": dict(sorted(by_run_tag.items())),
            "adjusted_rating_counts": dict(sorted(adjusted_rating_counts.items())),
            "avg_after_cost_directional_return": (
                None
                if not events
                else round(
                    sum(float(item["after_cost_directional_return"]) for item in events) / len(events),
                    6,
                )
            ),
            "avg_predicted_expected_return": (
                None
                if not events
                else round(
                    sum(
                        float(item["predicted_expected_return"] or 0.0)
                        for item in events
                        if item["predicted_expected_return"] is not None
                    )
                    / max(
                        1,
                        sum(1 for item in events if item["predicted_expected_return"] is not None),
                    ),
                    6,
                )
            ),
        },
        "events": events,
        "by_ticker": {
            ticker: {
                "count": int(item["count"]),
                "actionable_count": int(item["actionable_count"]),
                "avg_after_cost_directional_return": round(
                    sum(item["after_cost_directional_returns"]) / len(item["after_cost_directional_returns"]),
                    6,
                ),
                "avg_predicted_expected_return": (
                    None
                    if not item["predicted_expected_returns"]
                    else round(
                        sum(item["predicted_expected_returns"]) / len(item["predicted_expected_returns"]),
                        6,
                    )
                ),
                "market_regimes": dict(sorted(item["market_regimes"].items())),
                "sources": dict(sorted(item["sources"].items())),
                "channels": dict(sorted(item["channels"].items())),
            }
            for ticker, item in sorted(
                by_ticker.items(),
                key=lambda entry: (-entry[1]["count"], entry[0]),
            )
        },
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False),
            encoding="utf-8",
        )
        md_path = output_path.with_suffix(".md")
        lines = [
            "# False Breakout Report",
            "",
            f"- generated_at_utc: {report['generated_at_utc']}",
            f"- experience_db_path: {report['artifact_paths']['experience_db_path']}",
            f"- recent_days: {report['parameters']['recent_days']}",
            f"- horizon_days: {report['parameters']['horizon_days']}",
            f"- run_tag_filter: {report['parameters']['run_tag_filter']}",
            f"- false_breakout_count: {report['summary']['false_breakout_count']}",
            f"- ticker_count: {report['summary']['ticker_count']}",
            f"- avg_after_cost_directional_return: {report['summary']['avg_after_cost_directional_return']}",
            "",
            "## Breakdown",
            "",
            f"- by_source: {report['summary']['by_source']}",
            f"- by_regime: {report['summary']['by_regime']}",
            f"- by_channel: {report['summary']['by_channel']}",
            f"- by_run_tag: {report['summary']['by_run_tag']}",
            "",
            "## Top Events",
            "",
        ]
        if events:
            for item in events[:20]:
                lines.append(
                    f"- {item['trade_date']} {item['ticker']} source={item['source']} "
                    f"regime={item['market_regime']} after_cost={round(float(item['after_cost_directional_return']), 6)} "
                    f"pred_er={None if item['predicted_expected_return'] is None else round(float(item['predicted_expected_return']), 6)} "
                    f"features={item['feature_snapshot']}"
                )
        else:
            lines.append("- none")
        md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        report["artifact_paths"]["report_json_path"] = str(output_path)
        report["artifact_paths"]["report_md_path"] = str(md_path)

    return report


_EXPECTED_AUTOMATION_SCRIPTS = (
    "shadow_capture_cron.sh",
    "shadow_measure_cron.sh",
    "compare_live_paths_daily.sh",
    "go_live_pack_daily.sh",
)

_UNIFIED_AUTOMATION_SCRIPTS = (
    "low_freq_product_mainline_cycle.sh",
)

_AUTOMATION_LOG_FILES = (
    "shadow_capture.log",
    "shadow_measure.log",
    "compare_live_paths.log",
    "go_live_pack.log",
    "live_approval_recovery.log",
)

_AUTOMATION_COMPONENT_SCHEDULE_ET = {
    "shadow": dt.time(hour=9, minute=35),
    "live_path_regression": dt.time(hour=9, minute=45),
    "go_live_package": dt.time(hour=9, minute=50),
}


def _read_env_assignments(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, raw_value = stripped.split("=", 1)
        value = raw_value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]
        values[key.strip()] = value
    return values


def _quote_env_assignment_value(value: str | Path | int | float | bool) -> str:
    text = str(value)
    escaped = text.replace("\\", "\\\\").replace('"', '\"')
    return f'"{escaped}"'


def _repo_relative_env_path(path: str | Path, *, repo_root: Path | None = None) -> str:
    repo_root = (repo_root or _repo_root()).resolve()
    resolved = _resolve_repo_path(path).resolve()
    try:
        return f"./{resolved.relative_to(repo_root).as_posix()}"
    except ValueError:
        return str(resolved)


def _write_env_assignments(
    path: Path,
    values: dict[str, str],
    *,
    preferred_order: tuple[str, ...] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    preferred_order = preferred_order or ()
    ordered_keys: list[str] = []
    seen: set[str] = set()
    for key in preferred_order:
        if key in values and key not in seen:
            ordered_keys.append(key)
            seen.add(key)
    for key in sorted(values):
        if key in seen:
            continue
        ordered_keys.append(key)
        seen.add(key)
    lines = [f"{key}={_quote_env_assignment_value(values[key])}" for key in ordered_keys]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_json_payload(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _env_to_bool(value: str | None, *, default: bool = False) -> bool:
    if value is None:
        return default
    normalized = str(value).strip().lower()
    if not normalized:
        return default
    return normalized in {"1", "true", "yes", "on"}


def _env_to_int(value: str | None) -> int | None:
    raw = str(value or "").strip()
    if not raw:
        return None
    return int(raw)


def _default_market_trade_date_et() -> str:
    return dt.datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d")


def _resolve_repo_relative(repo_root: Path, raw_path: str, default_path: str) -> Path:
    candidate = Path(raw_path or default_path)
    if candidate.is_absolute():
        return candidate
    return (repo_root / candidate).resolve()


def _format_utc_timestamp(value: dt.datetime | None) -> str | None:
    if value is None:
        return None
    return value.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _build_artifact_state(
    path: Path,
    *,
    current_time_utc: dt.datetime,
    max_age_hours: float,
) -> dict[str, object]:
    state = {
        "path": str(path),
        "exists": path.exists(),
        "modified_at_utc": None,
        "modified_at_et": None,
        "modified_date_et": None,
        "age_hours": None,
        "fresh": False,
    }
    if not path.exists():
        return state

    modified_at = dt.datetime.fromtimestamp(path.stat().st_mtime, tz=dt.timezone.utc)
    modified_at_et = modified_at.astimezone(ZoneInfo("America/New_York"))
    age_hours = max(
        0.0,
        (current_time_utc.astimezone(dt.timezone.utc) - modified_at).total_seconds() / 3600.0,
    )
    state["modified_at_utc"] = _format_utc_timestamp(modified_at)
    state["modified_at_et"] = modified_at_et.strftime("%Y-%m-%dT%H:%M:%S%z")
    state["modified_date_et"] = modified_at_et.strftime("%Y-%m-%d")
    state["age_hours"] = round(age_hours, 3)
    state["fresh"] = age_hours <= float(max_age_hours)
    return state


def _load_json_payload(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _read_last_jsonl_entry(path: Path) -> dict | None:
    if not path.exists():
        return None
    last_line = ""
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                last_line = line.strip()
    if not last_line:
        return None
    try:
        payload = json.loads(last_line)
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None


def _summarize_live_approval_recovery_history(
    *,
    history_path: Path,
    current_time_utc: dt.datetime,
    trade_date_et: str,
    lookback_days: int = 7,
    max_recent_entries: int = 20,
) -> dict[str, object]:
    entries = [
        item
        for item in _read_recent_jsonl_entries(history_path, limit=max_recent_entries * 5)
        if isinstance(item, dict)
    ]
    cutoff = current_time_utc - dt.timedelta(days=max(1, int(lookback_days)))
    recent_entries: list[dict[str, object]] = []
    current_trade_date_entries: list[dict[str, object]] = []
    for item in entries:
        raw_timestamp = str(item.get("recorded_at_utc", "") or "").strip()
        parsed_timestamp = None
        if raw_timestamp:
            try:
                parsed_timestamp = dt.datetime.fromisoformat(raw_timestamp.replace("Z", "+00:00"))
            except ValueError:
                parsed_timestamp = None
        if parsed_timestamp is not None and parsed_timestamp.tzinfo is None:
            parsed_timestamp = parsed_timestamp.replace(tzinfo=dt.timezone.utc)
        if parsed_timestamp is not None and parsed_timestamp >= cutoff:
            recent_entries.append(item)
        if _timestamp_to_market_date_et(raw_timestamp) == trade_date_et:
            current_trade_date_entries.append(item)

    action_counts = Counter(str(item.get("action", "unknown") or "unknown") for item in recent_entries)
    request_counts = Counter(str(item.get("request_id", "") or "").strip() for item in recent_entries if str(item.get("request_id", "") or "").strip())
    repeated_request_ids = sorted([request_id for request_id, count in request_counts.items() if count > 1])
    latest_entry = recent_entries[-1] if recent_entries else (entries[-1] if entries else None)

    status = "ok"
    if repeated_request_ids:
        status = "degraded"
    elif int(action_counts.get("reopen_submission_failed", 0) or 0) > 0:
        status = "degraded"
    elif recent_entries:
        status = "notice"

    return {
        "status": status,
        "history_path": str(history_path),
        "exists": history_path.exists(),
        "latest_entry": latest_entry,
        "total_entry_count": len(entries),
        "recent_entry_count": len(recent_entries),
        "recent_confirm_count": int(action_counts.get("confirm_submission_failed", 0) or 0),
        "recent_reopen_count": int(action_counts.get("reopen_submission_failed", 0) or 0),
        "current_trade_date_entry_count": len(current_trade_date_entries),
        "repeated_request_ids": repeated_request_ids,
        "repeated_request_count": len(repeated_request_ids),
        "lookback_days": max(1, int(lookback_days)),
    }


def _read_last_line(path: Path) -> str | None:
    if not path.exists():
        return None
    last_line = None
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            stripped = line.rstrip("\n")
            if stripped:
                last_line = stripped
    return last_line


def _load_crontab_status(
    *,
    repo_root: Path,
    cron_lines: list[str] | None,
    allow_unified_cycle: bool = False,
) -> dict[str, object]:
    if cron_lines is None:
        try:
            result = subprocess.run(
                ["crontab", "-l"],
                capture_output=True,
                text=True,
                check=False,
            )
        except FileNotFoundError as exc:
            return {
                "available": False,
                "error": str(exc),
                "lines": [],
                "expected_jobs": [],
                "missing_jobs": [],
                "satisfied_by": None,
            }
        stdout_lines = [line.strip() for line in (result.stdout or "").splitlines() if line.strip()]
        if result.returncode != 0:
            stderr = (result.stderr or "").strip()
            no_crontab = "no crontab" in stderr.lower()
            missing = list(_UNIFIED_AUTOMATION_SCRIPTS if allow_unified_cycle else _EXPECTED_AUTOMATION_SCRIPTS)
            return {
                "available": no_crontab,
                "error": None if no_crontab else (stderr or f"crontab_returncode={result.returncode}"),
                "lines": [] if no_crontab else stdout_lines,
                "expected_jobs": [],
                "missing_jobs": missing if no_crontab else [],
                "satisfied_by": None,
            }
        lines = stdout_lines
    else:
        lines = [line.strip() for line in cron_lines if line and line.strip()]

    legacy_expected_jobs = [
        {
            "script": script_name,
            "path": str((repo_root / "scripts" / script_name).resolve()),
        }
        for script_name in _EXPECTED_AUTOMATION_SCRIPTS
    ]
    unified_expected_jobs = [
        {
            "script": script_name,
            "path": str((repo_root / "scripts" / script_name).resolve()),
        }
        for script_name in _UNIFIED_AUTOMATION_SCRIPTS
    ]

    legacy_present = all(any(item["path"] in line for line in lines) for item in legacy_expected_jobs)
    unified_present = allow_unified_cycle and all(
        any(item["path"] in line for line in lines) for item in unified_expected_jobs
    )

    if unified_present:
        expected_jobs = unified_expected_jobs
        missing_jobs: list[str] = []
        satisfied_by = "unified_mainline_cycle"
    else:
        expected_jobs = legacy_expected_jobs + (unified_expected_jobs if allow_unified_cycle else [])
        missing_jobs = []
        if not legacy_present:
            if allow_unified_cycle:
                missing_jobs = [item["script"] for item in unified_expected_jobs]
            else:
                missing_jobs = [
                    item["script"]
                    for item in legacy_expected_jobs
                    if not any(item["path"] in line for line in lines)
                ]
        satisfied_by = "legacy_split_jobs" if legacy_present else None

    return {
        "available": True,
        "error": None,
        "lines": lines,
        "expected_jobs": expected_jobs,
        "missing_jobs": missing_jobs,
        "satisfied_by": satisfied_by,
    }


def _build_shadow_market_data_feed_strict():
    from tradingagents.live import AlpacaLiveMarketDataFeed

    return AlpacaLiveMarketDataFeed()


def _normalize_shadow_signal_mode(signal_mode: str | None) -> str:
    normalized = str(signal_mode or "hybrid").strip().lower()
    if normalized not in {"hybrid", "fallback_only"}:
        raise ValueError("signal_mode must be one of: hybrid, fallback_only")
    return normalized


def _build_fallback_only_shadow_batch(
    *,
    tickers: list[str],
    trade_date: str,
    historical_provider,
):
    from tradingagents.signals import SignalBatchResult
    from tradingagents.signals.fallback import RuleBasedSignalProvider

    started = time.perf_counter()
    fallback_provider = RuleBasedSignalProvider(
        historical_provider_factory=lambda: historical_provider
    )
    signals = []
    errors: dict[str, str] = {}
    for ticker in tickers:
        try:
            signals.append(fallback_provider.signal_for_date(ticker, trade_date))
        except Exception as exc:
            errors[ticker] = str(exc)
    return SignalBatchResult(
        trade_date=trade_date,
        signals=signals,
        errors=errors,
        signal_generation_duration_seconds=round(time.perf_counter() - started, 6),
        primary_signal_count=0,
        fallback_signal_count=len(signals),
        signal_metadata_by_ticker={signal.ticker: dict(signal.metadata) for signal in signals},
        snapshot_prefetch_summary={
            "enabled": False,
            "reason": "fallback_only_mode",
            "task_count": 0,
            "completed_count": 0,
            "error_count": 0,
            "errors": {},
            "duration_seconds": 0.0,
        },
    )


def _is_market_weekday(current_time_et: dt.datetime) -> bool:
    return current_time_et.weekday() < 5


def _component_due(*, current_time_et: dt.datetime, scheduled_time_et: dt.time) -> bool:
    if not _is_market_weekday(current_time_et):
        return False
    scheduled = current_time_et.replace(
        hour=scheduled_time_et.hour,
        minute=scheduled_time_et.minute,
        second=0,
        microsecond=0,
    )
    return current_time_et >= scheduled


def _artifact_is_current_trade_date(state: dict[str, object], trade_date_et: str) -> bool:
    return bool(state.get("exists")) and state.get("modified_date_et") == trade_date_et


def _shadow_cycle_entry_matches_trade_date(
    entry: dict[str, object] | None,
    trade_date_et: str,
) -> bool:
    if not entry:
        return False
    return str(entry.get("trade_date", "") or "").strip() == trade_date_et


def _timestamp_to_market_date_et(timestamp_value: str | None) -> str | None:
    raw = str(timestamp_value or "").strip()
    if not raw:
        return None
    normalized = raw.replace("Z", "+00:00")
    try:
        parsed = dt.datetime.fromisoformat(normalized)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.timezone.utc)
    return parsed.astimezone(ZoneInfo("America/New_York")).strftime("%Y-%m-%d")


def _filter_shadow_drifts_to_same_market_date(
    drifts: list[dict[str, object]],
) -> list[dict[str, object]]:
    filtered: list[dict[str, object]] = []
    for item in drifts:
        generated_trade_date = _timestamp_to_market_date_et(item.get("generated_at"))
        measured_trade_date = _timestamp_to_market_date_et(item.get("measured_at"))
        if generated_trade_date and measured_trade_date and generated_trade_date == measured_trade_date:
            filtered.append(item)
    return filtered


def build_ops_status(
    *,
    repo_root: Path | None = None,
    current_time_utc: dt.datetime | None = None,
    max_artifact_age_hours: int = 36,
    cron_lines: list[str] | None = None,
) -> dict[str, object]:
    repo_root = (repo_root or _repo_root()).resolve()
    current_time_utc = (current_time_utc or dt.datetime.now(dt.timezone.utc)).astimezone(dt.timezone.utc)
    current_time_et = current_time_utc.astimezone(ZoneInfo("America/New_York"))
    trade_date_et = current_time_et.strftime("%Y-%m-%d")
    market_weekday = _is_market_weekday(current_time_et)

    ops_env_path = Path(os.getenv("OPS_ENV_PATH", str(repo_root / "scripts" / "ops_daily.env")))
    ops_env = _read_env_assignments(ops_env_path)
    shadow_env = _read_env_assignments(repo_root / "scripts" / "shadow_sample.env")
    recent_days = int(ops_env.get("RECENT_DAYS") or shadow_env.get("RECENT_DAYS") or 30)

    shadow_output_dir = _resolve_repo_relative(
        repo_root,
        ops_env.get("SHADOW_OUTPUT_DIR") or shadow_env.get("OUTPUT_DIR") or "",
        "./shadow_runs/daily_watchlist",
    )
    batch_summary_path = _resolve_repo_relative(
        repo_root,
        ops_env.get("BATCH_SUMMARY_PATH", ""),
        "./paper_runs/latest/batch_summary.json",
    )
    live_path_regression_dir = _resolve_repo_relative(
        repo_root,
        ops_env.get("LIVE_PATH_REGRESSION_DIR", ""),
        "./mode_compare/live_path_regression_daily",
    )
    go_live_package_dir = _resolve_repo_relative(
        repo_root,
        ops_env.get("GO_LIVE_PACKAGE_DIR", ""),
        "./go_live_packages/daily",
    )
    raw_mainline_state_path = str(ops_env.get("LOW_FREQ_MAINLINE_STATE_PATH", "") or "").strip()
    mainline_state_path = (
        _resolve_repo_path(raw_mainline_state_path)
        if raw_mainline_state_path
        else None
    )
    logs_dir = (repo_root / "results" / "automation_logs").resolve()

    shadow_db_path = shadow_output_dir / "shadow.db"
    shadow_summary_path = shadow_output_dir / f"shadow_summary_recent_{recent_days}d.json"
    shadow_journal_path = shadow_output_dir / "shadow_cycle_journal.jsonl"
    live_path_regression_path = live_path_regression_dir / "live_path_regression.json"
    go_live_package_path = go_live_package_dir / "go_live_package.json"
    go_live_summary_path = go_live_package_dir / "go_live_summary.md"
    live_approval_recovery_history_path = _default_live_approval_recovery_log_path(repo_root=repo_root)
    live_approval_recovery_log_path = logs_dir / "live_approval_recovery.log"
    learning_history_path = _default_learning_history_path(repo_root=repo_root)
    learning_artifacts = _learning_artifact_paths()
    learning_action_scope = _resolve_learning_action_scope(ops_env=ops_env)
    disable_learning_batch_filter = str(
        ops_env.get("TRADINGAGENTS_LEARNING_MONITOR_DISABLE_BATCH_FILTER", "")
        or os.getenv("TRADINGAGENTS_LEARNING_MONITOR_DISABLE_BATCH_FILTER", "")
    ).strip().lower() in {"1", "true", "yes", "on"}
    learning_monitor = build_learning_monitor_payload(
        experience_db_path=learning_artifacts["experience_db_path"],
        meta_model_path=learning_artifacts["meta_model_path"],
        challenger_model_path=learning_artifacts["challenger_meta_model_path"],
        batch_summary_path=None if disable_learning_batch_filter else batch_summary_path,
        action_scope=learning_action_scope,
    )
    suppressor_history_summary = _summarize_recent_learning_suppressor_history(
        trade_date=trade_date_et,
        history_path=learning_history_path,
    )
    live_approval_recovery_summary = _summarize_live_approval_recovery_history(
        history_path=live_approval_recovery_history_path,
        current_time_utc=current_time_utc,
        trade_date_et=trade_date_et,
    )

    cron_status = _load_crontab_status(
        repo_root=repo_root,
        cron_lines=cron_lines,
        allow_unified_cycle=bool(raw_mainline_state_path),
    )
    shadow_db_state = _build_artifact_state(
        shadow_db_path,
        current_time_utc=current_time_utc,
        max_age_hours=max_artifact_age_hours,
    )
    shadow_summary_state = _build_artifact_state(
        shadow_summary_path,
        current_time_utc=current_time_utc,
        max_age_hours=max_artifact_age_hours,
    )
    shadow_journal_state = _build_artifact_state(
        shadow_journal_path,
        current_time_utc=current_time_utc,
        max_age_hours=max_artifact_age_hours,
    )
    shadow_summary_payload = _load_json_payload(shadow_summary_path)
    shadow_last_entry = _read_last_jsonl_entry(shadow_journal_path)
    shadow_summary_current = _artifact_is_current_trade_date(shadow_summary_state, trade_date_et)
    shadow_db_current = _artifact_is_current_trade_date(shadow_db_state, trade_date_et)
    shadow_due = _component_due(
        current_time_et=current_time_et,
        scheduled_time_et=_AUTOMATION_COMPONENT_SCHEDULE_ET["shadow"],
    )
    shadow_cycle_entry_current = _shadow_cycle_entry_matches_trade_date(shadow_last_entry, trade_date_et)
    shadow_journal_current = _artifact_is_current_trade_date(shadow_journal_state, trade_date_et)
    shadow_current_ready = shadow_summary_current and (
        shadow_db_current
        or shadow_journal_current
        or shadow_cycle_entry_current
    )
    shadow_status = "pending"
    if shadow_due and not shadow_current_ready:
        shadow_status = "blocked"
    elif shadow_current_ready:
        shadow_status = "ok"
    elif shadow_db_state["exists"] or shadow_summary_state["exists"]:
        shadow_status = "idle"

    if shadow_status == "ok" and (not shadow_summary_state["fresh"] or not shadow_journal_current):
        shadow_status = "degraded"
    elif shadow_status == "ok" and int(shadow_summary_payload.get("drift_count", 0) or 0) < 1:
        shadow_status = "degraded"
    elif shadow_status == "ok" and shadow_last_entry is not None and shadow_last_entry.get("status") != "ok":
        shadow_status = "degraded"

    live_path_regression_state = _build_artifact_state(
        live_path_regression_path,
        current_time_utc=current_time_utc,
        max_age_hours=max_artifact_age_hours,
    )
    live_path_regression_gate = build_live_path_regression_gate(
        compare_live_regression_path=live_path_regression_path,
    )
    live_path_regression_due = _component_due(
        current_time_et=current_time_et,
        scheduled_time_et=_AUTOMATION_COMPONENT_SCHEDULE_ET["live_path_regression"],
    )
    live_path_regression_current = _artifact_is_current_trade_date(
        live_path_regression_state,
        trade_date_et,
    )
    live_path_regression_status = "pending"
    if live_path_regression_due and not live_path_regression_current:
        live_path_regression_status = "blocked"
    elif live_path_regression_current and live_path_regression_gate.get("passed"):
        live_path_regression_status = "ok"
    elif live_path_regression_state["exists"]:
        live_path_regression_status = "idle"

    if live_path_regression_status in {"ok", "idle"} and not live_path_regression_gate.get("passed"):
        live_path_regression_status = "blocked" if live_path_regression_due else "degraded"
    elif live_path_regression_status == "ok" and not live_path_regression_state["fresh"]:
        live_path_regression_status = "degraded"

    go_live_package_state = _build_artifact_state(
        go_live_package_path,
        current_time_utc=current_time_utc,
        max_age_hours=max_artifact_age_hours,
    )
    live_approval_recovery_history_state = _build_artifact_state(
        live_approval_recovery_history_path,
        current_time_utc=current_time_utc,
        max_age_hours=max_artifact_age_hours,
    )
    live_approval_recovery_log_state = _build_artifact_state(
        live_approval_recovery_log_path,
        current_time_utc=current_time_utc,
        max_age_hours=max_artifact_age_hours,
    )
    go_live_summary_state = _build_artifact_state(
        go_live_summary_path,
        current_time_utc=current_time_utc,
        max_age_hours=max_artifact_age_hours,
    )
    mainline_state = (
        _build_artifact_state(
            mainline_state_path,
            current_time_utc=current_time_utc,
            max_age_hours=max_artifact_age_hours,
        )
        if mainline_state_path is not None
        else {"path": None, "exists": False, "fresh": False}
    )
    mainline_payload = (
        _load_json_payload(mainline_state_path)
        if mainline_state_path is not None
        else {}
    )
    mainline_phase = str(
        mainline_payload.get("current_phase")
        or mainline_payload.get("stage")
        or "unknown"
    ).strip() or "unknown"
    mainline_eligible = bool(mainline_payload.get("eligible_for_promotion"))
    mainline_objective_gate = dict(mainline_payload.get("mainline_objective_gate", {}) or {})
    mainline_objective_gate_passed = bool(mainline_objective_gate.get("passed"))
    mainline_status = "disabled"
    if mainline_state_path is not None:
        if not mainline_state.get("exists"):
            mainline_status = "blocked"
        elif mainline_eligible and mainline_objective_gate_passed:
            mainline_status = "ok" if mainline_state.get("fresh") else "degraded"
        else:
            mainline_status = "degraded"
    go_live_package_payload = _load_json_payload(go_live_package_path)
    go_live_package_due = _component_due(
        current_time_et=current_time_et,
        scheduled_time_et=_AUTOMATION_COMPONENT_SCHEDULE_ET["go_live_package"],
    )
    go_live_package_current = _artifact_is_current_trade_date(go_live_package_state, trade_date_et)
    go_live_package_status = "pending"
    if go_live_package_due and not go_live_package_current:
        go_live_package_status = "blocked"
    elif go_live_package_current:
        go_live_package_status = "ok" if go_live_package_state["fresh"] else "degraded"
    elif go_live_package_state["exists"]:
        go_live_package_status = "idle"

    log_states: dict[str, dict[str, object]] = {}
    for log_name in _AUTOMATION_LOG_FILES:
        log_path = logs_dir / log_name
        log_state = _build_artifact_state(
            log_path,
            current_time_utc=current_time_utc,
            max_age_hours=max_artifact_age_hours,
        )
        log_state["last_line"] = _read_last_line(log_path)
        log_states[log_name] = log_state

    blockers: list[str] = []
    warnings: list[str] = []
    notes: list[str] = []

    if not cron_status["available"]:
        warnings.append("crontab_unavailable")
    for script_name in cron_status.get("missing_jobs", []):
        blockers.append(f"missing_cron::{script_name}")

    if not market_weekday:
        notes.append("outside_trading_day")

    if shadow_due and not (shadow_db_current or shadow_journal_current or shadow_cycle_entry_current):
        blockers.append("missing_shadow_db")
    elif not shadow_due and not shadow_current_ready:
        notes.append("shadow_not_due_or_pending")
    if shadow_due and not shadow_summary_current:
        blockers.append("missing_shadow_summary")
    if shadow_current_ready and shadow_summary_state["exists"] and not shadow_summary_state["fresh"]:
        warnings.append("stale_shadow_summary")
    if shadow_current_ready and not shadow_journal_current:
        warnings.append("missing_shadow_journal")
    if shadow_journal_current and not shadow_journal_state["fresh"]:
        warnings.append("stale_shadow_journal")
    if shadow_current_ready and int(shadow_summary_payload.get("drift_count", 0) or 0) < 1:
        warnings.append("no_shadow_drifts")
    if shadow_current_ready and shadow_last_entry is not None and shadow_last_entry.get("status") != "ok":
        warnings.append(f"shadow_cycle_status::{shadow_last_entry.get('status')}")

    if not live_path_regression_due and not live_path_regression_current:
        notes.append("live_path_regression_not_due_or_pending")
    for failed_check in (live_path_regression_gate.get("failed_checks", []) if live_path_regression_due or live_path_regression_current else []):
        blockers.append(f"live_path_regression::{failed_check}")
    if live_path_regression_current and live_path_regression_state["exists"] and not live_path_regression_state["fresh"]:
        warnings.append("stale_live_path_regression")

    if go_live_package_due and not go_live_package_current:
        blockers.append("missing_go_live_package")
    elif not go_live_package_due and not go_live_package_current:
        notes.append("go_live_package_not_due_or_pending")
    if go_live_package_current and not go_live_package_state["fresh"]:
        warnings.append("stale_go_live_package")

    if mainline_state_path is not None and not mainline_state.get("exists"):
        blockers.append("mainline::missing_state")
    elif mainline_state_path is not None and not mainline_eligible:
        warnings.append(f"mainline::{mainline_phase}")
    if mainline_state_path is not None and mainline_state.get("exists") and not mainline_objective_gate_passed:
        for blocker in list(mainline_objective_gate.get("blockers", []) or []):
            warnings.append(f"mainline_gate::{blocker}")
    if mainline_state_path is not None and mainline_state.get("exists") and not mainline_state.get("fresh"):
        warnings.append("stale_mainline_state")

    learning_alerts = list(((learning_monitor.get("online_metrics") or {}).get("alerts") or []))
    for alert in learning_alerts:
        severity = str(alert.get("severity", "")).lower()
        key = str(alert.get("key", "unknown"))
        if severity == "high":
            blockers.append(f"learning::{key}")
        else:
            warnings.append(f"learning::{key}")
    if int(suppressor_history_summary.get("consecutive_heavy_days", 0) or 0) >= 3:
        blockers.append("learning::persistent_suppressor_pressure")
    elif int(suppressor_history_summary.get("recent_heavy_days", 0) or 0) >= 2:
        warnings.append("learning::recent_suppressor_pressure")

    if int(live_approval_recovery_summary.get("recent_reopen_count", 0) or 0) > 0:
        warnings.append("live_approval_recovery::recent_reopen")
    elif int(live_approval_recovery_summary.get("recent_confirm_count", 0) or 0) > 0:
        notes.append("live_approval_recovery_recent_confirm")
    if int(live_approval_recovery_summary.get("repeated_request_count", 0) or 0) > 0:
        warnings.append("live_approval_recovery::repeated_request")

    automation_health = "blocked" if blockers else ("degraded" if warnings else "ok")

    return {
        "generated_at_utc": _format_utc_timestamp(current_time_utc),
        "trade_date_et": trade_date_et,
        "current_time_et": current_time_et.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "market_weekday": market_weekday,
        "max_artifact_age_hours": max_artifact_age_hours,
        "recent_days": recent_days,
        "automation_health": automation_health,
        "go_live_status": go_live_package_payload.get("overall_status", "unknown"),
        "blockers": blockers,
        "warnings": warnings,
        "notes": notes,
        "schedule": {
            "shadow": {
                "scheduled_time_et": _AUTOMATION_COMPONENT_SCHEDULE_ET["shadow"].strftime("%H:%M"),
                "due": shadow_due,
                "current_trade_date_ready": shadow_current_ready,
            },
            "live_path_regression": {
                "scheduled_time_et": _AUTOMATION_COMPONENT_SCHEDULE_ET["live_path_regression"].strftime("%H:%M"),
                "due": live_path_regression_due,
                "current_trade_date_ready": live_path_regression_current,
            },
            "go_live_package": {
                "scheduled_time_et": _AUTOMATION_COMPONENT_SCHEDULE_ET["go_live_package"].strftime("%H:%M"),
                "due": go_live_package_due,
                "current_trade_date_ready": go_live_package_current,
            },
        },
        "cron": {
            "available": cron_status.get("available"),
            "error": cron_status.get("error"),
            "missing_jobs": cron_status.get("missing_jobs"),
            "line_count": len(cron_status.get("lines", [])),
            "lines": cron_status.get("lines"),
            "expected_jobs": cron_status.get("expected_jobs"),
            "satisfied_by": cron_status.get("satisfied_by"),
        },
        "shadow": {
            "status": shadow_status,
            "output_dir": str(shadow_output_dir),
            "shadow_db": shadow_db_state,
            "summary_file": shadow_summary_state,
            "journal_file": shadow_journal_state,
            "current_trade_date_ready": shadow_current_ready,
            "recent_days": recent_days,
            "proposal_count": int(shadow_summary_payload.get("proposal_count", 0) or 0),
            "drift_count": int(shadow_summary_payload.get("drift_count", 0) or 0),
            "latest_generated_at": shadow_summary_payload.get("latest_generated_at"),
            "latest_measured_at": shadow_summary_payload.get("latest_measured_at"),
            "last_cycle_entry": shadow_last_entry,
            "drift_summary": shadow_summary_payload.get("drift_summary"),
        },
        "live_path_regression": {
            "status": live_path_regression_status,
            "artifact": live_path_regression_state,
            "gate": live_path_regression_gate,
            "current_trade_date_ready": live_path_regression_current,
        },
        "go_live_package": {
            "status": go_live_package_status,
            "artifact": go_live_package_state,
            "summary_artifact": go_live_summary_state,
            "current_trade_date_ready": go_live_package_current,
            "overall_status": go_live_package_payload.get("overall_status"),
            "checklist_ready": go_live_package_payload.get("checklist_ready"),
            "failed_readiness_checks": go_live_package_payload.get("failed_readiness_checks"),
            "failed_checklist_items": go_live_package_payload.get("failed_checklist_items"),
            "failed_reconciliation_flags": go_live_package_payload.get("failed_reconciliation_flags"),
            "remediation_count": len(go_live_package_payload.get("remediation_plan", []) or []),
        },
        "mainline": {
            "status": mainline_status,
            "artifact": mainline_state,
            "path": None if mainline_state_path is None else str(mainline_state_path),
            "current_phase": mainline_phase,
            "eligible_for_promotion": mainline_eligible,
            "comparison_eligible_for_promotion": mainline_payload.get("comparison_eligible_for_promotion"),
            "selected_candidate_comparison_mainline_ready": mainline_payload.get("selected_candidate_comparison_mainline_ready"),
            "mainline_ready_candidate_labels": mainline_payload.get("mainline_ready_candidate_labels"),
            "selected_candidate_label": mainline_payload.get("selected_candidate_label"),
            "promoted_profile_path": mainline_payload.get("promoted_profile_path"),
            "comparison_report_path": mainline_payload.get("comparison_report_path"),
            "recommended_next_step": mainline_payload.get("recommended_next_step"),
            "mainline_objective": mainline_payload.get("mainline_objective"),
            "mainline_objective_gate": mainline_objective_gate,
        },
        "live_approval_recovery": {
            **live_approval_recovery_summary,
            "history_artifact": live_approval_recovery_history_state,
            "log_artifact": live_approval_recovery_log_state,
        },
        "learning": {
            "status": (
                "blocked"
                if any(item.startswith("learning::") for item in blockers)
                else ("degraded" if any(item.startswith("learning::") for item in warnings) else "ok")
            ),
            "action_scope": learning_action_scope,
            "monitor": learning_monitor,
            "alerts": learning_alerts,
            "suppressor_history_summary": suppressor_history_summary,
            "history_path": str(learning_history_path),
        },
        "logs": log_states,
    }


def _build_low_freq_mainline_profile_overrides(
    *,
    base_profile,
    selected_metrics: dict[str, object],
) -> tuple[dict[str, object], list[str], dict[str, object]]:
    gate_defaults = get_mainline_promotion_gate_defaults()
    avg_gross_exposure_ratio = float(
        selected_metrics.get("avg_gross_exposure_ratio", 0.0) or 0.0
    )
    days_with_executions = int(selected_metrics.get("days_with_executions", 0) or 0)
    avg_daily_turnover_ratio = float(
        selected_metrics.get("avg_daily_turnover_ratio", 0.0) or 0.0
    )
    total_return = float(selected_metrics.get("total_return", 0.0) or 0.0)
    sharpe = float(selected_metrics.get("sharpe", 0.0) or 0.0)

    objective = {
        "primary_goal": "bounded_higher_frequency_positive_after_cost_returns",
        "min_after_cost_total_return": 0.0,
        "min_after_cost_excess_total_return": gate_defaults["min_aggregate_after_cost_excess_return"],
        "min_stressed_after_cost_excess_total_return": gate_defaults[
            "min_aggregate_stressed_after_cost_excess_return"
        ],
        "min_days_with_executions": max(
            int(gate_defaults["min_aggregate_days_with_executions"]),
            min(days_with_executions, 16),
        ),
        "min_avg_gross_exposure_ratio": round(
            max(
                float(gate_defaults["min_aggregate_avg_gross_exposure_ratio"]),
                min(avg_gross_exposure_ratio, 0.14),
            ),
            6,
        ),
        "max_false_breakout_rate": gate_defaults["max_aggregate_false_breakout_rate"],
        "target_days_with_executions": max(18, min(days_with_executions + 4, 24)),
        "target_avg_gross_exposure_ratio": round(
            max(0.12, avg_gross_exposure_ratio * 1.25),
            6,
        ),
        "max_avg_daily_turnover_ratio": gate_defaults["max_aggregate_avg_daily_turnover_ratio"],
        "manual_approval_required": True,
        "hft_excluded": True,
    }

    overrides: dict[str, object] = {}
    applied_overlays: list[str] = []

    if total_return > 0.0 and sharpe >= 0.0:
        overrides.update(
            {
                "enable_hold_pilot_positions": True,
                "hold_pilot_target_weight": min(
                    max(float(getattr(base_profile, "hold_pilot_target_weight", 0.04) or 0.04), 0.03),
                    0.05,
                ),
                "hold_pilot_probability_threshold": min(
                    float(getattr(base_profile, "hold_pilot_probability_threshold", 0.15) or 0.15),
                    0.12,
                ),
                "hold_pilot_expected_return_threshold": min(
                    float(getattr(base_profile, "hold_pilot_expected_return_threshold", 0.005) or 0.005),
                    0.004,
                ),
                "hold_pilot_confidence_relaxation": max(
                    float(getattr(base_profile, "hold_pilot_confidence_relaxation", 0.12) or 0.12),
                    0.16,
                ),
                "probe_min_rebalance_weight_delta": min(
                    float(getattr(base_profile, "probe_min_rebalance_weight_delta", 0.01) or 0.01),
                    0.005,
                ),
            }
        )
        applied_overlays.append("positive_expectancy_probe_overlay")

    if avg_gross_exposure_ratio < 0.12 or days_with_executions < 18:
        overrides.update(
            {
                "max_positions": min(int(getattr(base_profile, "max_positions", 8) or 8) + 1, 10),
                "total_long_exposure": min(
                    float(getattr(base_profile, "total_long_exposure", 0.60) or 0.60) + 0.05,
                    0.65,
                ),
                "min_confidence": max(
                    float(getattr(base_profile, "min_confidence", 0.66) or 0.66) - 0.02,
                    0.64,
                ),
                "enable_buyish_confidence_relief": True,
                "buyish_confidence_relief_weight_cap": max(
                    float(getattr(base_profile, "buyish_confidence_relief_weight_cap", 0.02) or 0.02),
                    0.03,
                ),
                "buyish_confidence_relief_threshold": min(
                    float(getattr(base_profile, "buyish_confidence_relief_threshold", 0.12) or 0.12),
                    0.10,
                ),
                "buyish_confidence_relief_probability_threshold": min(
                    float(
                        getattr(base_profile, "buyish_confidence_relief_probability_threshold", 0.25)
                        or 0.25
                    ),
                    0.22,
                ),
                "buyish_confidence_relief_expected_return_threshold": min(
                    float(
                        getattr(base_profile, "buyish_confidence_relief_expected_return_threshold", 0.005)
                        or 0.005
                    ),
                    0.004,
                ),
            }
        )
        applied_overlays.append("signal_density_overlay")

    if avg_daily_turnover_ratio < 0.08:
        overrides["min_rebalance_weight_delta"] = min(
            float(
                overrides.get(
                    "min_rebalance_weight_delta",
                    getattr(base_profile, "min_rebalance_weight_delta", 0.01),
                )
                or 0.01
            ),
            0.008,
        )
        overrides["probe_min_rebalance_weight_delta"] = min(
            float(
                overrides.get(
                    "probe_min_rebalance_weight_delta",
                    getattr(base_profile, "probe_min_rebalance_weight_delta", 0.01),
                )
                or 0.01
            ),
            0.004,
        )
        applied_overlays.append("finer_probe_rebalance_overlay")

    return overrides, applied_overlays, objective


def _evaluate_low_freq_mainline_objective_gate(
    *,
    objective: dict[str, object],
    selected_metrics: dict[str, object],
    batch_summary: dict[str, object],
) -> dict[str, object]:
    def _first_float(*values: object) -> float | None:
        for value in values:
            if value is None:
                continue
            if isinstance(value, str) and not value.strip():
                continue
            try:
                return float(value)
            except (TypeError, ValueError):
                continue
        return None

    def _first_int(*values: object) -> int | None:
        value = _first_float(*values)
        return None if value is None else int(value)

    performance = dict(
        batch_summary.get("after_cost_performance", batch_summary.get("performance", {})) or {}
    )
    stressed_performance = dict(
        ((batch_summary.get("cost_stress_summary") or {}).get("performance", {})) or {}
    )
    trade_activity = dict(batch_summary.get("trade_activity", {}) or {})
    turnover_summary = dict(batch_summary.get("turnover_summary", {}) or {})
    learning_runtime = dict(batch_summary.get("learning_runtime", {}) or {})
    learning_refresh = dict(learning_runtime.get("refresh", {}) or {})
    recent_online_metrics = dict(learning_refresh.get("recent_online_metrics", {}) or {})
    if not recent_online_metrics:
        recent_online_metrics = dict(
            (((learning_refresh.get("status") or {}).get("online_metrics") or {}).get("recent_30d") or {})
        )

    observed = {
        "after_cost_total_return": _first_float(
            performance.get("total_return"),
            selected_metrics.get("after_cost_total_return"),
            selected_metrics.get("total_return"),
        ),
        "after_cost_excess_total_return": _first_float(
            performance.get("excess_total_return"),
            selected_metrics.get("after_cost_excess_total_return"),
            selected_metrics.get("excess_total_return"),
        ),
        "stressed_after_cost_excess_total_return": _first_float(
            stressed_performance.get("excess_total_return"),
            selected_metrics.get("stressed_after_cost_excess_total_return"),
        ),
        "days_with_executions": _first_int(
            trade_activity.get("days_with_executions"),
            selected_metrics.get("days_with_executions"),
        ),
        "avg_gross_exposure_ratio": _first_float(
            trade_activity.get("avg_gross_exposure_ratio"),
            selected_metrics.get("avg_gross_exposure_ratio"),
        ),
        "avg_daily_turnover_ratio": _first_float(
            turnover_summary.get("avg_daily_turnover_ratio"),
            selected_metrics.get("avg_daily_turnover_ratio"),
        ),
        "false_breakout_rate": _first_float(
            recent_online_metrics.get("false_breakout_rate"),
            selected_metrics.get("false_breakout_rate"),
        ),
    }
    thresholds = {
        "min_after_cost_total_return": float(objective.get("min_after_cost_total_return", 0.0) or 0.0),
        "min_after_cost_excess_total_return": float(
            objective.get("min_after_cost_excess_total_return", 0.0) or 0.0
        ),
        "min_stressed_after_cost_excess_total_return": float(
            objective.get("min_stressed_after_cost_excess_total_return", 0.0) or 0.0
        ),
        "min_days_with_executions": int(objective.get("min_days_with_executions", 12) or 12),
        "min_avg_gross_exposure_ratio": float(
            objective.get("min_avg_gross_exposure_ratio", 0.10) or 0.10
        ),
        "max_avg_daily_turnover_ratio": float(
            objective.get("max_avg_daily_turnover_ratio", 0.25) or 0.25
        ),
        "max_false_breakout_rate": float(objective.get("max_false_breakout_rate", 0.35) or 0.35),
    }

    blockers: list[str] = []
    warnings: list[str] = []
    core_thresholds = (
        ("after_cost_total_return", "min_after_cost_total_return", "<"),
        ("after_cost_excess_total_return", "min_after_cost_excess_total_return", "<"),
        (
            "stressed_after_cost_excess_total_return",
            "min_stressed_after_cost_excess_total_return",
            "<",
        ),
        ("days_with_executions", "min_days_with_executions", "<"),
        ("avg_gross_exposure_ratio", "min_avg_gross_exposure_ratio", "<"),
    )
    for observed_key, threshold_key, operator in core_thresholds:
        observed_value = observed.get(observed_key)
        threshold_value = thresholds[threshold_key]
        if observed_value is None:
            blockers.append(f"{observed_key}_unavailable")
            continue
        if operator == "<" and float(observed_value) < float(threshold_value):
            blockers.append(f"{observed_key}<{threshold_value}")

    turnover = observed.get("avg_daily_turnover_ratio")
    if turnover is None:
        blockers.append("avg_daily_turnover_ratio_unavailable")
    elif float(turnover) > thresholds["max_avg_daily_turnover_ratio"]:
        blockers.append(
            f"avg_daily_turnover_ratio>{thresholds['max_avg_daily_turnover_ratio']}"
        )

    false_breakout_rate = observed.get("false_breakout_rate")
    if false_breakout_rate is None:
        warnings.append("false_breakout_rate_unavailable")
    elif float(false_breakout_rate) > thresholds["max_false_breakout_rate"]:
        blockers.append(f"false_breakout_rate>{thresholds['max_false_breakout_rate']}")

    passed = not blockers
    recommendation = (
        "promote_to_shadow_ready"
        if passed
        else "repair_mainline_objective_blockers_before_shadow"
    )
    return {
        "passed": passed,
        "blockers": blockers,
        "warnings": warnings,
        "observed": observed,
        "thresholds": thresholds,
        "recommendation": recommendation,
    }


def _extract_mainline_ready_candidate_labels(
    report: dict[str, object],
    results: list[dict[str, object]],
) -> list[str]:
    labels: list[str] = []
    for item in list(report.get("mainline_ready_candidate_names", []) or []):
        label = str(item).strip()
        if label:
            labels.append(label)
    for item in list(results or []):
        label = str(item.get("label", "") or "").strip()
        if not label:
            continue
        mainline_readiness = dict(item.get("mainline_readiness", {}) or {})
        if bool(mainline_readiness.get("ready_for_mainline_promotion")) or bool(
            item.get("ready_for_mainline_promotion")
        ):
            labels.append(label)
    return list(dict.fromkeys(labels))


def _build_mainline_readiness_snapshot(
    *,
    profile,
    selected_metrics: dict[str, object],
    comparison_eligible_for_promotion: bool | None = None,
    promotion_blockers: list[str] | None = None,
) -> dict[str, object]:
    _, applied_overlays, mainline_objective = _build_low_freq_mainline_profile_overrides(
        base_profile=profile,
        selected_metrics=selected_metrics,
    )
    batch_summary = {
        "after_cost_performance": {
            "total_return": selected_metrics.get("after_cost_total_return", selected_metrics.get("total_return")),
            "excess_total_return": selected_metrics.get(
                "after_cost_excess_total_return",
                selected_metrics.get("excess_total_return"),
            ),
            "sharpe": selected_metrics.get("sharpe"),
            "max_drawdown": selected_metrics.get("max_drawdown"),
        },
        "cost_stress_summary": {
            "performance": {
                "excess_total_return": selected_metrics.get("stressed_after_cost_excess_total_return"),
            }
        },
        "turnover_summary": {
            "avg_daily_turnover_ratio": selected_metrics.get("avg_daily_turnover_ratio"),
            "max_daily_turnover_ratio": selected_metrics.get("max_daily_turnover_ratio"),
        },
        "trade_activity": {
            "days_with_trade_evidence": selected_metrics.get("days_with_trade_evidence"),
            "days_with_executions": selected_metrics.get("days_with_executions"),
            "trade_evidence_day_ratio": selected_metrics.get("trade_evidence_day_ratio"),
            "avg_gross_exposure_ratio": selected_metrics.get("avg_gross_exposure_ratio"),
            "max_gross_exposure_ratio": selected_metrics.get("max_gross_exposure_ratio"),
        },
        "learning_runtime": {
            "refresh": {
                "recent_online_metrics": {
                    "false_breakout_rate": selected_metrics.get("false_breakout_rate"),
                }
            }
        },
    }
    mainline_objective_gate = _evaluate_low_freq_mainline_objective_gate(
        objective=mainline_objective,
        selected_metrics=selected_metrics,
        batch_summary=batch_summary,
    )
    promotion_eligible = (
        bool(comparison_eligible_for_promotion)
        if comparison_eligible_for_promotion is not None
        else True
    )
    return {
        "objective": mainline_objective,
        "applied_overlays": applied_overlays,
        "gate": mainline_objective_gate,
        "comparison_eligible_for_promotion": promotion_eligible,
        "promotion_blockers": list(promotion_blockers or []),
        "ready_for_mainline_promotion": bool(
            promotion_eligible and mainline_objective_gate.get("passed")
        ),
    }


def build_low_freq_product_mainline(
    *,
    comparison_report_path: Path,
    output_dir: Path,
    base_ops_env_path: Path | None = None,
    ops_env_output_path: Path | None = None,
    promoted_profile_output_path: Path | None = None,
    product_controls_output_path: Path | None = None,
    candidate_label: str | None = None,
    require_eligible: bool = True,
) -> dict[str, object]:
    from tradingagents.optimizer import StrategyProfile

    repo_root = _repo_root()
    generated_at_utc = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    resolved_comparison_report_path = _resolve_repo_path(comparison_report_path)
    report = _load_json_payload(resolved_comparison_report_path)
    results = list(report.get("results", []) or [])
    if not results:
        raise ValueError("Comparison report does not contain any candidate results.")

    result_by_label = {
        str(item.get("label", "")).strip(): item
        for item in results
        if str(item.get("label", "")).strip()
    }
    eligible_candidates = [
        str(item).strip()
        for item in list(report.get("eligible_candidates", []) or [])
        if str(item).strip()
    ]
    ranking = [
        str(item).strip()
        for item in list(report.get("ranking", []) or [])
        if str(item).strip()
    ]
    mainline_ready_candidate_labels = _extract_mainline_ready_candidate_labels(
        report,
        results,
    )
    selected_label = str(candidate_label or "").strip()
    if not selected_label:
        selected_label = (
            mainline_ready_candidate_labels[0]
            if mainline_ready_candidate_labels
            else (
                eligible_candidates[0]
                if eligible_candidates
                else str(report.get("best_research_candidate", "") or "").strip()
            )
        )
    if not selected_label and ranking:
        selected_label = ranking[0]
    if not selected_label or selected_label not in result_by_label:
        raise ValueError(f"Unable to resolve candidate label from comparison report: {selected_label!r}")

    selected_result = dict(result_by_label[selected_label] or {})
    selected_metrics = dict(selected_result.get("metrics", {}) or {})
    promotion_blockers = [
        str(item).strip()
        for item in list(selected_result.get("promotion_blockers", []) or [])
        if str(item).strip()
    ]
    comparison_eligible_for_promotion = bool(selected_result.get("eligible_for_promotion"))
    report_has_mainline_ready_signal = bool(mainline_ready_candidate_labels) or any(
        bool(dict(item.get("mainline_readiness", {}) or {}).get("ready_for_mainline_promotion"))
        or bool(item.get("ready_for_mainline_promotion"))
        for item in results
    )
    comparison_mainline_ready = (
        True
        if not report_has_mainline_ready_signal
        else bool(
            selected_label in mainline_ready_candidate_labels
            or bool(
                dict(selected_result.get("mainline_readiness", {}) or {}).get(
                    "ready_for_mainline_promotion"
                )
            )
            or bool(selected_result.get("ready_for_mainline_promotion"))
        )
    )
    if require_eligible and not comparison_eligible_for_promotion:
        raise ValueError(
            f"Selected candidate {selected_label!r} is not promotion-eligible: {promotion_blockers}"
        )
    if require_eligible and report_has_mainline_ready_signal and not comparison_mainline_ready:
        raise ValueError(
            f"Selected candidate {selected_label!r} is not mainline-ready; available mainline-ready candidates: {mainline_ready_candidate_labels}"
        )

    raw_profile_path = str(selected_result.get("profile_path", "") or "").strip()
    if not raw_profile_path:
        raise ValueError(f"Selected candidate {selected_label!r} does not declare a profile_path.")
    selected_profile_path = Path(raw_profile_path)
    if not selected_profile_path.is_absolute():
        selected_profile_path = _resolve_repo_path(selected_profile_path)
    selected_profile = StrategyProfile.read_json(selected_profile_path)

    raw_summary_path = str(selected_result.get("summary_path", "") or "").strip()
    if not raw_summary_path:
        raise ValueError(f"Selected candidate {selected_label!r} does not declare a summary_path.")
    selected_summary_path = Path(raw_summary_path)
    if not selected_summary_path.is_absolute():
        selected_summary_path = _resolve_repo_path(selected_summary_path)
    selected_summary_payload = (
        _load_json_payload(selected_summary_path)
        if selected_summary_path.exists()
        else {}
    )

    output_dir = _resolve_repo_path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ops_env_output_path = _resolve_repo_path(
        ops_env_output_path or "./scripts/ops_low_freq_commercial_mainline.env"
    )
    promoted_profile_output_path = _resolve_repo_path(
        promoted_profile_output_path or "./profiles/low_freq_commercial_mainline.json"
    )
    product_controls_output_path = _resolve_repo_path(
        product_controls_output_path or "./scripts/ops_low_freq_product_mainline_controls.json"
    )
    mainline_state_path = output_dir / "low_freq_product_mainline_state.json"
    mainline_summary_path = output_dir / "low_freq_product_mainline_summary.md"

    base_ops_candidates: list[Path] = []
    if base_ops_env_path is not None:
        base_ops_candidates.append(_resolve_repo_path(base_ops_env_path))
    else:
        for raw_candidate in (
            "./scripts/ops_low_freq_commercial_mainline.env",
            "./scripts/ops_low_freq_commercial_v2.env",
            "./scripts/ops_low_freq_commercial.env",
        ):
            base_ops_candidates.append(_resolve_repo_path(raw_candidate))
    resolved_base_ops_env_path = next((item for item in base_ops_candidates if item.exists()), None)
    base_ops_env = (
        _read_env_assignments(resolved_base_ops_env_path)
        if resolved_base_ops_env_path is not None
        else {}
    )

    tickers = str(base_ops_env.get("TICKERS", "") or "").strip()
    regression_tickers = str(base_ops_env.get("REGRESSION_TICKERS", "") or tickers).strip()
    if not tickers:
        raise ValueError(
            "Unable to determine TICKERS for the low-frequency mainline. Provide base_ops_env_path with a TICKERS assignment."
        )

    selected_metadata = dict(selected_profile.promotion_metadata or {})
    mainline_overrides, mainline_overlays, mainline_objective = (
        _build_low_freq_mainline_profile_overrides(
            base_profile=selected_profile,
            selected_metrics=selected_metrics,
        )
    )
    mainline_objective_gate = _evaluate_low_freq_mainline_objective_gate(
        objective=mainline_objective,
        selected_metrics=selected_metrics,
        batch_summary=selected_summary_payload,
    )
    eligible_for_promotion = bool(
        comparison_eligible_for_promotion
        and comparison_mainline_ready
        and mainline_objective_gate["passed"]
    )
    product_constraints = list(selected_metadata.get("product_constraints", []) or [])
    if mainline_overlays:
        product_constraints.extend(
            [
                "bounded_frequency_overlay",
                "positive_after_cost_mainline_priority",
            ]
        )
    selected_metadata["product_constraints"] = list(
        dict.fromkeys(
            str(item).strip() for item in product_constraints if str(item).strip()
        )
    )
    selected_metadata["mainline_sync"] = {
        "generated_at_utc": generated_at_utc,
        "comparison_report_path": str(resolved_comparison_report_path),
        "selected_candidate_label": selected_label,
        "mainline_ready_candidate_labels": mainline_ready_candidate_labels,
        "selected_candidate_comparison_mainline_ready": comparison_mainline_ready,
        "comparison_eligible_for_promotion": comparison_eligible_for_promotion,
        "eligible_for_promotion": eligible_for_promotion,
        "promotion_blockers": promotion_blockers,
        "summary_path": str(selected_summary_path),
        "score": selected_result.get("score"),
        "mainline_objective": mainline_objective,
        "mainline_objective_gate": mainline_objective_gate,
        "applied_overlays": mainline_overlays,
    }
    mainline_note = ""
    if mainline_overlays:
        mainline_note = (
            "Mainline overlay raises deployable trade frequency with bounded probes, "
            "buyish relief, and finer probe rebalance thresholds while preserving "
            "manual approval and positive-after-cost intent."
        )
    promoted_profile = StrategyProfile.from_dict(
        selected_profile.to_dict()
        | {
            **mainline_overrides,
            "notes": (
                f"{str(selected_profile.notes or '').strip()} {mainline_note}".strip()
                if mainline_note
                else str(selected_profile.notes or "").strip()
            ),
            "source": "low_freq_product_mainline",
            "promotion_metadata": selected_metadata,
        }
    )
    promoted_profile.write_json(promoted_profile_output_path)

    max_gross_exposure = round(
        max(
            float(getattr(promoted_profile, "total_long_exposure", 0.0) or 0.0)
            + float(getattr(promoted_profile, "total_short_exposure", 0.0) or 0.0),
            float(selected_metrics.get("max_gross_exposure_ratio", 0.0) or 0.0),
            float(selected_metrics.get("avg_gross_exposure_ratio", 0.0) or 0.0),
        ),
        6,
    )
    max_daily_turnover_ratio = round(
        min(
            0.35,
            max(
                float((base_ops_env.get("MAX_DAILY_TURNOVER_RATIO") or 0.20) or 0.20),
                float(selected_metrics.get("max_daily_turnover_ratio", 0.0) or 0.0) * 1.25,
                float(selected_metrics.get("avg_daily_turnover_ratio", 0.0) or 0.0) * 3.0,
            ),
        ),
        6,
    )

    base_controls_path_raw = str(base_ops_env.get("LOW_FREQ_PRODUCT_CONTROLS_PATH", "") or "").strip()
    if not base_controls_path_raw:
        for raw_candidate in (
            "./scripts/ops_low_freq_product_mainline_controls.json",
            "./scripts/ops_low_freq_product_v2_controls.json",
            "./scripts/ops_low_freq_product_controls.json",
        ):
            candidate = _resolve_repo_path(raw_candidate)
            if candidate.exists():
                base_controls_path_raw = raw_candidate
                break
    resolved_base_controls_path = (
        _resolve_repo_path(base_controls_path_raw)
        if base_controls_path_raw
        else None
    )
    base_controls = (
        _load_json_payload(resolved_base_controls_path)
        if resolved_base_controls_path is not None
        else {}
    )

    manual_approval = dict(base_controls.get("manual_approval", {}) or {})
    manual_approval.update(
        {
            "enabled": True,
            "mode": manual_approval.get("mode", "manual_queue"),
            "approval_queue_path": "./live_runs/low_freq_product_mainline/approval/queue.json",
            "approval_scripts": [
                "./scripts/live_approval_approve.sh",
                "./scripts/live_approval_reject.sh",
                "./scripts/live_smoke_sync_approval.sh",
            ],
            "notes": "All real-order submission remains manually approval-gated.",
        }
    )

    capital_limit = dict(base_controls.get("capital_limit", {}) or {})
    capital_limit.update(
        {
            "approved": bool(capital_limit.get("approved", True)),
            "approved_by": str(capital_limit.get("approved_by") or "operator_directive_via_codex"),
            "approved_at_utc": str(capital_limit.get("approved_at_utc") or generated_at_utc),
            "max_live_capital_usd": int(capital_limit.get("max_live_capital_usd") or 10000),
            "notes": str(
                capital_limit.get("notes")
                or "Bootstrap with a USD 10k live capital cap until later operator review raises the limit."
            ),
        }
    )

    risk_limits = dict(base_controls.get("risk_limits", {}) or {})
    risk_limits.update(
        {
            "approved": bool(risk_limits.get("approved", True)),
            "reviewed_by": str(risk_limits.get("reviewed_by") or "operator_directive_via_codex"),
            "reviewed_at_utc": generated_at_utc,
            "max_positions": int(getattr(promoted_profile, "max_positions", 0) or 0),
            "max_position_weight": float(getattr(promoted_profile, "max_position_weight", 0.0) or 0.0),
            "total_long_exposure": float(getattr(promoted_profile, "total_long_exposure", 0.0) or 0.0),
            "total_short_exposure": float(getattr(promoted_profile, "total_short_exposure", 0.0) or 0.0),
            "max_gross_exposure": max_gross_exposure,
            "max_daily_turnover_ratio": max_daily_turnover_ratio,
            "max_portfolio_beta": float(risk_limits.get("max_portfolio_beta") or 0.55),
            "notes": (
                "Mainline-synced from the selected clean sample-out candidate. "
                "Manual approval remains required before any real-order submission."
            ),
        }
    )

    current_phase = "shadow_ready" if eligible_for_promotion else "paper_repair_loop"
    recommended_next_step = (
        "run_shadow_cycle_and_live_path_regression"
        if eligible_for_promotion
        else (
            "repair_mainline_objective_blockers"
            if comparison_eligible_for_promotion
            else "continue_paper_repair_loop"
        )
    )

    product_controls = {
        "generated_at_utc": generated_at_utc,
        "product_name": promoted_profile.name,
        "operator_directive": str(base_controls.get("operator_directive") or "operator_directive_via_codex"),
        "risk_limits": risk_limits,
        "capital_limit": capital_limit,
        "manual_approval": manual_approval,
        "kill_switch": dict(base_controls.get("kill_switch", {}) or {
            "required": True,
            "max_test_age_days": 30,
            "test_artifact_path": "./results/automation_logs/low_freq_product_mainline_kill_switch_test.json",
        }),
        "strategy_governance": {
            "current_phase": current_phase,
            "eligible_for_promotion": eligible_for_promotion,
            "comparison_eligible_for_promotion": comparison_eligible_for_promotion,
            "selected_candidate_comparison_mainline_ready": comparison_mainline_ready,
            "mainline_ready_candidate_labels": mainline_ready_candidate_labels,
            "selected_candidate_label": selected_label,
            "promotion_blockers": promotion_blockers,
            "comparison_report_path": _repo_relative_env_path(resolved_comparison_report_path, repo_root=repo_root),
            "batch_summary_path": _repo_relative_env_path(selected_summary_path, repo_root=repo_root),
            "promoted_profile_path": _repo_relative_env_path(promoted_profile_output_path, repo_root=repo_root),
            "mainline_state_path": _repo_relative_env_path(mainline_state_path, repo_root=repo_root),
            "autonomous_order_submission_allowed": False,
            "recommended_next_step": recommended_next_step,
            "mainline_objective": mainline_objective,
            "mainline_objective_gate": mainline_objective_gate,
            "applied_overlays": mainline_overlays,
        },
    }
    product_controls_output_path.parent.mkdir(parents=True, exist_ok=True)
    product_controls_output_path.write_text(
        json.dumps(product_controls, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    env_values = dict(base_ops_env)
    env_values.update(
        {
            "PRODUCT_NAME": promoted_profile.name,
            "TICKERS": tickers,
            "REGRESSION_TICKERS": regression_tickers,
            "ANALYSTS": ",".join(promoted_profile.selected_analysts),
            "BATCH_SUMMARY_PATH": _repo_relative_env_path(selected_summary_path, repo_root=repo_root),
            "TRADINGAGENTS_STRATEGY_PROFILE_PATH": _repo_relative_env_path(promoted_profile_output_path, repo_root=repo_root),
            "TRADINGAGENTS_EXPERIENCE_DB_PATH": "./results/learning/low_freq_product_mainline/experience.db",
            "TRADINGAGENTS_META_MODEL_PATH": "./results/learning/low_freq_product_mainline/meta_model.json",
            "TRADINGAGENTS_CHALLENGER_META_MODEL_PATH": "./results/learning/low_freq_product_mainline/meta_model_challenger.json",
            "TRADINGAGENTS_LEARNING_HISTORY_PATH": "./results/learning/low_freq_product_mainline/learning_metrics_history.jsonl",
            "TRADINGAGENTS_LEARNING_MONITOR_DISABLE_BATCH_FILTER": "1",
            "LIVE_SMOKE_OUTPUT_DIR": "./live_runs/low_freq_product_mainline",
            "LIVE_SMOKE_RESULT_PATH": "./live_runs/low_freq_product_mainline/live_smoke_result.json",
            "SHADOW_OUTPUT_DIR": "./shadow_runs/low_freq_product_mainline",
            "SHADOW_SIGNAL_MODE": "hybrid",
            "TRADINGAGENTS_ADAPTIVE_UNIVERSE": "1" if getattr(promoted_profile, "adaptive_universe", False) else "0",
            "TRADINGAGENTS_ADAPTIVE_UNIVERSE_FILE": str(getattr(promoted_profile, "adaptive_universe_file", "") or ""),
            "TRADINGAGENTS_ADAPTIVE_UNIVERSE_TARGET_SIZE": str(int(getattr(promoted_profile, "adaptive_universe_target_size", 0) or 0)),
            "TRADINGAGENTS_ADAPTIVE_UNIVERSE_PREFERRED_ENABLED": str(base_ops_env.get("TRADINGAGENTS_ADAPTIVE_UNIVERSE_PREFERRED_ENABLED", "0") or "0"),
            "TRADINGAGENTS_ADAPTIVE_UNIVERSE_EXCLUDED_FILE": str(
                base_ops_env.get("TRADINGAGENTS_ADAPTIVE_UNIVERSE_EXCLUDED_FILE")
                or "./assets/adaptive_excluded_external_candidates.txt"
            ),
            "LIVE_PATH_REGRESSION_DIR": "./mode_compare/low_freq_product_mainline",
            "GO_LIVE_PACKAGE_DIR": "./go_live_packages/low_freq_product_mainline",
            "CHECKLIST_PATH": "./live_runs/low_freq_product_mainline/live_checklist.json",
            "LOW_FREQ_PRODUCT_CONTROLS_PATH": _repo_relative_env_path(product_controls_output_path, repo_root=repo_root),
            "LOW_FREQ_PRODUCT_CHECKLIST_STATUS_PATH": "./results/automation_logs/low_freq_product_mainline_checklist_status.json",
            "LOW_FREQ_PRODUCT_KILL_SWITCH_TEST_PATH": "./results/automation_logs/low_freq_product_mainline_kill_switch_test.json",
            "LOW_FREQ_PRODUCT_SHADOW_SEED_REPORT_PATH": "./results/automation_logs/low_freq_product_mainline_shadow_seed_report.json",
            "OPS_STATUS_OUTPUT_PATH": "./results/automation_logs/ops_status_low_freq_product_mainline.json",
            "TRADINGAGENTS_LIVE_MODE_OVERRIDE_PATH": "./results/automation_logs/live_mode_override_low_freq_product_mainline.json",
            "LIVE_MODE_OVERRIDE_OUTPUT_PATH": "./results/automation_logs/live_mode_override_low_freq_product_mainline.json",
            "DASHBOARD_OUTPUT_DIR": "./results/dashboard/low_freq_product_mainline",
            "LOW_FREQ_MAINLINE_STATE_PATH": _repo_relative_env_path(mainline_state_path, repo_root=repo_root),
        }
    )

    env_order = (
        "PRODUCT_NAME",
        "TICKERS",
        "REGRESSION_TICKERS",
        "ANALYSTS",
        "OPENAI_TEMPERATURE",
        "OPENAI_TOP_P",
        "OPENAI_SEED",
        "BATCH_SUMMARY_PATH",
        "TRADINGAGENTS_STRATEGY_PROFILE_PATH",
        "TRADINGAGENTS_EXPERIENCE_DB_PATH",
        "TRADINGAGENTS_META_MODEL_PATH",
        "TRADINGAGENTS_CHALLENGER_META_MODEL_PATH",
        "TRADINGAGENTS_LEARNING_HISTORY_PATH",
        "TRADINGAGENTS_LEARNING_MONITOR_DISABLE_BATCH_FILTER",
        "LIVE_SMOKE_OUTPUT_DIR",
        "LIVE_SMOKE_RESULT_PATH",
        "SHADOW_OUTPUT_DIR",
        "SHADOW_SIGNAL_MODE",
        "TRADINGAGENTS_ADAPTIVE_UNIVERSE",
        "TRADINGAGENTS_ADAPTIVE_UNIVERSE_FILE",
        "TRADINGAGENTS_ADAPTIVE_UNIVERSE_TARGET_SIZE",
        "TRADINGAGENTS_ADAPTIVE_UNIVERSE_PREFERRED_ENABLED",
        "TRADINGAGENTS_ADAPTIVE_UNIVERSE_EXCLUDED_FILE",
        "LIVE_PATH_REGRESSION_DIR",
        "GO_LIVE_PACKAGE_DIR",
        "CHECKLIST_PATH",
        "LOW_FREQ_PRODUCT_CONTROLS_PATH",
        "LOW_FREQ_PRODUCT_CHECKLIST_STATUS_PATH",
        "LOW_FREQ_PRODUCT_KILL_SWITCH_TEST_PATH",
        "LOW_FREQ_PRODUCT_SHADOW_SEED_REPORT_PATH",
        "OPS_STATUS_OUTPUT_PATH",
        "TRADINGAGENTS_LIVE_MODE_OVERRIDE_PATH",
        "LIVE_MODE_OVERRIDE_OUTPUT_PATH",
        "DASHBOARD_OUTPUT_DIR",
        "LOW_FREQ_MAINLINE_STATE_PATH",
        "RECENT_DAYS",
    )
    _write_env_assignments(ops_env_output_path, env_values, preferred_order=env_order)

    mainline_state = {
        "generated_at_utc": generated_at_utc,
        "product_line": "low_freq_commercial",
        "current_phase": current_phase,
        "eligible_for_promotion": eligible_for_promotion,
        "comparison_eligible_for_promotion": comparison_eligible_for_promotion,
        "selected_candidate_comparison_mainline_ready": comparison_mainline_ready,
        "mainline_ready_candidate_labels": mainline_ready_candidate_labels,
        "selected_candidate_label": selected_label,
        "ranking": ranking,
        "eligible_candidates": eligible_candidates,
        "promotion_blockers": promotion_blockers,
        "score": selected_result.get("score"),
        "summary_path": str(selected_summary_path),
        "comparison_report_path": str(resolved_comparison_report_path),
        "selected_profile_path": str(selected_profile_path),
        "promoted_profile_path": str(promoted_profile_output_path),
        "ops_env_path": str(ops_env_output_path),
        "product_controls_path": str(product_controls_output_path),
        "base_ops_env_path": None if resolved_base_ops_env_path is None else str(resolved_base_ops_env_path),
        "metrics": selected_metrics,
        "headline": dict(selected_result.get("headline", {}) or {}),
        "mainline_objective": mainline_objective,
        "mainline_objective_gate": mainline_objective_gate,
        "applied_overlays": mainline_overlays,
        "autonomous_order_submission_allowed": False,
        "manual_approval_required": True,
        "recommended_next_step": recommended_next_step,
    }
    mainline_state_path.write_text(
        json.dumps(mainline_state, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    summary_lines = [
        "# Low-Frequency Product Mainline",
        "",
        f"- generated_at_utc: {generated_at_utc}",
        f"- current_phase: {current_phase}",
        f"- selected_candidate_label: {selected_label}",
        f"- eligible_for_promotion: {eligible_for_promotion}",
        f"- comparison_eligible_for_promotion: {comparison_eligible_for_promotion}",
        f"- selected_candidate_comparison_mainline_ready: {comparison_mainline_ready}",
        f"- mainline_ready_candidate_labels: {mainline_ready_candidate_labels}",
        f"- mainline_primary_goal: {mainline_objective.get('primary_goal')}",
        f"- mainline_objective_gate_passed: {mainline_objective_gate.get('passed')}",
        f"- mainline_objective_gate_blockers: {mainline_objective_gate.get('blockers')}",
        f"- mainline_objective_gate_warnings: {mainline_objective_gate.get('warnings')}",
        f"- applied_overlays: {mainline_overlays}",
        f"- promoted_profile_path: {_repo_relative_env_path(promoted_profile_output_path, repo_root=repo_root)}",
        f"- batch_summary_path: {_repo_relative_env_path(selected_summary_path, repo_root=repo_root)}",
        f"- ops_env_path: {_repo_relative_env_path(ops_env_output_path, repo_root=repo_root)}",
        f"- product_controls_path: {_repo_relative_env_path(product_controls_output_path, repo_root=repo_root)}",
        f"- autonomous_order_submission_allowed: False",
        f"- recommended_next_step: {recommended_next_step}",
        "",
        "## Metrics",
        "",
        f"- total_return: {selected_metrics.get('total_return')}",
        f"- sharpe: {selected_metrics.get('sharpe')}",
        f"- avg_gross_exposure_ratio: {selected_metrics.get('avg_gross_exposure_ratio')}",
        f"- days_with_executions: {selected_metrics.get('days_with_executions')}",
        f"- trade_evidence_day_ratio: {selected_metrics.get('trade_evidence_day_ratio')}",
        f"- promotion_blockers: {promotion_blockers}",
    ]
    mainline_summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")


    return {
        "generated_at_utc": generated_at_utc,
        "current_phase": current_phase,
        "selected_candidate_label": selected_label,
        "eligible_for_promotion": eligible_for_promotion,
        "comparison_eligible_for_promotion": comparison_eligible_for_promotion,
        "selected_candidate_comparison_mainline_ready": comparison_mainline_ready,
        "mainline_ready_candidate_labels": mainline_ready_candidate_labels,
        "mainline_objective_gate": mainline_objective_gate,
        "promoted_profile_path": str(promoted_profile_output_path),
        "batch_summary_path": str(selected_summary_path),
        "comparison_report_path": str(resolved_comparison_report_path),
        "ops_env_path": str(ops_env_output_path),
        "product_controls_path": str(product_controls_output_path),
        "mainline_state_path": str(mainline_state_path),
        "mainline_summary_path": str(mainline_summary_path),
    }


def _resolve_low_freq_mainline_runtime(
    *,
    ops_env_path: Path | None = None,
) -> dict[str, object]:
    repo_root = _repo_root()
    candidate_paths = []
    if ops_env_path is not None:
        candidate_paths.append(_resolve_repo_path(ops_env_path))
    else:
        candidate_paths.extend(
            [
                _resolve_repo_path("./scripts/ops_low_freq_commercial_mainline.env"),
                _resolve_repo_path("./scripts/ops_low_freq_commercial.env"),
            ]
        )
    resolved_ops_env_path = candidate_paths[0]
    for candidate in candidate_paths:
        if candidate.exists():
            resolved_ops_env_path = candidate
            break
    if not resolved_ops_env_path.exists():
        raise FileNotFoundError(f"ops env path does not exist: {resolved_ops_env_path}")

    ops_env = _read_env_assignments(resolved_ops_env_path)
    if not ops_env:
        raise ValueError(f"ops env path is empty or unreadable: {resolved_ops_env_path}")

    recent_days = int(ops_env.get("RECENT_DAYS") or 30)
    state_path = _resolve_repo_path(
        ops_env.get("LOW_FREQ_MAINLINE_STATE_PATH")
        or "./results/mainline/low_freq_product/low_freq_product_mainline_state.json"
    )
    cycle_result_path = state_path.parent / "low_freq_product_mainline_cycle_result.json"
    cycle_summary_path = state_path.parent / "low_freq_product_mainline_cycle_summary.md"
    shadow_output_dir = _resolve_repo_relative(
        repo_root,
        ops_env.get("SHADOW_OUTPUT_DIR", ""),
        "./shadow_runs/low_freq_product_mainline",
    )
    live_path_regression_dir = _resolve_repo_relative(
        repo_root,
        ops_env.get("LIVE_PATH_REGRESSION_DIR", ""),
        "./mode_compare/low_freq_product_mainline",
    )
    go_live_package_dir = _resolve_repo_relative(
        repo_root,
        ops_env.get("GO_LIVE_PACKAGE_DIR", ""),
        "./go_live_packages/low_freq_product_mainline",
    )
    dashboard_output_dir = _resolve_repo_relative(
        repo_root,
        ops_env.get("DASHBOARD_OUTPUT_DIR", ""),
        "./results/dashboard/low_freq_product_mainline",
    )
    product_controls_path = _resolve_repo_path(
        ops_env.get("LOW_FREQ_PRODUCT_CONTROLS_PATH")
        or "./scripts/ops_low_freq_product_mainline_controls.json"
    )
    checklist_path = _resolve_repo_path(
        ops_env.get("CHECKLIST_PATH")
        or "./live_runs/low_freq_product_mainline/live_checklist.json"
    )
    batch_summary_path = _resolve_repo_path(ops_env.get("BATCH_SUMMARY_PATH") or "./paper_runs/latest/batch_summary.json")
    ops_status_output_path = _resolve_repo_path(
        ops_env.get("OPS_STATUS_OUTPUT_PATH")
        or "./results/automation_logs/ops_status_low_freq_product_mainline.json"
    )
    live_mode_override_output_path = _resolve_repo_path(
        ops_env.get("LIVE_MODE_OVERRIDE_OUTPUT_PATH")
        or ops_env.get("TRADINGAGENTS_LIVE_MODE_OVERRIDE_PATH")
        or "./results/automation_logs/live_mode_override_low_freq_product_mainline.json"
    )
    live_smoke_result_path = _resolve_repo_path(
        ops_env.get("LIVE_SMOKE_RESULT_PATH")
        or "./live_runs/low_freq_product_mainline/live_smoke_result.json"
    )
    strategy_profile_path_raw = str(ops_env.get("TRADINGAGENTS_STRATEGY_PROFILE_PATH", "") or "").strip()
    strategy_profile_path = (
        _resolve_repo_path(strategy_profile_path_raw)
        if strategy_profile_path_raw
        else None
    )

    return {
        "repo_root": repo_root,
        "ops_env_path": resolved_ops_env_path,
        "ops_env": ops_env,
        "tickers": parse_ticker_list(ops_env.get("TICKERS", "")),
        "regression_tickers": parse_ticker_list(ops_env.get("REGRESSION_TICKERS") or ops_env.get("TICKERS", "")),
        "selected_analysts": parse_analyst_list(ops_env.get("ANALYSTS", "market,news")),
        "trade_date": None,
        "recent_days": recent_days,
        "shadow_output_dir": shadow_output_dir,
        "shadow_db_path": shadow_output_dir / "shadow.db",
        "shadow_capture_result_path": shadow_output_dir / "shadow_capture_result.json",
        "shadow_measure_result_path": shadow_output_dir / "shadow_measure_result.json",
        "shadow_cycle_result_path": shadow_output_dir / "shadow_cycle_result.json",
        "shadow_summary_path": shadow_output_dir / f"shadow_summary_recent_{recent_days}d.json",
        "live_path_regression_dir": live_path_regression_dir,
        "live_path_regression_path": live_path_regression_dir / "live_path_regression.json",
        "go_live_package_dir": go_live_package_dir,
        "go_live_package_path": go_live_package_dir / "go_live_package.json",
        "dashboard_output_dir": dashboard_output_dir,
        "product_controls_path": product_controls_path,
        "checklist_path": checklist_path,
        "batch_summary_path": batch_summary_path,
        "ops_status_output_path": ops_status_output_path,
        "live_mode_override_output_path": live_mode_override_output_path,
        "live_smoke_result_path": live_smoke_result_path,
        "strategy_profile_path": strategy_profile_path,
        "adaptive_universe": _env_to_bool(ops_env.get("TRADINGAGENTS_ADAPTIVE_UNIVERSE"), default=False),
        "adaptive_universe_file": (
            _resolve_repo_path(ops_env.get("TRADINGAGENTS_ADAPTIVE_UNIVERSE_FILE"))
            if str(ops_env.get("TRADINGAGENTS_ADAPTIVE_UNIVERSE_FILE", "") or "").strip()
            else None
        ),
        "adaptive_universe_target_size": _env_to_int(ops_env.get("TRADINGAGENTS_ADAPTIVE_UNIVERSE_TARGET_SIZE")),
        "signal_mode": _normalize_shadow_signal_mode(ops_env.get("SHADOW_SIGNAL_MODE") or "hybrid"),
        "state_path": state_path,
        "cycle_result_path": cycle_result_path,
        "cycle_summary_path": cycle_summary_path,
    }



def _load_current_shadow_capture(
    *,
    capture_result_path: Path,
    trade_date: str,
) -> dict[str, object]:
    payload = _load_json_payload(capture_result_path)
    if str(payload.get("status", "") or "") != "ok":
        return {}
    if str(payload.get("trade_date", "") or "") != trade_date:
        return {}
    if not str(payload.get("generated_at", "") or "").strip():
        return {}
    return payload



def _shadow_capture_proposal_count(payload: dict[str, object] | None) -> int:
    payload = dict(payload or {})
    value = payload.get("proposal_count")
    if value is None:
        value = ((payload.get("capture_result") or {}).get("proposal_count"))
    return int(value or 0)



def _shadow_measure_matches_batch(
    *,
    measure_payload: dict[str, object],
    generated_at: str,
    trade_date: str,
) -> bool:
    if str(measure_payload.get("status", "") or "") != "ok":
        return False
    if str(measure_payload.get("generated_at", "") or "") != str(generated_at):
        return False
    if bool(measure_payload.get("no_proposal_batch")):
        return False
    return _timestamp_to_market_date_et(measure_payload.get("measured_at")) == trade_date



def _mainline_capture_phase_and_next_step(
    *,
    capture_status: str,
    proposal_count: int,
) -> tuple[str, str]:
    if capture_status != "ok":
        return "shadow_ready", "repair_shadow_capture"
    if proposal_count > 0:
        return "shadow_capture_recorded", "measure_shadow_and_run_operational_gates"
    return "shadow_waiting_for_trade_evidence", "wait_for_next_trading_capture_or_adjust_signal_policy"



def _mainline_phase_after_ops(
    *,
    capture_proposal_count: int,
    shadow_summary_result: dict[str, object],
    live_path_regression_passed: bool,
    go_live_status: str,
) -> tuple[str, str]:
    proposal_count = int(shadow_summary_result.get("proposal_count", 0) or 0)
    drift_count = int(shadow_summary_result.get("drift_count", 0) or 0)

    if go_live_status == "eligible_for_small_capital_go_live":
        return "small_capital_go_live_ready", "run_live_smoke_and_manual_approval"
    if proposal_count <= 0 and capture_proposal_count <= 0:
        return "shadow_waiting_for_trade_evidence", "wait_for_next_trading_capture_or_adjust_signal_policy"
    if drift_count <= 0:
        return "shadow_measure_pending_drift", "collect_shadow_drift_samples"
    if live_path_regression_passed:
        return "shadow_validated", "close_go_live_readiness_gaps"
    return "shadow_measure_recorded", "repair_operational_gates"



@contextmanager
def _temporary_ops_env_environment(
    *,
    ops_env_path: Path,
    ops_env: dict[str, str] | None = None,
):
    resolved_ops_env_path = _resolve_repo_path(ops_env_path)
    assignments = dict(ops_env or _read_env_assignments(resolved_ops_env_path))
    previous_values = {
        "OPS_ENV_PATH": os.environ.get("OPS_ENV_PATH"),
        **{key: os.environ.get(key) for key in assignments},
    }
    os.environ["OPS_ENV_PATH"] = str(resolved_ops_env_path)
    for key, value in assignments.items():
        os.environ[key] = str(value)
    try:
        yield
    finally:
        for key, value in previous_values.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value



def _derive_learning_bootstrap_window_from_batch_summary(
    *,
    batch_summary_path: Path,
    start_date: str | None = None,
    end_date: str | None = None,
) -> tuple[str, str]:
    resolved_start = str(start_date or "").strip()
    resolved_end = str(end_date or "").strip()
    if resolved_start and resolved_end:
        return resolved_start, resolved_end

    payload = _load_json_payload(batch_summary_path)
    trade_dates = [
        str(item).strip()
        for item in list(payload.get("trade_dates", []) or [])
        if str(item).strip()
    ]
    if trade_dates:
        return resolved_start or trade_dates[0], resolved_end or trade_dates[-1]

    for start_key, end_key in (("start_date", "end_date"), ("window_start", "window_end")):
        payload_start = str(payload.get(start_key, "") or "").strip()
        payload_end = str(payload.get(end_key, "") or "").strip()
        if payload_start and payload_end:
            return resolved_start or payload_start, resolved_end or payload_end

    raise ValueError(f"Unable to derive bootstrap window from batch summary: {batch_summary_path}")



def _learning_status_alert_keys(payload: dict[str, object]) -> list[str]:
    keys: list[str] = []
    for item in list(payload.get("alerts", []) or []):
        if isinstance(item, dict):
            key = str(item.get("key", "") or "").strip()
        else:
            key = str(item or "").strip()
        if key:
            keys.append(key)
    return keys



def _update_low_freq_mainline_state(
    *,
    state_path: Path,
    updates: dict[str, object],
) -> dict[str, object]:
    payload = _load_json_payload(state_path)
    payload.update(dict(updates))
    _write_json_payload(state_path, payload)
    return payload



def _write_low_freq_mainline_cycle_summary(
    *,
    summary_path: Path,
    cycle_payload: dict[str, object],
) -> None:
    lines = [
        "# Low-Frequency Mainline Cycle",
        "",
        f"- generated_at_utc: {cycle_payload.get('generated_at_utc')}",
        f"- requested_stage: {cycle_payload.get('requested_stage')}",
        f"- resolved_stage: {cycle_payload.get('resolved_stage')}",
        f"- trade_date: {cycle_payload.get('trade_date')}",
        f"- current_phase: {cycle_payload.get('current_phase')}",
        f"- recommended_next_step: {cycle_payload.get('recommended_next_step')}",
        f"- go_live_status: {cycle_payload.get('go_live_status')}",
        f"- live_path_regression_passed: {cycle_payload.get('live_path_regression_passed')}",
        f"- executed_steps: {cycle_payload.get('executed_steps')}",
        "",
        "## Artifacts",
        "",
        f"- ops_env_path: {cycle_payload.get('ops_env_path')}",
        f"- mainline_state_path: {cycle_payload.get('mainline_state_path')}",
        f"- shadow_summary_path: {cycle_payload.get('shadow_summary_path')}",
        f"- live_path_regression_path: {cycle_payload.get('live_path_regression_path')}",
        f"- go_live_package_path: {cycle_payload.get('go_live_package_path')}",
        f"- ops_status_path: {cycle_payload.get('ops_status_path')}",
        f"- live_mode_override_path: {cycle_payload.get('live_mode_override_path')}",
        f"- dashboard_html_path: {cycle_payload.get('dashboard_html_path')}",
    ]
    if cycle_payload.get("learning_bootstrap") is not None:
        lines.extend(
            [
                "",
                "## Learning Bootstrap",
                "",
                f"- report_path: {((cycle_payload.get('learning_bootstrap') or {}).get('report_path'))}",
                f"- output_dir: {((cycle_payload.get('learning_bootstrap') or {}).get('output_dir'))}",
                f"- start_date: {((cycle_payload.get('learning_bootstrap') or {}).get('start_date'))}",
                f"- end_date: {((cycle_payload.get('learning_bootstrap') or {}).get('end_date'))}",
                f"- alert_keys: {((cycle_payload.get('learning_status') or {}).get('alert_keys'))}",
            ]
        )
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")



def run_low_freq_product_mainline_cycle(
    *,
    ops_env_path: Path | None = None,
    trade_date: str | None = None,
    stage: str = "advance",
    generated_at: str | None = None,
    measured_at: str | None = None,
    fast_mode: bool = True,
    signal_timeout_seconds: int = 180,
    signal_max_concurrency: int = 4,
    live_path_timeout_seconds: int = 180,
    max_artifact_age_hours: int = 36,
    bootstrap_start_date: str | None = None,
    bootstrap_end_date: str | None = None,
    bootstrap_output_dir: Path | None = None,
    bootstrap_batch_days: int = 14,
    bootstrap_minimum_sample_count: int = 20,
    pipeline_prefetch_workers: int = 4,
) -> dict[str, object]:
    from tradingagents.live.product_controls import sync_checklist_with_product_controls
    from tradingagents.reporting import build_user_dashboard

    context = _resolve_low_freq_mainline_runtime(ops_env_path=ops_env_path)
    effective_trade_date = str(trade_date or _default_market_trade_date_et()).strip()
    requested_stage = str(stage or "advance").strip().lower()
    if requested_stage not in {"advance", "capture", "measure", "post", "bootstrap_learning"}:
        raise ValueError("stage must be one of: advance, capture, measure, post, bootstrap_learning")

    current_capture = _load_current_shadow_capture(
        capture_result_path=context["shadow_capture_result_path"],
        trade_date=effective_trade_date,
    )
    current_capture_proposal_count = _shadow_capture_proposal_count(current_capture)
    current_measure = _load_json_payload(context["shadow_measure_result_path"])
    resolved_generated_at = str(generated_at or "").strip() or None
    resolved_stage = requested_stage

    if requested_stage == "advance":
        if current_capture:
            capture_generated_at = str(current_capture.get("generated_at", "") or "").strip()
            resolved_generated_at = capture_generated_at or resolved_generated_at
            if current_capture_proposal_count <= 0:
                resolved_stage = "post"
            elif _shadow_measure_matches_batch(
                measure_payload=current_measure,
                generated_at=capture_generated_at,
                trade_date=effective_trade_date,
            ):
                resolved_stage = "post"
            else:
                resolved_stage = "measure"
        else:
            resolved_stage = "capture"
    elif requested_stage == "measure":
        resolved_generated_at = resolved_generated_at or str(current_capture.get("generated_at", "") or "").strip() or None
        if not resolved_generated_at:
            raise ValueError("measure stage requires generated_at or a current-trade-date shadow capture artifact")
    elif requested_stage == "post":
        resolved_generated_at = resolved_generated_at or str(current_capture.get("generated_at", "") or "").strip() or None

    generated_at_utc = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    executed_steps: list[str] = []
    shadow_capture_result: dict[str, object] | None = None
    shadow_measure_result: dict[str, object] | None = None
    shadow_summary_result: dict[str, object] | None = None
    checklist_sync_result: dict[str, object] | None = None
    live_path_regression_gate: dict[str, object] | None = None
    go_live_package_result: dict[str, object] | None = None
    ops_status_result: dict[str, object] | None = None
    live_mode_override_result: dict[str, object] | None = None
    dashboard_result: dict[str, object] | None = None
    learning_bootstrap_result: dict[str, object] | None = None
    learning_status_result: dict[str, object] | None = None

    with _temporary_ops_env_environment(
        ops_env_path=context["ops_env_path"],
        ops_env=context["ops_env"],
    ):
        if resolved_stage == "bootstrap_learning":
            bootstrap_start, bootstrap_end = _derive_learning_bootstrap_window_from_batch_summary(
                batch_summary_path=context["batch_summary_path"],
                start_date=bootstrap_start_date,
                end_date=bootstrap_end_date,
            )
            resolved_bootstrap_output_dir = bootstrap_output_dir or (
                context["repo_root"]
                / "results"
                / "learning"
                / "low_freq_product_mainline"
                / f"bootstrap_{bootstrap_start.replace('-', '')}_{bootstrap_end.replace('-', '')}"
            )
            learning_artifacts = _learning_artifact_paths()
            learning_bootstrap_result = run_learning_bootstrap_batches(
                tickers=list(context["tickers"]),
                start_date=bootstrap_start,
                end_date=bootstrap_end,
                output_dir=resolved_bootstrap_output_dir,
                selected_analysts=list(context["selected_analysts"]),
                fast_mode=fast_mode,
                per_ticker_timeout_seconds=signal_timeout_seconds,
                signal_max_concurrency=signal_max_concurrency,
                pipeline_prefetch_workers=pipeline_prefetch_workers,
                minimum_sample_count=bootstrap_minimum_sample_count,
                horizon_days=[3, 5, 10],
                strategy_profile_path=context["strategy_profile_path"],
                experience_db_path=learning_artifacts["experience_db_path"],
                meta_model_path=learning_artifacts["meta_model_path"],
                batch_days=bootstrap_batch_days,
            )
            executed_steps.append("learning_bootstrap")
            disable_batch_filter = _env_to_bool(
                context["ops_env"].get("TRADINGAGENTS_LEARNING_MONITOR_DISABLE_BATCH_FILTER"),
                default=False,
            )
            learning_status_result = build_learning_status(
                experience_db_path=learning_artifacts["experience_db_path"],
                meta_model_path=learning_artifacts["meta_model_path"],
                batch_summary_path=None if disable_batch_filter else context["batch_summary_path"],
                action_scope=_resolve_learning_action_scope(ops_env=context["ops_env"]),
            )
            executed_steps.append("learning_status")
            alert_keys = _learning_status_alert_keys(learning_status_result)
            learning_experience_summary = dict(
                (
                    learning_status_result.get("full_experience_summary")
                    if disable_batch_filter
                    else learning_status_result.get("experience_summary")
                )
                or learning_status_result.get("full_experience_summary")
                or learning_status_result.get("experience_summary")
                or {}
            )
            current_phase = str(
                (_load_json_payload(context["state_path"]).get("current_phase") or "shadow_ready")
            )
            recommended_next_step = (
                "continue_learning_data_collection"
                if "insufficient_labeled_samples" in alert_keys
                else "resume_mainline_shadow_cycle"
            )
            state_payload = _update_low_freq_mainline_state(
                state_path=context["state_path"],
                updates={
                    "updated_at_utc": generated_at_utc,
                    "current_phase": current_phase,
                    "recommended_next_step": recommended_next_step,
                    "last_cycle_stage": "bootstrap_learning",
                    "last_cycle_generated_at_utc": generated_at_utc,
                    "last_learning_bootstrap_report_path": learning_bootstrap_result.get("report_path"),
                    "last_learning_bootstrap_output_dir": learning_bootstrap_result.get("output_dir"),
                    "last_learning_bootstrap_start_date": bootstrap_start,
                    "last_learning_bootstrap_end_date": bootstrap_end,
                    "last_learning_alert_keys": alert_keys,
                    "last_learning_experience_summary": learning_experience_summary,
                },
            )
            cycle_payload = {
                "generated_at_utc": generated_at_utc,
                "requested_stage": requested_stage,
                "resolved_stage": resolved_stage,
                "trade_date": effective_trade_date,
                "ops_env_path": str(context["ops_env_path"]),
                "mainline_state_path": str(context["state_path"]),
                "current_phase": state_payload.get("current_phase"),
                "recommended_next_step": state_payload.get("recommended_next_step"),
                "executed_steps": executed_steps,
                "shadow_summary_path": str(context["shadow_summary_path"]),
                "live_path_regression_path": str(context["live_path_regression_path"]),
                "go_live_package_path": str(context["go_live_package_path"]),
                "ops_status_path": str(context["ops_status_output_path"]),
                "live_mode_override_path": str(context["live_mode_override_output_path"]),
                "dashboard_html_path": str(context["dashboard_output_dir"] / "index.html"),
                "go_live_status": state_payload.get("go_live_status"),
                "live_path_regression_passed": state_payload.get("live_path_regression_passed"),
                "learning_bootstrap": {
                    "report_path": learning_bootstrap_result.get("report_path"),
                    "output_dir": learning_bootstrap_result.get("output_dir"),
                    "start_date": bootstrap_start,
                    "end_date": bootstrap_end,
                },
                "learning_status": {
                    "alert_keys": alert_keys,
                    "experience_summary": learning_experience_summary,
                    "filtered_experience_summary": dict(learning_status_result.get("experience_summary", {}) or {}),
                    "full_experience_summary": dict(learning_status_result.get("full_experience_summary", {}) or {}),
                    "model_available": learning_status_result.get("model_available"),
                    "challenger_available": learning_status_result.get("challenger_available"),
                },
            }
            _write_json_payload(context["cycle_result_path"], cycle_payload)
            _write_low_freq_mainline_cycle_summary(
                summary_path=context["cycle_summary_path"],
                cycle_payload=cycle_payload,
            )
            return cycle_payload

        if resolved_stage == "capture":
            shadow_capture_result = run_shadow_cycle(
                tickers=list(context["tickers"]),
                trade_date=effective_trade_date,
                output_dir=context["shadow_output_dir"],
                selected_analysts=list(context["selected_analysts"]),
                fast_mode=fast_mode,
                per_ticker_timeout_seconds=signal_timeout_seconds,
                signal_max_concurrency=signal_max_concurrency,
                signal_mode=context["signal_mode"],
                generated_at=resolved_generated_at,
                strategy_profile_path=context["strategy_profile_path"],
                adaptive_universe=bool(context["adaptive_universe"]),
                adaptive_universe_file=context["adaptive_universe_file"],
                adaptive_universe_target_size=context["adaptive_universe_target_size"],
            )
            executed_steps.append("shadow_capture")
            capture_proposal_count = _shadow_capture_proposal_count(shadow_capture_result)
            capture_phase, capture_next_step = _mainline_capture_phase_and_next_step(
                capture_status=str(shadow_capture_result.get("status", "") or ""),
                proposal_count=capture_proposal_count,
            )
            state_payload = _update_low_freq_mainline_state(
                state_path=context["state_path"],
                updates={
                    "updated_at_utc": generated_at_utc,
                    "current_phase": capture_phase,
                    "recommended_next_step": capture_next_step,
                    "last_cycle_stage": "capture",
                    "last_cycle_generated_at_utc": generated_at_utc,
                    "last_shadow_capture_generated_at": shadow_capture_result.get("generated_at"),
                    "last_shadow_capture_proposal_count": capture_proposal_count,
                    "last_shadow_cycle_status": shadow_capture_result.get("status"),
                    "shadow_output_dir": str(context["shadow_output_dir"]),
                },
            )
            cycle_payload = {
                "generated_at_utc": generated_at_utc,
                "requested_stage": requested_stage,
                "resolved_stage": resolved_stage,
                "trade_date": effective_trade_date,
                "ops_env_path": str(context["ops_env_path"]),
                "mainline_state_path": str(context["state_path"]),
                "current_phase": state_payload.get("current_phase"),
                "recommended_next_step": state_payload.get("recommended_next_step"),
                "executed_steps": executed_steps,
                "shadow_capture": {
                    "status": shadow_capture_result.get("status"),
                    "generated_at": shadow_capture_result.get("generated_at"),
                    "proposal_count": capture_proposal_count,
                    "output_dir": shadow_capture_result.get("output_dir"),
                },
                "shadow_summary_path": str(context["shadow_summary_path"]),
                "live_path_regression_path": str(context["live_path_regression_path"]),
                "go_live_package_path": str(context["go_live_package_path"]),
                "ops_status_path": str(context["ops_status_output_path"]),
                "live_mode_override_path": str(context["live_mode_override_output_path"]),
                "dashboard_html_path": str(context["dashboard_output_dir"] / "index.html"),
                "go_live_status": None,
                "live_path_regression_passed": None,
            }
            _write_json_payload(context["cycle_result_path"], cycle_payload)
            _write_low_freq_mainline_cycle_summary(
                summary_path=context["cycle_summary_path"],
                cycle_payload=cycle_payload,
            )
            return cycle_payload

        if resolved_stage == "measure":
            shadow_measure_result = run_shadow_cycle(
                tickers=[],
                trade_date=effective_trade_date,
                output_dir=context["shadow_output_dir"],
                selected_analysts=list(context["selected_analysts"]),
                fast_mode=fast_mode,
                per_ticker_timeout_seconds=signal_timeout_seconds,
                signal_max_concurrency=signal_max_concurrency,
                signal_mode=context["signal_mode"],
                generated_at=resolved_generated_at,
                measured_at=measured_at or f"{effective_trade_date}T09:31:00Z",
                strategy_profile_path=context["strategy_profile_path"],
                adaptive_universe=bool(context["adaptive_universe"]),
                adaptive_universe_file=context["adaptive_universe_file"],
                adaptive_universe_target_size=context["adaptive_universe_target_size"],
            )
            executed_steps.append("shadow_measure")

        shadow_summary_result = run_shadow_summary(
            shadow_db_path=context["shadow_db_path"],
            output_path=context["shadow_summary_path"],
            recent_days=int(context["recent_days"]),
        )
        executed_steps.append("shadow_summary")

        run_live_path_regression(
            tickers=list(context["regression_tickers"]),
            trade_date=effective_trade_date,
            selected_analysts=list(context["selected_analysts"]),
            output_dir=context["live_path_regression_dir"],
            timeout_seconds=live_path_timeout_seconds,
        )
        executed_steps.append("live_path_regression")
        live_path_regression_gate = build_live_path_regression_gate(
            compare_live_regression_path=context["live_path_regression_path"],
        )

        if context["product_controls_path"].exists():
            checklist_sync_result = sync_checklist_with_product_controls(
                repo_root=str(context["repo_root"]),
                controls_path=str(context["product_controls_path"]),
                checklist_path=str(context["checklist_path"]),
                report_path=str(
                    _resolve_repo_path(
                        context["ops_env"].get("LOW_FREQ_PRODUCT_CHECKLIST_STATUS_PATH")
                        or "./results/automation_logs/low_freq_product_mainline_checklist_status.json"
                    )
                ),
            )
            executed_steps.append("checklist_sync")

        go_live_package_result = build_go_live_package(
            output_dir=context["go_live_package_dir"],
            batch_summary_path=context["batch_summary_path"],
            shadow_db_path=context["shadow_db_path"] if context["shadow_db_path"].exists() else None,
            shadow_recent_days=int(context["recent_days"]),
            compare_live_regression_path=context["live_path_regression_path"],
            live_smoke_result_path=(
                context["live_smoke_result_path"]
                if context["live_smoke_result_path"].exists()
                else None
            ),
            checklist_path=context["checklist_path"] if context["checklist_path"].exists() else None,
            mainline_state_path=context["state_path"],
        )
        executed_steps.append("go_live_package")

        ops_status_result = build_ops_status(max_artifact_age_hours=max_artifact_age_hours)
        _write_json_payload(context["ops_status_output_path"], ops_status_result)
        executed_steps.append("ops_status")

        live_mode_override_result = write_live_mode_override_from_ops_status(
            ops_status_path=context["ops_status_output_path"],
            output_path=context["live_mode_override_output_path"],
        )
        executed_steps.append("live_mode_override")

        dashboard_result = build_user_dashboard(
            output_dir=context["dashboard_output_dir"],
            live_smoke_result_path=(
                context["live_smoke_result_path"]
                if context["live_smoke_result_path"].exists()
                else None
            ),
            batch_summary_path=context["batch_summary_path"] if context["batch_summary_path"].exists() else None,
            go_live_package_path=context["go_live_package_path"] if context["go_live_package_path"].exists() else None,
            ops_status_path=context["ops_status_output_path"],
            live_path_regression_path=(
                context["live_path_regression_path"]
                if context["live_path_regression_path"].exists()
                else None
            ),
        )
        executed_steps.append("dashboard")

    capture_reference = shadow_capture_result or current_capture
    capture_proposal_count = _shadow_capture_proposal_count(capture_reference)
    go_live_status = str(go_live_package_result.get("overall_status", "") or "")
    live_path_regression_passed = bool((live_path_regression_gate or {}).get("passed"))
    current_phase, recommended_next_step = _mainline_phase_after_ops(
        capture_proposal_count=capture_proposal_count,
        shadow_summary_result=shadow_summary_result,
        live_path_regression_passed=live_path_regression_passed,
        go_live_status=go_live_status,
    )

    state_payload = _update_low_freq_mainline_state(
        state_path=context["state_path"],
        updates={
            "updated_at_utc": generated_at_utc,
            "current_phase": current_phase,
            "recommended_next_step": recommended_next_step,
            "last_cycle_stage": resolved_stage,
            "last_cycle_generated_at_utc": generated_at_utc,
            "last_shadow_capture_generated_at": resolved_generated_at,
            "last_shadow_capture_proposal_count": capture_proposal_count,
            "last_shadow_measure_measured_at": None if shadow_measure_result is None else shadow_measure_result.get("measured_at"),
            "last_shadow_cycle_status": (
                shadow_measure_result.get("status")
                if shadow_measure_result is not None
                else str(current_measure.get("status", "") or "")
            ),
            "last_shadow_summary_path": str(context["shadow_summary_path"]),
            "last_shadow_summary_proposal_count": shadow_summary_result.get("proposal_count"),
            "last_shadow_summary_drift_count": shadow_summary_result.get("drift_count"),
            "live_path_regression_path": str(context["live_path_regression_path"]),
            "live_path_regression_passed": live_path_regression_passed,
            "go_live_status": go_live_status,
            "ops_status_path": str(context["ops_status_output_path"]),
            "live_mode_override_path": str(context["live_mode_override_output_path"]),
            "dashboard_html_path": None if dashboard_result is None else dashboard_result.get("html_path"),
        },
    )

    cycle_payload = {
        "generated_at_utc": generated_at_utc,
        "requested_stage": requested_stage,
        "resolved_stage": resolved_stage,
        "trade_date": effective_trade_date,
        "ops_env_path": str(context["ops_env_path"]),
        "mainline_state_path": str(context["state_path"]),
        "current_phase": state_payload.get("current_phase"),
        "recommended_next_step": state_payload.get("recommended_next_step"),
        "executed_steps": executed_steps,
        "shadow_capture": {
            "generated_at": resolved_generated_at,
            "proposal_count": capture_proposal_count,
            "output_dir": str(context["shadow_output_dir"]),
        },
        "shadow_measure": (
            None
            if shadow_measure_result is None
            else {
                "status": shadow_measure_result.get("status"),
                "generated_at": shadow_measure_result.get("generated_at"),
                "measured_at": shadow_measure_result.get("measured_at"),
                "drift_count": (
                    shadow_measure_result.get("drift_count")
                    if shadow_measure_result.get("drift_count") is not None
                    else ((shadow_measure_result.get("measure_result") or {}).get("drift_count"))
                ),
                "no_proposal_batch": shadow_measure_result.get("no_proposal_batch"),
            }
        ),
        "shadow_summary": {
            "proposal_count": shadow_summary_result.get("proposal_count"),
            "drift_count": shadow_summary_result.get("drift_count"),
            "latest_generated_at": shadow_summary_result.get("latest_generated_at"),
            "latest_measured_at": shadow_summary_result.get("latest_measured_at"),
        },
        "shadow_summary_path": str(context["shadow_summary_path"]),
        "live_path_regression": {
            "path": str(context["live_path_regression_path"]),
            "passed": live_path_regression_passed,
            "failed_checks": list((live_path_regression_gate or {}).get("failed_checks", []) or []),
        },
        "go_live_package": {
            "path": str(context["go_live_package_path"]),
            "overall_status": go_live_status,
            "checklist_ready": go_live_package_result.get("checklist_ready"),
            "failed_readiness_checks": list(go_live_package_result.get("failed_readiness_checks", []) or []),
            "failed_checklist_items": list(go_live_package_result.get("failed_checklist_items", []) or []),
        },
        "checklist_sync": checklist_sync_result,
        "ops_status": {
            "path": str(context["ops_status_output_path"]),
            "automation_health": None if ops_status_result is None else ops_status_result.get("automation_health"),
            "go_live_status": None if ops_status_result is None else ops_status_result.get("go_live_status"),
            "blockers": [] if ops_status_result is None else list(ops_status_result.get("blockers", []) or []),
            "warnings": [] if ops_status_result is None else list(ops_status_result.get("warnings", []) or []),
        },
        "ops_status_path": str(context["ops_status_output_path"]),
        "live_mode_override": (
            None if live_mode_override_result is None else live_mode_override_result.get("override")
        ),
        "live_mode_override_path": str(context["live_mode_override_output_path"]),
        "dashboard_html_path": None if dashboard_result is None else dashboard_result.get("html_path"),
        "dashboard_data_path": None if dashboard_result is None else dashboard_result.get("data_path"),
        "go_live_status": go_live_status,
        "live_path_regression_passed": live_path_regression_passed,
    }
    _write_json_payload(context["cycle_result_path"], cycle_payload)
    _write_low_freq_mainline_cycle_summary(
        summary_path=context["cycle_summary_path"],
        cycle_payload=cycle_payload,
    )
    return cycle_payload


def _load_or_create_live_checklist(*, checklist_path: Path, mark_ready: bool):
    from tradingagents.live import LiveTradingChecklist

    checklist_path.parent.mkdir(parents=True, exist_ok=True)
    checklist = (
        LiveTradingChecklist.read_json(str(checklist_path))
        if checklist_path.exists()
        else LiveTradingChecklist.default()
    )
    if mark_ready:
        for item in list(checklist.items):
            checklist.mark(
                item.key,
                completed=True,
                notes="auto_marked_ready_for_live_smoke",
            )
    checklist.write_json(str(checklist_path))
    return checklist


def _apply_readiness_gate_to_checklist(
    checklist,
    *,
    readiness_report_path: Path | None,
) -> dict[str, object]:
    if readiness_report_path is None:
        return {
            "enabled": False,
            "path": None,
            "passed": None,
            "reason": "not_provided",
        }

    from tradingagents.live import LiveReadinessReport

    report = LiveReadinessReport.read_json(str(readiness_report_path))
    paper_checks = [check for check in report.checks if check.name != "shadow_drift"]
    shadow_checks = [check for check in report.checks if check.name == "shadow_drift"]
    paper_passed = all(check.passed for check in paper_checks) if paper_checks else bool(report.passed)
    shadow_passed = all(check.passed for check in shadow_checks) if shadow_checks else bool(report.passed)

    checklist.mark(
        "paper_validation",
        completed=paper_passed,
        notes=f"readiness_report={readiness_report_path.name} paper_checks_passed={paper_passed}",
    )
    checklist.mark(
        "shadow_validation",
        completed=shadow_passed,
        notes=f"readiness_report={readiness_report_path.name} shadow_checks_passed={shadow_passed}",
    )
    return {
        "enabled": True,
        "path": str(readiness_report_path),
        "passed": report.passed,
        "paper_passed": paper_passed,
        "shadow_passed": shadow_passed,
        "failed_checks": [check.name for check in report.checks if not check.passed],
    }


def _enforce_real_order_readiness_gate(checklist, readiness_gate: dict[str, object]) -> dict[str, object]:
    allowed = bool(readiness_gate.get("passed"))
    if not allowed:
        checklist.mark(
            "paper_validation",
            completed=False,
            notes="real_order_submission_requires_passed_readiness_report",
        )
        checklist.mark(
            "shadow_validation",
            completed=False,
            notes="real_order_submission_requires_passed_readiness_report",
        )
    return {
        **readiness_gate,
        "required_for_real_orders": True,
        "real_order_submission_allowed": allowed,
    }


def _current_account_weights(account, prices: dict[str, float]) -> dict[str, float]:
    nav = account.nav
    if nav <= 0:
        return {}

    weights: dict[str, float] = {}
    for ticker, position in account.positions.items():
        reference_price = position.last_price
        if reference_price is None:
            reference_price = prices.get(ticker)
        if reference_price is None or reference_price <= 0:
            continue
        weights[ticker] = (position.quantity * reference_price) / nav
    return weights


def _allocation_tickers(
    *,
    base_tickers: list[str],
    account,
    allocator_config,
) -> list[str]:
    symbols = [ticker.strip().upper() for ticker in list(base_tickers or []) if ticker]
    if getattr(allocator_config, "enable_inverse_etf_hedge", False):
        hedge_ticker = str(
            getattr(allocator_config, "inverse_hedge_ticker", "") or ""
        ).strip().upper()
        if hedge_ticker:
            symbols.append(hedge_ticker)
    for ticker in getattr(account, "positions", {}) or {}:
        symbols.append(str(ticker).strip().upper())
    return list(dict.fromkeys([ticker for ticker in symbols if ticker]))


def _build_allocator_market_snapshot(
    *,
    provider,
    tickers: list[str],
    trade_date: str,
    lookback_days: int = 90,
):
    from tradingagents.portfolio import AllocationMarketSnapshot

    if provider is None:
        return AllocationMarketSnapshot()

    inverse_like_tickers = {
        "SH",
        "SDS",
        "SPXU",
        "PSQ",
        "QID",
        "SQQQ",
        "DOG",
        "RWM",
        "TWM",
        "SOXS",
        "FAZ",
    }
    avg_dollar_volume_by_ticker: dict[str, float] = {}
    volatility_by_ticker: dict[str, float] = {}
    returns_by_ticker: dict[str, pd.Series] = {}
    beta_by_ticker: dict[str, float] = {}
    sector_map_by_ticker: dict[str, str] = {
        ticker: "HEDGE"
        for ticker in tickers
        if ticker.strip().upper() in inverse_like_tickers
    }
    benchmark_ticker = "SPY"

    for ticker in list(dict.fromkeys([item.strip().upper() for item in tickers if item.strip()])):
        try:
            bars = provider.get_bars_until(
                ticker,
                trade_date,
                lookback_days=lookback_days,
            )
        except Exception:
            continue
        if bars is None or bars.empty:
            continue

        frame = bars.copy()
        frame["date"] = pd.to_datetime(frame["date"])
        closes = frame["close"].astype(float)
        returns = closes.pct_change().dropna()
        if not returns.empty:
            indexed_returns = pd.Series(
                returns.values,
                index=frame["date"].iloc[1:].reset_index(drop=True),
                name=ticker,
            )
            returns_by_ticker[ticker] = indexed_returns
            volatility_by_ticker[ticker] = float(
                returns.tail(min(20, len(returns))).std(ddof=0) if len(returns) > 1 else 0.0
            )
        if "volume" in frame.columns:
            dollar_volume = closes * frame["volume"].astype(float)
            avg_dollar_volume_by_ticker[ticker] = float(
                dollar_volume.tail(min(20, len(dollar_volume))).mean()
            )

    correlation_matrix: dict[str, dict[str, float]] = {}
    if returns_by_ticker:
        returns_frame = pd.concat(returns_by_ticker.values(), axis=1, join="outer")
        returns_frame.columns = list(returns_by_ticker.keys())
        correlation_frame = returns_frame.corr(min_periods=5)
        correlation_matrix = {
            str(row_label).upper(): {
                str(column_label).upper(): float(value)
                for column_label, value in row.dropna().to_dict().items()
            }
            for row_label, row in correlation_frame.iterrows()
        }

    benchmark_returns = returns_by_ticker.get(benchmark_ticker)
    benchmark_variance = None
    if benchmark_returns is None:
        try:
            benchmark_bars = provider.get_bars_until(
                benchmark_ticker,
                trade_date,
                lookback_days=lookback_days,
            )
        except Exception:
            benchmark_bars = None
        if benchmark_bars is not None and not benchmark_bars.empty:
            benchmark_frame = benchmark_bars.copy()
            benchmark_frame["date"] = pd.to_datetime(benchmark_frame["date"])
            benchmark_series = benchmark_frame["close"].astype(float).pct_change().dropna()
            if not benchmark_series.empty:
                benchmark_returns = pd.Series(
                    benchmark_series.values,
                    index=benchmark_frame["date"].iloc[1:].reset_index(drop=True),
                    name=benchmark_ticker,
                )
    if benchmark_returns is not None and not benchmark_returns.empty:
        benchmark_variance = float(benchmark_returns.var(ddof=0))

    for ticker, returns_series in returns_by_ticker.items():
        if ticker == benchmark_ticker:
            beta_by_ticker[ticker] = 1.0
            continue
        if benchmark_returns is None or benchmark_returns.empty or not benchmark_variance or benchmark_variance <= 0:
            if ticker in inverse_like_tickers:
                beta_by_ticker[ticker] = -1.0
            continue
        aligned = pd.concat([returns_series, benchmark_returns], axis=1, join="inner").dropna()
        if len(aligned) < 5:
            if ticker in inverse_like_tickers:
                beta_by_ticker[ticker] = -1.0
            continue
        covariance = float(aligned.iloc[:, 0].cov(aligned.iloc[:, 1], ddof=0))
        beta_by_ticker[ticker] = covariance / benchmark_variance if benchmark_variance > 0 else 1.0

    return AllocationMarketSnapshot(
        avg_dollar_volume_by_ticker=avg_dollar_volume_by_ticker,
        volatility_by_ticker=volatility_by_ticker,
        correlation_matrix=correlation_matrix,
        beta_by_ticker=beta_by_ticker,
        sector_map_by_ticker=sector_map_by_ticker,
        benchmark_ticker=benchmark_ticker,
    )


def _collect_batch_trade_dates(
    *,
    historical_provider,
    tickers: list[str],
    start_date: str,
    end_date: str,
) -> list[str]:
    dates = set()
    symbols = list(dict.fromkeys([*tickers, "SPY"]))
    for symbol in symbols:
        bars = historical_provider.get_daily_bars(symbol, start_date, end_date)
        for ts in bars["date"]:
            dates.add(ts.strftime("%Y-%m-%d"))

    ordered = sorted(dates)
    executable_dates = []
    for trade_date in ordered:
        try:
            for ticker in tickers:
                historical_provider.get_next_bar_after(ticker, trade_date)
            executable_dates.append(trade_date)
        except Exception:
            continue
    return executable_dates


def _build_signal_sector_map(
    *,
    signals: list,
    market_snapshot,
    account=None,
) -> dict[str, str]:
    sector_map = dict(getattr(market_snapshot, "sector_map_by_ticker", {}) or {})
    for signal in list(signals or []):
        metadata = dict(signal.metadata or {})
        sector = metadata.get("sector")
        if sector is not None and str(sector).strip():
            sector_map[signal.ticker] = str(sector).strip().upper()
        elif str(metadata.get("source", "") or "").strip().lower() == "inverse_etf_hedge":
            sector_map[signal.ticker] = "HEDGE"
    for ticker in getattr(account, "positions", {}) or {}:
        upper_ticker = str(ticker).strip().upper()
        if upper_ticker not in sector_map and upper_ticker in {"SH", "SDS", "SPXU", "PSQ", "QID", "SQQQ"}:
            sector_map[upper_ticker] = "HEDGE"
    return sector_map


def _score_adaptive_universe_candidate(
    *,
    provider,
    ticker: str,
    trade_date: str,
) -> dict[str, object] | None:
    try:
        bars = provider.get_bars_until(ticker, trade_date, lookback_days=90)
        provider.get_next_bar_after(ticker, trade_date)
    except Exception:
        return None

    if bars is None or bars.empty or len(bars) < 35:
        return None

    frame = bars.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    frame = frame.sort_values("date").reset_index(drop=True)
    closes = frame["close"].astype(float)
    if closes.empty or float(closes.iloc[-1]) <= 0:
        return None

    volumes = (
        frame["volume"].astype(float)
        if "volume" in frame.columns
        else pd.Series([0.0] * len(frame))
    )
    avg_dollar_volume_20 = float((closes * volumes).tail(min(20, len(frame))).mean() or 0.0)
    if avg_dollar_volume_20 < 5_000_000.0:
        return None

    def _window_return(window: int) -> float:
        if len(closes) <= window:
            return 0.0
        start_value = float(closes.iloc[-window - 1])
        end_value = float(closes.iloc[-1])
        if start_value <= 0:
            return 0.0
        return (end_value / start_value) - 1.0

    trailing_20 = closes.tail(min(20, len(closes)))
    ma_20 = float(trailing_20.mean() or 0.0)
    close_now = float(closes.iloc[-1])
    distance_from_high_20 = (
        0.0
        if trailing_20.empty or float(trailing_20.max()) <= 0
        else (close_now / float(trailing_20.max())) - 1.0
    )
    volatility_20 = float(closes.pct_change().dropna().tail(20).std(ddof=0) or 0.0)
    trend_strength_20 = 0.0 if ma_20 <= 0 else (close_now / ma_20) - 1.0
    return_20d = _window_return(20)
    return_10d = _window_return(10)
    return_5d = _window_return(5)

    score = (return_20d * 1.25) + (return_10d * 0.75) + (trend_strength_20 * 0.6)
    score += distance_from_high_20 * 0.2
    score -= max(volatility_20 - 0.04, 0.0) * 0.6
    score -= max(return_5d - 0.08, 0.0) * 0.35
    score += min(avg_dollar_volume_20 / 25_000_000.0, 2.0) * 0.002

    return {
        "ticker": ticker,
        "score": round(float(score), 6),
        "return_20d": round(float(return_20d), 6),
        "return_10d": round(float(return_10d), 6),
        "return_5d": round(float(return_5d), 6),
        "trend_strength_20": round(float(trend_strength_20), 6),
        "distance_from_high_20": round(float(distance_from_high_20), 6),
        "volatility_20": round(float(volatility_20), 6),
        "avg_dollar_volume_20": round(float(avg_dollar_volume_20), 2),
    }


def _select_adaptive_watchlist_tickers(
    *,
    base_tickers: list[str],
    pinned_tickers: list[str] | None,
    trade_date: str,
    provider,
    target_size: int,
    universe_file: str | Path,
) -> tuple[list[str], dict[str, object]]:
    universe_path = _resolve_repo_path(universe_file)
    if not universe_path.exists():
        raise FileNotFoundError(f"Adaptive universe file does not exist: {universe_path}")

    universe_tickers = load_ticker_list_from_file(universe_path)
    base_list = list(
        dict.fromkeys(
            str(ticker).strip().upper()
            for ticker in (base_tickers or [])
            if str(ticker).strip()
        )
    )
    pinned_only = list(
        dict.fromkeys(
            str(ticker).strip().upper()
            for ticker in (pinned_tickers or [])
            if str(ticker).strip()
        )
    )
    slot_exempt_pinned_tickers = {
        "SH",
        "SDS",
        "SPXU",
        "PSQ",
        "QID",
        "SQQQ",
        "DOG",
        "RWM",
        "TWM",
        "SOXS",
        "FAZ",
    }
    base_set = set(base_list)
    slot_consuming_pinned = list(base_list)
    slot_exempt_pinned: list[str] = []
    for ticker in pinned_only:
        if ticker in base_set:
            continue
        if ticker in slot_exempt_pinned_tickers:
            slot_exempt_pinned.append(ticker)
            continue
        # Existing holdings still need signals, but they should not reduce
        # external alpha-candidate capacity for the adaptive watchlist.
        slot_exempt_pinned.append(ticker)

    pinned = list(dict.fromkeys([*slot_consuming_pinned, *slot_exempt_pinned]))
    resolved_target_size = max(int(target_size), len(slot_consuming_pinned))
    extras_needed = max(0, resolved_target_size - len(slot_consuming_pinned))
    excluded_tickers = _load_adaptive_universe_excluded_tickers()

    if extras_needed <= 0:
        return pinned, {
            "enabled": True,
            "reason": "target_already_satisfied",
            "trade_date": trade_date,
            "source_universe_file": str(universe_path),
            "base_tickers": list(dict.fromkeys([str(t).strip().upper() for t in base_tickers if str(t).strip()])),
            "pinned_tickers": pinned,
            "target_size": resolved_target_size,
            "candidate_count": 0,
            "excluded_tickers": sorted(excluded_tickers),
            "selected_tickers": pinned,
            "selected_external_tickers": [],
            "top_candidates": [],
        }

    scored_candidates: list[dict[str, object]] = []
    pinned_set = set(pinned)
    for ticker in universe_tickers:
        if ticker in pinned_set:
            continue
        if ticker in excluded_tickers:
            continue
        candidate = _score_adaptive_universe_candidate(
            provider=provider,
            ticker=ticker,
            trade_date=trade_date,
        )
        if candidate is not None:
            scored_candidates.append(candidate)

    scored_candidates.sort(
        key=lambda item: (-float(item["score"]), str(item["ticker"]))
    )
    calibrated_candidates, calibration_summary = _calibrate_adaptive_universe_candidates_with_learning(
        candidates=scored_candidates,
        provider=provider,
        trade_date=trade_date,
        extras_needed=extras_needed,
    )
    preferred_tickers = _load_adaptive_universe_preferred_tickers()
    viable_long_candidates = [
        item for item in calibrated_candidates
        if _adaptive_universe_candidate_is_viable_long(item)
    ]
    constructive_long_candidates = [
        item for item in calibrated_candidates
        if _adaptive_universe_candidate_has_constructive_long_edge(item)
    ]
    preferred_recovery_candidates = [
        item for item in calibrated_candidates
        if _adaptive_universe_candidate_is_preferred_recovery_long(
            item,
            preferred_tickers=preferred_tickers,
        )
    ]
    selection_pool_reason = "top_candidates_fallback"
    selected_candidate_pool = calibrated_candidates
    if calibration_summary.get("enabled"):
        if viable_long_candidates:
            selected_candidate_pool = viable_long_candidates
            selection_pool_reason = "viable_long_candidates"
        elif constructive_long_candidates:
            selected_candidate_pool = constructive_long_candidates
            selection_pool_reason = "constructive_long_candidates"
        elif preferred_recovery_candidates:
            selected_candidate_pool = preferred_recovery_candidates
            selection_pool_reason = "preferred_recovery_candidates"
        else:
            selected_candidate_pool = []
            selection_pool_reason = "no_constructive_long_candidates"
    preferred_recovery_set = {
        str(item.get("ticker", "")).strip().upper()
        for item in preferred_recovery_candidates
        if str(item.get("ticker", "")).strip()
    }
    selected_external_candidates = [
        {
            **dict(item),
            "preferred_recovery": str(item.get("ticker", "")).strip().upper() in preferred_recovery_set,
        }
        for item in list(selected_candidate_pool[:extras_needed])
    ]
    if (
        calibration_summary.get("enabled")
        and selection_pool_reason == "constructive_long_candidates"
        and len(selected_external_candidates) < extras_needed
        and preferred_recovery_candidates
    ):
        existing_tickers = {
            str(item.get("ticker", "")).strip().upper()
            for item in selected_external_candidates
        }
        for candidate in preferred_recovery_candidates:
            ticker = str(candidate.get("ticker", "")).strip().upper()
            if ticker in existing_tickers:
                continue
            selected_external_candidates.append(
                {
                    **dict(candidate),
                    "preferred_recovery": ticker in preferred_recovery_set,
                }
            )
            existing_tickers.add(ticker)
            if len(selected_external_candidates) >= extras_needed:
                break
        if len(selected_external_candidates) > 0:
            selection_pool_reason = "constructive_plus_preferred_recovery"
    selected_external_tickers = [
        str(item["ticker"])
        for item in selected_external_candidates
    ]
    selected_tickers = list(
        dict.fromkeys([*slot_consuming_pinned, *selected_external_tickers, *slot_exempt_pinned])
    )
    return selected_tickers, {
        "enabled": True,
        "reason": "ok",
        "selection_pool_reason": selection_pool_reason,
        "trade_date": trade_date,
        "source_universe_file": str(universe_path),
        "base_tickers": list(dict.fromkeys([str(t).strip().upper() for t in base_tickers if str(t).strip()])),
        "pinned_tickers": pinned,
        "slot_exempt_pinned_tickers": list(slot_exempt_pinned),
        "target_size": resolved_target_size,
        "candidate_count": len(scored_candidates),
        "excluded_tickers": sorted(excluded_tickers),
        "viable_long_candidate_count": len(viable_long_candidates),
        "constructive_long_candidate_count": len(constructive_long_candidates),
        "preferred_recovery_candidate_count": len(preferred_recovery_candidates),
        "selected_tickers": selected_tickers,
        "selected_external_tickers": selected_external_tickers,
        "selected_external_candidates": selected_external_candidates,
        "top_candidates": calibrated_candidates[:5],
        "top_viable_long_candidates": viable_long_candidates[:5],
        "top_constructive_long_candidates": constructive_long_candidates[:5],
        "top_preferred_recovery_candidates": preferred_recovery_candidates[:5],
        "learning_calibration": calibration_summary,
    }


def _adaptive_watchlist_for_trade_date(
    *,
    base_tickers: list[str],
    pinned_tickers: list[str] | None,
    trade_date: str,
    provider,
    enabled: bool | None = None,
    universe_file: str | Path | None = None,
    target_size: int | None = None,
) -> tuple[list[str], dict[str, object]]:
    base_list = list(
        dict.fromkeys(
            [str(ticker).strip().upper() for ticker in (base_tickers or []) if str(ticker).strip()]
        )
    )
    pinned_list = list(
        dict.fromkeys(
            [str(ticker).strip().upper() for ticker in (pinned_tickers or []) if str(ticker).strip()]
        )
    )
    adaptive_enabled = _resolve_adaptive_universe_enabled(enabled)
    if not adaptive_enabled:
        return base_list, {
            "enabled": False,
            "reason": "disabled",
            "trade_date": trade_date,
            "selected_tickers": base_list,
        }

    resolved_universe_file = _resolve_adaptive_universe_file(universe_file)
    if resolved_universe_file is None:
        return base_list, {
            "enabled": False,
            "reason": "universe_file_missing",
            "trade_date": trade_date,
            "selected_tickers": base_list,
        }

    try:
        return _select_adaptive_watchlist_tickers(
            base_tickers=base_list,
            pinned_tickers=pinned_list,
            trade_date=trade_date,
            provider=provider,
            target_size=_resolve_adaptive_universe_target_size(
                target_size,
                base_count=len(base_list),
            ),
            universe_file=resolved_universe_file,
        )
    except Exception as exc:
        return base_list, {
            "enabled": False,
            "reason": f"adaptive_universe_error: {exc}",
            "trade_date": trade_date,
            "selected_tickers": base_list,
        }


def _adaptive_universe_learning_calibration_limit(*, extras_needed: int) -> int:
    raw_value = os.getenv("TRADINGAGENTS_ADAPTIVE_UNIVERSE_CALIBRATION_LIMIT", "").strip()
    if raw_value:
        try:
            return max(0, int(raw_value))
        except ValueError:
            pass
    return max(0, min(max(extras_needed * 6, 12), 18))


def _adaptive_universe_recent_ticker_selection_adjustment(
    *,
    sample_count: int,
    avg_after_cost_return: float,
    win_rate: float,
) -> float:
    if sample_count < 12:
        return 0.0

    penalty = 0.0
    bonus = 0.0

    if avg_after_cost_return < 0.0:
        penalty += min(abs(avg_after_cost_return) * 2.0, 0.06)
        if avg_after_cost_return <= -0.02:
            penalty += 0.02
        if win_rate < 0.35:
            penalty += min((0.35 - win_rate) * 0.12, 0.04)
    elif avg_after_cost_return > 0.01 and win_rate > 0.52:
        bonus += min(avg_after_cost_return * 1.5, 0.03)
        bonus += min((win_rate - 0.52) * 0.08, 0.02)

    return round(max(min(bonus - penalty, 0.05), -0.12), 6)


@lru_cache(maxsize=128)
def _adaptive_universe_recent_ticker_posterior_adjustments_cached(
    experience_db_path: str,
    experience_db_mtime_ns: int,
    trade_date: str,
    recent_days: int,
    min_samples: int,
) -> dict[str, dict[str, object]]:
    from tradingagents.learning import ExperienceStore, PRIMARY_LABEL_HORIZON

    store = ExperienceStore(experience_db_path)
    labeled = store.load_labeled()
    trade_ts = pd.Timestamp(trade_date)
    threshold = trade_ts - pd.Timedelta(days=max(int(recent_days), 1))
    grouped: dict[str, list[tuple[float, float]]] = {}

    for item in labeled:
        item_trade_date = str(item.trade_date or "").strip()
        if not item_trade_date:
            continue
        item_ts = pd.Timestamp(item_trade_date)
        if item_ts >= trade_ts or item_ts < threshold:
            continue
        ticker = str(item.ticker or "").strip().upper()
        if not ticker:
            continue
        label = (
            item.labels_by_horizon.get(int(PRIMARY_LABEL_HORIZON))
            or item.label
            or next(iter(item.labels_by_horizon.values()), None)
        )
        if label is None:
            continue
        after_cost_return = label.after_cost_directional_return
        if after_cost_return is None:
            after_cost_return = getattr(label, "forward_return", None)
        after_cost_success = label.after_cost_directional_success
        if after_cost_success is None:
            after_cost_success = getattr(label, "directional_success", None)
        if after_cost_return is None or after_cost_success is None:
            continue
        grouped.setdefault(ticker, []).append(
            (float(after_cost_return), float(after_cost_success))
        )

    adjustments: dict[str, dict[str, object]] = {}
    for ticker, samples in grouped.items():
        sample_count = len(samples)
        if sample_count < max(1, int(min_samples)):
            continue
        avg_after_cost_return = sum(item[0] for item in samples) / sample_count
        win_rate = sum(item[1] for item in samples) / sample_count
        selection_adjustment = _adaptive_universe_recent_ticker_selection_adjustment(
            sample_count=sample_count,
            avg_after_cost_return=float(avg_after_cost_return),
            win_rate=float(win_rate),
        )
        adjustments[ticker] = {
            "sample_count": sample_count,
            "avg_after_cost_return": round(avg_after_cost_return, 6),
            "win_rate": round(win_rate, 6),
            "selection_adjustment": selection_adjustment,
        }
    return adjustments


def _adaptive_universe_recent_ticker_posterior_adjustments(
    *,
    trade_date: str,
    recent_days: int = 90,
    min_samples: int = 3,
) -> dict[str, dict[str, object]]:
    artifact_paths = _learning_artifact_paths()
    experience_db_path = Path(artifact_paths["experience_db_path"])
    if not experience_db_path.exists():
        return {}
    try:
        mtime_ns = experience_db_path.stat().st_mtime_ns
    except OSError:
        return {}
    return _adaptive_universe_recent_ticker_posterior_adjustments_cached(
        str(experience_db_path.resolve()),
        int(mtime_ns),
        str(trade_date),
        int(recent_days),
        int(min_samples),
    )


@lru_cache(maxsize=4)
def _load_adaptive_universe_meta_model(path: str) -> tuple[object | None, str | None]:
    from tradingagents.learning import safe_load_meta_model

    return safe_load_meta_model(path)


def _adaptive_universe_learning_context_for_candidate(
    *,
    provider,
    ticker: str,
    trade_date: str,
    model,
) -> dict[str, object]:
    from tradingagents.learning import build_learning_context

    return build_learning_context(
        provider=provider,
        ticker=ticker,
        trade_date=trade_date,
        model=model,
    )


def _calibrate_adaptive_universe_candidates_with_learning(
    *,
    candidates: list[dict[str, object]],
    provider,
    trade_date: str,
    extras_needed: int,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    if not candidates:
        return [], {
            "enabled": False,
            "reason": "no_candidates",
            "calibrated_count": 0,
        }

    from tradingagents.learning import default_meta_model_path

    configured_model_path = (
        os.getenv("TRADINGAGENTS_META_MODEL_PATH", "").strip()
        or default_meta_model_path()
    )
    resolved_model_path = _resolve_repo_path(configured_model_path)
    model, load_error = _load_adaptive_universe_meta_model(str(resolved_model_path))
    if model is None:
        return list(candidates), {
            "enabled": False,
            "reason": "model_unavailable",
            "model_path": str(resolved_model_path),
            "load_error": load_error,
            "calibrated_count": 0,
        }

    calibration_limit = min(
        len(candidates),
        _adaptive_universe_learning_calibration_limit(extras_needed=extras_needed),
    )
    calibrated_candidates: list[dict[str, object]] = []
    calibrated_count = 0
    posterior_adjustments = _adaptive_universe_recent_ticker_posterior_adjustments(
        trade_date=trade_date,
    )

    for index, candidate in enumerate(list(candidates)):
        calibrated = dict(candidate)
        learning_meta = {
            "available": False,
            "preferred_direction": None,
            "directional_edge": None,
            "long_directional_probability": None,
            "long_expected_return": None,
            "short_directional_probability": None,
            "short_expected_return": None,
        }
        selection_score = float(candidate.get("score", 0.0) or 0.0)

        if index < calibration_limit:
            try:
                context = dict(
                    _adaptive_universe_learning_context_for_candidate(
                        provider=provider,
                        ticker=str(candidate["ticker"]),
                        trade_date=trade_date,
                        model=model,
                    )
                    or {}
                )
            except Exception as exc:
                context = {"available": False, "reason": f"learning_context_error: {exc}"}

            long_case = dict(context.get("long_case", {}) or {})
            short_case = dict(context.get("short_case", {}) or {})
            preferred_direction = str(context.get("preferred_direction", "flat") or "flat").strip().lower()
            long_probability = _optional_float(long_case.get("directional_success_probability")) or 0.0
            long_expected_return = _optional_float(long_case.get("expected_return")) or 0.0
            short_probability = _optional_float(short_case.get("directional_success_probability")) or 0.0
            short_expected_return = _optional_float(short_case.get("expected_return")) or 0.0
            long_edge = long_probability * max(long_expected_return, 0.0)
            short_edge = short_probability * max(short_expected_return, 0.0)
            directional_edge = long_edge - short_edge

            learning_meta = {
                "available": bool(context.get("available")),
                "preferred_direction": preferred_direction,
                "directional_edge": round(float(directional_edge), 6),
                "long_directional_probability": round(float(long_probability), 6),
                "long_expected_return": round(float(long_expected_return), 6),
                "short_directional_probability": round(float(short_probability), 6),
                "short_expected_return": round(float(short_expected_return), 6),
            }

            selection_score += max(directional_edge, 0.0) * 6.0
            if preferred_direction == "long":
                selection_score += 0.03 + max(long_expected_return, 0.0) * 0.8
            elif preferred_direction == "short":
                selection_score -= 0.05 + max(short_expected_return, 0.0) * 0.8
            else:
                selection_score += max(long_expected_return, 0.0) * 0.25

            if long_expected_return < 0:
                selection_score -= min(abs(long_expected_return), 0.05) * 0.6
            if short_expected_return > 0 and short_probability >= 0.45:
                selection_score -= min(short_expected_return, 0.06) * 0.9
            if long_probability >= 0.18 and long_expected_return >= 0.006:
                selection_score += 0.01

            calibrated_count += 1

        posterior_meta = dict(
            posterior_adjustments.get(str(candidate.get("ticker", "")).strip().upper(), {}) or {}
        )
        if posterior_meta:
            selection_score += float(posterior_meta.get("selection_adjustment", 0.0) or 0.0)

        calibrated["learning_calibration"] = learning_meta
        calibrated["recent_posterior"] = posterior_meta
        calibrated["selection_score"] = round(float(selection_score), 6)
        calibrated_candidates.append(calibrated)

    calibrated_candidates.sort(
        key=lambda item: (-float(item.get("selection_score", item.get("score", 0.0)) or 0.0), str(item["ticker"]))
    )
    return calibrated_candidates, {
        "enabled": True,
        "reason": "ok",
        "model_path": str(resolved_model_path),
        "load_error": load_error,
        "calibrated_count": calibrated_count,
        "calibration_limit": calibration_limit,
    }


def _adaptive_universe_candidate_is_viable_long(candidate: dict[str, object]) -> bool:
    calibration = dict(candidate.get("learning_calibration", {}) or {})
    if not calibration.get("available"):
        return False

    preferred_direction = str(calibration.get("preferred_direction", "flat") or "flat").strip().lower()
    long_probability = _optional_float(calibration.get("long_directional_probability")) or 0.0
    long_expected_return = _optional_float(calibration.get("long_expected_return")) or 0.0
    short_probability = _optional_float(calibration.get("short_directional_probability")) or 0.0
    short_expected_return = _optional_float(calibration.get("short_expected_return")) or 0.0
    distance_from_high_20 = _optional_float(candidate.get("distance_from_high_20"))
    return_10d = _optional_float(candidate.get("return_10d"))
    volatility_20 = _optional_float(candidate.get("volatility_20"))

    if preferred_direction == "short":
        return False
    if long_expected_return <= 0.003:
        return False
    if short_expected_return >= max(long_expected_return + 0.004, 0.012):
        return False
    if short_probability >= long_probability + 0.05:
        return False
    if distance_from_high_20 is not None and distance_from_high_20 > -0.02:
        return False
    if return_10d is not None and return_10d > 0.08:
        return False
    if volatility_20 is not None and volatility_20 > 0.04:
        return False
    return True


def _adaptive_universe_candidate_has_constructive_long_edge(candidate: dict[str, object]) -> bool:
    calibration = dict(candidate.get("learning_calibration", {}) or {})
    if not calibration.get("available"):
        return False

    posterior = dict(candidate.get("recent_posterior", {}) or {})
    preferred_direction = str(calibration.get("preferred_direction", "flat") or "flat").strip().lower()
    long_probability = _optional_float(calibration.get("long_directional_probability")) or 0.0
    long_expected_return = _optional_float(calibration.get("long_expected_return")) or 0.0
    short_probability = _optional_float(calibration.get("short_directional_probability")) or 0.0
    short_expected_return = _optional_float(calibration.get("short_expected_return")) or 0.0
    distance_from_high_20 = _optional_float(candidate.get("distance_from_high_20"))
    return_10d = _optional_float(candidate.get("return_10d"))
    volatility_20 = _optional_float(candidate.get("volatility_20"))
    posterior_adjustment = _optional_float(posterior.get("selection_adjustment")) or 0.0

    if preferred_direction == "short":
        return False
    if long_probability < 0.10:
        return False
    if long_expected_return < 0.005:
        return False
    if short_probability > long_probability + 0.08:
        return False
    if short_expected_return > long_expected_return + 0.015:
        return False
    if posterior_adjustment <= -0.1:
        return False
    if distance_from_high_20 is not None and distance_from_high_20 > 0.0:
        return False
    if return_10d is not None and return_10d > 0.14:
        return False
    if volatility_20 is not None and volatility_20 > 0.04:
        return False
    return True


def _adaptive_universe_candidate_is_preferred_recovery_long(
    candidate: dict[str, object],
    *,
    preferred_tickers: set[str],
) -> bool:
    ticker = str(candidate.get("ticker", "")).strip().upper()
    if ticker not in preferred_tickers:
        return False

    calibration = dict(candidate.get("learning_calibration", {}) or {})
    posterior = dict(candidate.get("recent_posterior", {}) or {})
    if not calibration.get("available"):
        return False

    preferred_direction = str(calibration.get("preferred_direction", "flat") or "flat").strip().lower()
    long_probability = _optional_float(calibration.get("long_directional_probability")) or 0.0
    long_expected_return = _optional_float(calibration.get("long_expected_return")) or 0.0
    short_probability = _optional_float(calibration.get("short_directional_probability")) or 0.0
    short_expected_return = _optional_float(calibration.get("short_expected_return")) or 0.0
    distance_from_high_20 = _optional_float(candidate.get("distance_from_high_20"))
    return_10d = _optional_float(candidate.get("return_10d"))
    volatility_20 = _optional_float(candidate.get("volatility_20"))
    posterior_adjustment = _optional_float(posterior.get("selection_adjustment")) or 0.0

    if preferred_direction == "short":
        return False
    if posterior_adjustment <= -0.03:
        return False
    if long_probability < 0.11:
        return False
    if long_expected_return < -0.003:
        return False
    if short_probability > long_probability + 0.05:
        return False
    if short_expected_return > max(long_expected_return + 0.012, 0.02):
        return False
    if distance_from_high_20 is not None and distance_from_high_20 > -0.03:
        return False
    if return_10d is not None and return_10d > 0.08:
        return False
    if volatility_20 is not None and volatility_20 > 0.035:
        return False
    return True


def _annotate_signals_with_adaptive_universe(
    signals: list,
    adaptive_universe_summary: dict[str, object] | None,
) -> list:
    from tradingagents.signals import Signal

    summary = dict(adaptive_universe_summary or {})
    selected_tickers = {
        str(ticker).strip().upper()
        for ticker in list(summary.get("selected_tickers", []) or [])
        if str(ticker).strip()
    }
    external_details = {
        str(item.get("ticker", "")).strip().upper(): dict(item)
        for item in list(summary.get("selected_external_candidates", []) or [])
        if str(item.get("ticker", "")).strip()
    }
    external_ranks = {
        str(ticker).strip().upper(): index
        for index, ticker in enumerate(
            [item for item in list(summary.get("selected_external_tickers", []) or []) if str(item).strip()],
            start=1,
        )
    }

    annotated_signals: list[Signal] = []
    for signal in list(signals or []):
        metadata = dict(signal.metadata or {})
        existing = dict(metadata.get("adaptive_universe", {}) or {})
        ticker = signal.ticker
        details = external_details.get(ticker, {})
        adaptive_meta = {
            **existing,
            "enabled": bool(summary.get("enabled")),
            "selected": ticker in selected_tickers,
            "selected_external": ticker in external_ranks,
            "selected_rank": external_ranks.get(ticker),
            "score": details.get("score"),
            "return_20d": details.get("return_20d"),
            "return_10d": details.get("return_10d"),
            "return_5d": details.get("return_5d"),
            "trend_strength_20": details.get("trend_strength_20"),
            "distance_from_high_20": details.get("distance_from_high_20"),
            "volatility_20": details.get("volatility_20"),
            "avg_dollar_volume_20": details.get("avg_dollar_volume_20"),
            "preferred_recovery": bool(details.get("preferred_recovery")),
        }
        metadata["adaptive_universe"] = adaptive_meta
        annotated_signals.append(
            Signal(
                ticker=signal.ticker,
                rating=signal.rating,
                confidence=signal.confidence,
                entry_timing=signal.entry_timing,
                target_weight_hint=signal.target_weight_hint,
                holding_horizon_days=signal.holding_horizon_days,
                stop_loss_pct=signal.stop_loss_pct,
                take_profit_pct=signal.take_profit_pct,
                thesis=signal.thesis,
                metadata=metadata,
            )
        )
    return annotated_signals


def _adaptive_candidate_context_map(
    adaptive_universe_summary: dict[str, object] | None,
) -> dict[str, dict[str, object]]:
    summary = dict(adaptive_universe_summary or {})
    contexts: dict[str, dict[str, object]] = {}
    for item in list(summary.get("selected_external_candidates", []) or []):
        ticker = str(item.get("ticker", "")).strip().upper()
        if not ticker:
            continue
        contexts[ticker] = {
            "selected_external": True,
            "selected_rank": item.get("selected_rank"),
            "score": item.get("score"),
            "selection_score": item.get("selection_score"),
            "return_20d": item.get("return_20d"),
            "return_10d": item.get("return_10d"),
            "return_5d": item.get("return_5d"),
            "trend_strength_20": item.get("trend_strength_20"),
            "distance_from_high_20": item.get("distance_from_high_20"),
            "volatility_20": item.get("volatility_20"),
            "avg_dollar_volume_20": item.get("avg_dollar_volume_20"),
            "preferred_recovery": bool(item.get("preferred_recovery")),
            "learning_calibration": dict(item.get("learning_calibration", {}) or {}),
            "recent_posterior": dict(item.get("recent_posterior", {}) or {}),
        }
    return contexts


def _adaptive_candidate_state_overrides_provider(
    adaptive_universe_summary: dict[str, object] | None,
):
    context_map = _adaptive_candidate_context_map(adaptive_universe_summary)

    def _provider(ticker: str, _trade_date: str) -> dict[str, object]:
        ticker_key = str(ticker).strip().upper()
        payload = context_map.get(ticker_key)
        if payload is None:
            return {}
        return {
            "adaptive_candidate_context": dict(payload),
        }

    return _provider


def _apply_adaptive_external_signal_adjustments(
    signals: list,
    *,
    allocator_config,
) -> tuple[list, dict[str, object]]:
    from tradingagents.signals import EntryTiming, Signal, SignalRating

    adjusted_signals: list[Signal] = []
    applied_tickers: list[str] = []
    considered_external = 0

    for signal in list(signals or []):
        metadata = dict(signal.metadata or {})
        adaptive_meta = dict(metadata.get("adaptive_universe", {}) or {})
        learning_context = dict(metadata.get("learning_context", {}) or {})
        learning_prediction = dict(metadata.get("learning_prediction", {}) or {})
        learning_overlay = dict(metadata.get("learning_overlay", {}) or {})
        runtime_context = dict(metadata.get("learning_runtime_context", {}) or {})
        feature_snapshot = dict(runtime_context.get("feature_snapshot", {}) or {})
        selected_external = bool(adaptive_meta.get("selected_external"))
        if selected_external:
            considered_external += 1

        if not selected_external:
            adjusted_signals.append(signal)
            continue

        adaptive_score = _optional_float(adaptive_meta.get("score")) or 0.0
        adaptive_rank_raw = adaptive_meta.get("selected_rank")
        try:
            adaptive_rank = int(adaptive_rank_raw) if adaptive_rank_raw is not None else None
        except (TypeError, ValueError):
            adaptive_rank = None

        preferred_direction = str(
            learning_context.get("preferred_direction", "flat") or "flat"
        ).strip().lower()
        long_case = dict(learning_context.get("long_case", {}) or {})
        short_case = dict(learning_context.get("short_case", {}) or {})
        long_probability = _optional_float(long_case.get("directional_success_probability")) or 0.0
        short_probability = _optional_float(short_case.get("directional_success_probability")) or 0.0
        long_expected_return = _optional_float(long_case.get("expected_return")) or 0.0
        short_expected_return = _optional_float(short_case.get("expected_return")) or 0.0
        predicted_probability = _optional_float(
            learning_prediction.get("directional_success_probability")
        ) or 0.0
        predicted_expected_return = _optional_float(
            learning_prediction.get("expected_return")
        ) or 0.0
        suppressor_flags = {
            str(item).strip()
            for item in list(learning_overlay.get("suppressor_flags", []) or [])
            if str(item).strip()
        }
        overlay_suppressed = bool(learning_overlay.get("failure_mode_suppressed"))
        distance_from_high_20 = _optional_float(
            feature_snapshot.get("distance_from_high_20", adaptive_meta.get("distance_from_high_20"))
        )
        return_10d = _optional_float(
            feature_snapshot.get("return_10d", adaptive_meta.get("return_10d"))
        )
        volatility_20 = _optional_float(
            feature_snapshot.get("volatility_20", adaptive_meta.get("volatility_20"))
        )
        market_regime = str(runtime_context.get("market_regime", "") or "").strip().lower()
        source = str(metadata.get("source", "") or "").strip().lower()

        strong_external = adaptive_score >= 0.20 and (adaptive_rank is None or adaptive_rank <= 2)
        no_clear_short_edge = (
            preferred_direction != "short"
            and short_expected_return <= 0.005
            and short_probability <= max(0.45, long_probability + 0.08)
        )
        tolerable_long_edge = long_expected_return >= -0.015
        positive_learning_prediction = (
            predicted_expected_return >= 0.005
            and predicted_probability >= 0.35
        )
        not_chasing_extended_breakout = (
            distance_from_high_20 is None or distance_from_high_20 <= -0.02
        )
        controlled_recent_runup = (
            return_10d is None or return_10d <= 0.06
        )
        manageable_volatility = (
            volatility_20 is None or volatility_20 <= 0.035
        )
        preferred_recovery = bool(adaptive_meta.get("preferred_recovery"))
        acceptable_suppressor_state = (
            not overlay_suppressed
            or suppressor_flags == {"fallback_signal_requires_stronger_edge"}
        )
        if market_regime == "high_volatility" and overlay_suppressed:
            acceptable_suppressor_state = False
        if "high_volatility_breakout_suppressed" in suppressor_flags:
            acceptable_suppressor_state = False
        portfolio_manager_candidate = (
            source == "portfolio_manager"
            and strong_external
            and preferred_direction != "short"
            and predicted_expected_return >= 0.008
            and predicted_probability >= 0.18
            and short_probability <= long_probability + 0.10
            and short_expected_return <= max(long_expected_return + 0.01, 0.015)
            and not_chasing_extended_breakout
            and controlled_recent_runup
            and manageable_volatility
            and signal.rating in {SignalRating.HOLD, SignalRating.UNDERWEIGHT}
        )
        fallback_candidate = (
            source == "fallback_rule"
            and strong_external
            and no_clear_short_edge
            and tolerable_long_edge
            and positive_learning_prediction
            and predicted_expected_return >= 0.008
            and not_chasing_extended_breakout
            and controlled_recent_runup
            and manageable_volatility
            and acceptable_suppressor_state
            and signal.rating in {SignalRating.HOLD, SignalRating.UNDERWEIGHT}
        )
        preferred_recovery_candidate = (
            source == "portfolio_manager"
            and preferred_recovery
            and adaptive_score >= 0.08
            and (adaptive_rank is None or adaptive_rank <= 1)
            and preferred_direction != "short"
            and predicted_expected_return >= 0.02
            and predicted_probability >= 0.16
            and long_expected_return >= 0.008
            and short_expected_return <= long_expected_return + 0.01
            and short_probability <= long_probability + 0.05
            and distance_from_high_20 is not None
            and distance_from_high_20 <= -0.08
            and (return_10d is None or return_10d <= 0.0)
            and manageable_volatility
            and signal.rating in {SignalRating.HOLD, SignalRating.UNDERWEIGHT}
        )
        should_apply = portfolio_manager_candidate or fallback_candidate or preferred_recovery_candidate

        override_meta = {
            "applied": should_apply,
            "adaptive_score": round(float(adaptive_score), 6),
            "adaptive_rank": adaptive_rank,
            "preferred_direction": preferred_direction,
            "long_directional_probability": round(float(long_probability), 6),
            "short_directional_probability": round(float(short_probability), 6),
            "long_expected_return": round(float(long_expected_return), 6),
            "short_expected_return": round(float(short_expected_return), 6),
            "predicted_directional_probability": round(float(predicted_probability), 6),
            "predicted_expected_return": round(float(predicted_expected_return), 6),
            "distance_from_high_20": None if distance_from_high_20 is None else round(float(distance_from_high_20), 6),
            "return_10d": None if return_10d is None else round(float(return_10d), 6),
            "volatility_20": None if volatility_20 is None else round(float(volatility_20), 6),
            "market_regime": market_regime or None,
            "overlay_suppressed": overlay_suppressed,
            "suppressor_flags": sorted(suppressor_flags),
            "source": source,
            "portfolio_manager_candidate": portfolio_manager_candidate,
            "fallback_candidate": fallback_candidate,
            "preferred_recovery_candidate": preferred_recovery_candidate,
            "reason": (
                "preferred_recovery_long_context"
                if preferred_recovery_candidate
                else (
                    "strong_external_momentum_without_short_edge"
                    if should_apply
                    else "conditions_not_met"
                )
            ),
        }

        if not should_apply:
            metadata["adaptive_external_override"] = override_meta
            adjusted_signals.append(
                Signal(
                    ticker=signal.ticker,
                    rating=signal.rating,
                    confidence=signal.confidence,
                    entry_timing=signal.entry_timing,
                    target_weight_hint=signal.target_weight_hint,
                    holding_horizon_days=signal.holding_horizon_days,
                    stop_loss_pct=signal.stop_loss_pct,
                    take_profit_pct=signal.take_profit_pct,
                    thesis=signal.thesis,
                    metadata=metadata,
                )
            )
            continue

        if preferred_recovery_candidate:
            override_probability = round(
                min(0.62, max(float(predicted_probability), float(long_probability), 0.56)),
                6,
            )
            override_expected_return = round(
                min(0.02, max(0.008, float(predicted_expected_return), float(long_expected_return))),
                6,
            )
            override_weight_hint = round(
                min(
                    float(getattr(allocator_config, "max_position_weight", 0.15) or 0.15),
                    max(float(signal.target_weight_hint or 0.0), 0.02),
                ),
                6,
            )
        else:
            override_probability = round(
                min(0.68, max(float(long_probability), 0.56, 0.48 + (adaptive_score * 0.45))),
                6,
            )
            override_expected_return = round(
                min(0.025, max(0.006, adaptive_score * 0.05, max(long_expected_return, 0.0))),
                6,
            )
            override_weight_hint = round(
                min(
                    float(getattr(allocator_config, "max_position_weight", 0.15) or 0.15),
                    max(
                        float(signal.target_weight_hint or 0.0),
                        max(
                            0.035,
                            float(getattr(allocator_config, "max_position_weight", 0.15) or 0.15)
                            * 0.3,
                        ),
                    ),
                ),
                6,
            )
        override_meta |= {
            "directional_success_probability": override_probability,
            "expected_return": override_expected_return,
            "target_weight_hint": override_weight_hint,
        }
        promoted_confidence = round(
            min(
                0.82,
                max(
                    float(signal.confidence),
                    override_probability,
                    float(getattr(allocator_config, "min_confidence", 0.55) or 0.55) + 0.01,
                    0.61 if preferred_recovery_candidate else 0.0,
                ),
            ),
            6,
        )
        override_meta["confidence"] = promoted_confidence
        metadata["adaptive_external_override"] = override_meta
        applied_tickers.append(signal.ticker)
        thesis = str(signal.thesis or "").strip()
        thesis = (
            f"{thesis} External adaptive-universe momentum overrode a neutral/defensive final stance."
            if thesis
            else "External adaptive-universe momentum overrode a neutral/defensive final stance."
        )
        adjusted_signals.append(
            Signal(
                ticker=signal.ticker,
                rating=SignalRating.OVERWEIGHT,
                confidence=promoted_confidence,
                entry_timing=EntryTiming.NEXT_OPEN,
                target_weight_hint=override_weight_hint,
                holding_horizon_days=signal.holding_horizon_days,
                stop_loss_pct=signal.stop_loss_pct,
                take_profit_pct=signal.take_profit_pct,
                thesis=thesis[:280],
                metadata=metadata,
            )
        )

    return adjusted_signals, {
        "considered_external_count": considered_external,
        "applied_count": len(applied_tickers),
        "applied_tickers": applied_tickers,
    }


def _apply_bear_buyish_density_quota(
    signals: list,
    *,
    allocator_config,
) -> tuple[list, dict[str, object]]:
    from tradingagents.signals import EntryTiming, Signal, SignalRating

    if not bool(getattr(allocator_config, "enable_bear_buyish_density_quota", False)):
        return list(signals or []), {
            "enabled": False,
            "reason": "disabled",
            "demoted_count": 0,
            "demoted_tickers": [],
        }

    signals = list(signals or [])
    if not signals:
        return [], {
            "enabled": False,
            "reason": "no_signals",
            "demoted_count": 0,
            "demoted_tickers": [],
        }

    daily_quota = max(1, int(getattr(allocator_config, "bear_buyish_daily_quota", 5) or 5))
    selected_external_quota = max(
        0, int(getattr(allocator_config, "bear_buyish_selected_external_quota", 1) or 0)
    )
    flat_probe_quota = max(
        0, int(getattr(allocator_config, "bear_buyish_flat_probe_quota", 1) or 0)
    )
    native_quota = max(
        0, int(getattr(allocator_config, "bear_buyish_native_quota", 3) or 0)
    )

    candidates: list[dict[str, object]] = []
    for signal in signals:
        metadata = dict(signal.metadata or {})
        if str(metadata.get("source", "") or "").strip().lower() != "portfolio_manager":
            continue
        if signal.rating not in {SignalRating.BUY, SignalRating.OVERWEIGHT}:
            continue

        runtime_context = dict(metadata.get("learning_runtime_context", {}) or {})
        if str(runtime_context.get("market_regime", "") or "").strip().lower() != "bear":
            continue

        learning_context = dict(metadata.get("learning_context", {}) or {})
        feature_snapshot = dict(runtime_context.get("feature_snapshot", {}) or {})
        adaptive_context = dict(metadata.get("adaptive_candidate_context", {}) or {})
        adaptive_universe = dict(metadata.get("adaptive_universe", {}) or {})
        cross_sectional = dict(metadata.get("cross_sectional_selection", {}) or {})
        canonicalization = dict(metadata.get("canonicalization", {}) or {})
        native_quality = dict(metadata.get("native_long_quality", {}) or {})
        learning_prediction = dict(metadata.get("learning_prediction", {}) or {})
        long_case = dict(learning_context.get("long_case", {}) or {})
        long_horizon_predictions = dict(long_case.get("horizon_predictions", {}) or {})

        selected_external = bool(adaptive_context.get("selected_external")) or bool(
            adaptive_universe.get("selected_external")
        )
        cross_promoted = bool(cross_sectional.get("promoted"))
        flat_probe = bool((metadata.get("flat_context_probe") or {}).get("used"))
        if cross_promoted:
            category = "cross_promoted"
        elif selected_external:
            category = "selected_external"
        elif flat_probe:
            category = "flat_probe"
        else:
            category = "native"

        prediction_expected_return = _optional_float(learning_prediction.get("expected_return")) or 0.0
        long_expected_return = _optional_float(long_case.get("expected_return")) or 0.0
        long_probability = _optional_float(long_case.get("directional_success_probability")) or 0.0
        max_long_horizon_return = max(
            [
                float(long_expected_return or 0.0),
                *[
                    float((payload or {}).get("expected_return", 0.0) or 0.0)
                    for payload in long_horizon_predictions.values()
                ],
            ],
            default=float(long_expected_return or 0.0),
        )
        raw_confidence = _optional_float(canonicalization.get("raw_confidence"))
        if raw_confidence is None:
            raw_confidence = _optional_float(signal.confidence) or 0.0
        native_quality_score = _optional_float(native_quality.get("score")) or 0.0
        selection_score = _optional_float(
            adaptive_context.get("selection_score", adaptive_context.get("score"))
        )
        if selection_score is None:
            selection_score = _optional_float(adaptive_universe.get("score"))
        adaptive_rank_raw = adaptive_universe.get("selected_rank")
        try:
            adaptive_rank = int(adaptive_rank_raw) if adaptive_rank_raw is not None else None
        except (TypeError, ValueError):
            adaptive_rank = None
        distance_from_high_20 = _optional_float(feature_snapshot.get("distance_from_high_20"))
        return_5d = _optional_float(feature_snapshot.get("return_5d"))
        return_20d = _optional_float(feature_snapshot.get("return_20d"))
        ma_gap_20_60 = _optional_float(feature_snapshot.get("ma_gap_20_60"))
        volatility_20 = _optional_float(feature_snapshot.get("volatility_20"))

        score = 0.0
        score += max(float(prediction_expected_return), 0.0) * 1.5
        score += max(float(long_expected_return), 0.0) * 1.0
        score += max(float(max_long_horizon_return), 0.0) * 0.45
        score += max(float(long_probability), 0.0) * 0.08
        score += max(float(raw_confidence) - 0.5, 0.0) * 0.05
        score += max(float(native_quality_score), 0.0) * 0.03
        if cross_promoted:
            score += 0.02
        if selected_external and selection_score is not None:
            score += min(max(float(selection_score), 0.0), 0.6) * 0.05
            if adaptive_rank is not None and adaptive_rank <= 2:
                score += 0.01

        if distance_from_high_20 is not None and float(distance_from_high_20) >= -0.03:
            score -= 0.03
        if return_5d is not None and float(return_5d) >= 0.06:
            score -= 0.025
        if ma_gap_20_60 is not None and float(ma_gap_20_60) <= -0.05:
            score -= 0.02
        if selected_external and selection_score is not None and float(selection_score) <= 0.1:
            score -= 0.02
        if selected_external and return_20d is not None and float(return_20d) >= 0.2:
            score -= 0.025
        if category == "native" and str(learning_context.get("preferred_direction", "") or "").strip().lower() == "long" and float(long_probability) < 0.6:
            score -= 0.015

        candidates.append(
            {
                "signal": signal,
                "category": category,
                "score": round(float(score), 6),
            }
        )

    if not candidates:
        return signals, {
            "enabled": True,
            "reason": "no_bear_buyish_candidates",
            "demoted_count": 0,
            "demoted_tickers": [],
        }

    candidates_by_category: dict[str, list[dict[str, object]]] = {}
    for item in candidates:
        candidates_by_category.setdefault(str(item["category"]), []).append(item)

    keepers: set[str] = set()
    for category, quota in (
        ("selected_external", selected_external_quota),
        ("flat_probe", flat_probe_quota),
        ("native", native_quota),
    ):
        entries = sorted(
            candidates_by_category.get(category, []),
            key=lambda item: (-float(item["score"]), item["signal"].ticker),
        )
        for item in entries[:quota]:
            keepers.add(item["signal"].ticker)
    for item in candidates_by_category.get("cross_promoted", []):
        keepers.add(item["signal"].ticker)

    kept_candidates = [
        item for item in candidates if item["signal"].ticker in keepers
    ]
    if len(kept_candidates) > daily_quota:
        kept_candidates.sort(key=lambda item: (-float(item["score"]), item["signal"].ticker))
        keepers = {item["signal"].ticker for item in kept_candidates[:daily_quota]}

    demoted_tickers: list[str] = []
    demoted_by_category: Counter[str] = Counter()
    updated_signals: list[Signal] = []
    for signal in signals:
        candidate = next((item for item in candidates if item["signal"].ticker == signal.ticker), None)
        if candidate is None or signal.ticker in keepers:
            updated_signals.append(signal)
            continue

        metadata = dict(signal.metadata or {})
        metadata["bear_buyish_density_quota"] = {
            "applied": True,
            "category": str(candidate["category"]),
            "score": round(float(candidate["score"]), 6),
            "daily_quota": daily_quota,
            "selected_external_quota": selected_external_quota,
            "flat_probe_quota": flat_probe_quota,
            "native_quota": native_quota,
        }
        demoted_tickers.append(signal.ticker)
        demoted_by_category[str(candidate["category"])] += 1
        updated_signals.append(
            Signal(
                ticker=signal.ticker,
                rating=SignalRating.HOLD,
                confidence=min(float(signal.confidence), 0.5),
                entry_timing=EntryTiming.NO_ACTION,
                target_weight_hint=None,
                holding_horizon_days=signal.holding_horizon_days,
                stop_loss_pct=signal.stop_loss_pct,
                take_profit_pct=signal.take_profit_pct,
                thesis=str(signal.thesis or "")[:280],
                metadata=metadata,
            )
        )

    return updated_signals, {
        "enabled": True,
        "reason": "ok",
        "candidate_count": len(candidates),
        "kept_count": len(keepers),
        "demoted_count": len(demoted_tickers),
        "demoted_tickers": demoted_tickers,
        "demoted_by_category": dict(sorted(demoted_by_category.items())),
    }


def _build_signal_diagnostic_rows(
    *,
    signals: list,
    requested_tickers: list[str],
    effective_tickers: list[str],
    signal_errors: dict[str, str] | None = None,
) -> list[dict[str, object]]:
    requested_set = {
        str(ticker).strip().upper()
        for ticker in list(requested_tickers or [])
        if str(ticker).strip()
    }
    effective_set = {
        str(ticker).strip().upper()
        for ticker in list(effective_tickers or [])
        if str(ticker).strip()
    }
    rows: list[dict[str, object]] = []
    signal_errors = {
        str(ticker).strip().upper(): str(message)
        for ticker, message in dict(signal_errors or {}).items()
        if str(ticker).strip()
    }
    for signal in list(signals or []):
        metadata = dict(signal.metadata or {})
        rows.append(
            {
                "ticker": signal.ticker,
                "source": str(metadata.get("source", "unknown") or "unknown"),
                "signal_error": signal_errors.get(signal.ticker),
                "requested_watchlist_member": signal.ticker in requested_set,
                "effective_watchlist_member": signal.ticker in effective_set,
                "final_rating": signal.rating.value,
                "final_trade_signal": signal.to_dict(),
                "learning_context": dict(metadata.get("learning_context", {}) or {}),
                "native_long_quality": dict(metadata.get("native_long_quality", {}) or {}),
                "learning_prediction": dict(metadata.get("learning_prediction", {}) or {}),
                "adaptive_candidate_context": dict(
                    metadata.get("adaptive_candidate_context", {}) or {}
                ),
                "cross_sectional_selection": dict(
                    metadata.get("cross_sectional_selection", {}) or {}
                ),
                "adaptive_external_override": dict(
                    metadata.get("adaptive_external_override", {}) or {}
                ),
                "adaptive_universe": dict(metadata.get("adaptive_universe", {}) or {}),
            }
        )
    rows.sort(
        key=lambda item: (
            not bool((item.get("adaptive_universe") or {}).get("selected_external")),
            -float(((item.get("adaptive_universe") or {}).get("score") or 0.0)),
            item["ticker"],
        )
    )
    return rows


def write_signal_diagnostics_artifacts(
    *,
    output_dir: Path,
    trade_date: str,
    requested_tickers: list[str],
    effective_tickers: list[str],
    signals: list,
    signal_errors: dict[str, str] | None = None,
    adaptive_universe: dict[str, object] | None = None,
    cross_sectional_selection: dict[str, object] | None = None,
) -> dict[str, str]:
    diagnostics_dir = output_dir / "signal_diagnostics"
    diagnostics_dir.mkdir(parents=True, exist_ok=True)
    json_path = diagnostics_dir / f"{trade_date}.json"
    rows = _build_signal_diagnostic_rows(
        signals=signals,
        requested_tickers=requested_tickers,
        effective_tickers=effective_tickers,
        signal_errors=signal_errors,
    )
    payload = {
        "trade_date": trade_date,
        "requested_tickers": list(requested_tickers or []),
        "effective_tickers": list(effective_tickers or []),
        "adaptive_universe": dict(adaptive_universe or {}),
        "cross_sectional_selection": dict(cross_sectional_selection or {}),
        "signal_count": len(rows),
        "rows": rows,
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return {
        "signal_diagnostics_json": str(json_path),
    }


def _portfolio_target_to_dict(target) -> dict[str, object]:
    return {
        "ticker": target.ticker,
        "target_weight": round(float(target.target_weight), 6),
        "max_position_weight": target.max_position_weight,
        "signal": target.signal.to_dict(),
    }


def _order_intent_to_dict(intent) -> dict[str, object]:
    return {
        "ticker": intent.ticker,
        "side": intent.side.value,
        "target_weight": round(float(intent.target_weight), 6),
        "entry_timing": intent.entry_timing.value,
        "quantity_hint": None if intent.quantity_hint is None else round(float(intent.quantity_hint), 6),
        "max_slippage_bps": intent.max_slippage_bps,
        "signal": intent.signal.to_dict(),
    }


def _allocator_signal_decision_snapshot(
    *,
    allocator,
    signal,
    current_weight: float,
    market_snapshot,
) -> dict[str, object]:
    bounded_weight = min(
        float(
            signal.target_weight_hint
            if signal.target_weight_hint is not None
            else allocator.config.max_position_weight
        ),
        allocator.config.max_position_weight,
    )
    edge_inputs = allocator._extract_edge_inputs(signal)
    directional_probability = edge_inputs["directional_probability"]
    expected_return = edge_inputs["expected_return"]
    rating_weight = float(allocator.config.rating_base_weights.get(signal.rating, 0.0) or 0.0)
    if expected_return is None:
        expected_return = allocator._proxy_expected_return(signal, rating_weight=rating_weight)
    expected_return = max(float(expected_return), -0.05)
    cost_bps = allocator._estimated_cost_bps(signal, market_snapshot)
    turnover_ratio = abs(float(bounded_weight) - float(current_weight)) / max(
        float(max(bounded_weight, current_weight, 0.01)),
        0.01,
    )
    incremental_cost = (cost_bps / 10000.0) * (0.35 + turnover_ratio)
    net_edge = expected_return - incremental_cost
    signal_score = allocator._signal_score(
        signal,
        bounded_weight=bounded_weight,
        current_weight=current_weight,
        market_snapshot=market_snapshot,
    )
    return {
        "bounded_weight": round(float(bounded_weight), 6),
        "directional_probability": round(float(directional_probability), 6),
        "expected_return": round(float(expected_return), 6),
        "estimated_cost_bps": round(float(cost_bps), 6),
        "turnover_ratio": round(float(turnover_ratio), 6),
        "incremental_cost": round(float(incremental_cost), 6),
        "net_edge": round(float(net_edge), 6),
        "signal_score": round(float(signal_score), 6),
        "min_confidence": round(float(allocator.config.min_confidence), 6),
        "min_expected_edge": round(float(allocator.config.min_expected_edge), 6),
    }


def _position_action_tier(
    *,
    signal,
    adjusted_target,
    final_intent,
) -> str:
    signal_payload = (
        None
        if signal is None
        else signal.to_dict()
    )
    adjusted_signal_payload = (
        None
        if adjusted_target is None
        else adjusted_target.signal.to_dict()
    )
    final_intent_payload = (
        None
        if final_intent is None
        else final_intent.signal.to_dict()
    )
    for payload in [final_intent_payload, adjusted_signal_payload, signal_payload]:
        if not payload:
            continue
        metadata = dict(payload.get("metadata", {}) or {})
        hint = str(metadata.get("position_action_hint", "") or "").strip().lower()
        if hint in {"probe", "full"}:
            return hint
    return "no_trade"


def _allocation_diagnostic_rows(
    *,
    signals: list,
    prices: dict[str, float],
    current_weights: dict[str, float],
    allocator,
    market_snapshot,
    preliminary_targets: list,
    adjusted_targets: list,
    final_intents: list,
    forced_exit_intents: list,
    risk_runtime: dict[str, object] | None = None,
) -> list[dict[str, object]]:
    from tradingagents.signals import SignalRating

    risk_runtime = dict(risk_runtime or {})
    preliminary_map = {target.ticker: target for target in list(preliminary_targets or [])}
    adjusted_map = {target.ticker: target for target in list(adjusted_targets or [])}
    intent_map = {intent.ticker: intent for intent in list(final_intents or [])}
    forced_exit_map = {intent.ticker: intent for intent in list(forced_exit_intents or [])}

    universe = sorted(
        {
            *(signal.ticker for signal in list(signals or [])),
            *preliminary_map.keys(),
            *adjusted_map.keys(),
            *intent_map.keys(),
            *current_weights.keys(),
        }
    )
    signal_map = {signal.ticker: signal for signal in list(signals or [])}
    rows: list[dict[str, object]] = []
    buyish_ratings = {SignalRating.BUY, SignalRating.OVERWEIGHT}

    for ticker in universe:
        signal = signal_map.get(ticker)
        preliminary_target = preliminary_map.get(ticker)
        adjusted_target = adjusted_map.get(ticker)
        final_intent = intent_map.get(ticker)
        forced_exit_intent = forced_exit_map.get(ticker)
        current_weight = float(current_weights.get(ticker, 0.0) or 0.0)
        price = prices.get(ticker)
        allocator_snapshot = (
            None
            if signal is None
            else _allocator_signal_decision_snapshot(
                allocator=allocator,
                signal=signal,
                current_weight=current_weight,
                market_snapshot=market_snapshot,
            )
        )
        suppression_reasons: list[str] = []

        if signal is None:
            suppression_reasons.append("missing_signal")
        elif signal.rating in buyish_ratings:
            if signal.confidence < allocator.config.min_confidence:
                suppression_reasons.append("below_allocator_min_confidence")
            elif preliminary_target is None:
                if allocator_snapshot is not None and float(allocator_snapshot["signal_score"]) <= 0:
                    suppression_reasons.append("non_positive_allocator_score")
                else:
                    suppression_reasons.append("buyish_signal_did_not_generate_target")
        elif signal.rating == SignalRating.HOLD:
            suppression_reasons.append("hold_signal")
        elif signal.rating == SignalRating.UNDERWEIGHT:
            suppression_reasons.append("underweight_signal")
        elif signal.rating == SignalRating.SELL:
            suppression_reasons.append("sell_signal")

        if preliminary_target is not None and adjusted_target is None:
            suppression_reasons.append("target_removed_by_risk")
        if preliminary_target is not None and adjusted_target is not None:
            if float(adjusted_target.target_weight) + 1e-12 < float(preliminary_target.target_weight):
                suppression_reasons.append("risk_adjusted_target_reduced")
            elif float(adjusted_target.target_weight) > float(preliminary_target.target_weight) + 1e-12:
                suppression_reasons.append("risk_adjusted_target_increased")

        if forced_exit_intent is not None:
            suppression_reasons.append("forced_exit_intent")

        if final_intent is None:
            if risk_runtime.get("kill_switch_active"):
                suppression_reasons.append("kill_switch_active")
            if price is None or float(price) <= 0:
                suppression_reasons.append("missing_or_non_positive_price")
            elif adjusted_target is not None:
                delta_weight = float(adjusted_target.target_weight) - current_weight
                position_action_hint = str(
                    ((adjusted_target.signal.metadata or {}).get("position_action_hint") or "")
                ).strip().lower()
                rebalance_threshold = float(allocator.config.min_rebalance_weight_delta)
                if position_action_hint == "probe":
                    rebalance_threshold = min(
                        rebalance_threshold,
                        float(allocator.config.probe_min_rebalance_weight_delta),
                    )
                if abs(delta_weight) < rebalance_threshold:
                    suppression_reasons.append("rebalance_delta_below_threshold")
                elif abs(float(adjusted_target.target_weight) - current_weight) <= 1e-12:
                    suppression_reasons.append("target_equals_current_weight")
        else:
            suppression_reasons.append("intent_generated")

        rows.append(
            {
                "ticker": ticker,
                "current_weight": round(current_weight, 6),
                "price": None if price is None else round(float(price), 6),
                "position_action_tier": _position_action_tier(
                    signal=signal,
                    adjusted_target=adjusted_target,
                    final_intent=final_intent,
                ),
                "signal": None if signal is None else signal.to_dict(),
                "allocator_snapshot": allocator_snapshot,
                "pre_risk_target": (
                    None if preliminary_target is None else _portfolio_target_to_dict(preliminary_target)
                ),
                "adjusted_target": (
                    None if adjusted_target is None else _portfolio_target_to_dict(adjusted_target)
                ),
                "final_intent": (
                    None if final_intent is None else _order_intent_to_dict(final_intent)
                ),
                "forced_exit_intent": (
                    None if forced_exit_intent is None else _order_intent_to_dict(forced_exit_intent)
                ),
                "suppression_reasons": list(dict.fromkeys(suppression_reasons)),
            }
        )

    rows.sort(
        key=lambda item: (
            0 if item.get("final_intent") else 1,
            -(float(((item.get("adjusted_target") or {}).get("target_weight") or 0.0))),
            item["ticker"],
        )
    )
    return rows


def write_allocation_diagnostics_artifacts(
    *,
    output_dir: Path,
    trade_date: str,
    signals: list,
    prices: dict[str, float],
    current_weights: dict[str, float],
    allocator,
    market_snapshot,
    preliminary_targets: list,
    adjusted_targets: list,
    final_intents: list,
    forced_exit_intents: list,
    risk_runtime: dict[str, object] | None = None,
) -> dict[str, str]:
    diagnostics_dir = output_dir / "allocation_diagnostics"
    diagnostics_dir.mkdir(parents=True, exist_ok=True)
    json_path = diagnostics_dir / f"{trade_date}.json"
    payload = {
        "trade_date": trade_date,
        "allocator_config": {
            "max_positions": int(allocator.config.max_positions),
            "max_position_weight": float(allocator.config.max_position_weight),
            "total_long_exposure": float(allocator.config.total_long_exposure),
            "min_confidence": float(allocator.config.min_confidence),
            "min_rebalance_weight_delta": float(allocator.config.min_rebalance_weight_delta),
            "probe_min_rebalance_weight_delta": float(
                allocator.config.probe_min_rebalance_weight_delta
            ),
            "min_expected_edge": float(allocator.config.min_expected_edge),
        },
        "risk_runtime": dict(risk_runtime or {}),
        "rows": _allocation_diagnostic_rows(
            signals=signals,
            prices=prices,
            current_weights=current_weights,
            allocator=allocator,
            market_snapshot=market_snapshot,
            preliminary_targets=preliminary_targets,
            adjusted_targets=adjusted_targets,
            final_intents=final_intents,
            forced_exit_intents=forced_exit_intents,
            risk_runtime=risk_runtime,
        ),
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return {
        "allocation_diagnostics_json": str(json_path),
    }


def _prepare_current_date_runtime(
    *,
    base_tickers: list[str],
    pinned_tickers: list[str],
    trade_date: str,
    selected_analysts: list[str],
    fast_mode,
    strategy_profile=None,
    strategy_profile_path: str | Path | None = None,
    adaptive_universe: bool | None = None,
    adaptive_universe_file: str | Path | None = None,
    adaptive_universe_target_size: int | None = None,
    experience_db_path: str | Path | None = None,
    meta_model_path: str | Path | None = None,
) -> CurrentDateRuntimeBundle:
    strategy_runtime = _resolve_strategy_runtime(
        tickers=base_tickers,
        selected_analysts=selected_analysts,
        fast_mode=fast_mode,
        strategy_profile=strategy_profile,
        strategy_profile_path=strategy_profile_path,
    )
    effective_adaptive_universe = (
        strategy_runtime["adaptive_universe"]
        if adaptive_universe is None
        else _resolve_adaptive_universe_enabled(adaptive_universe)
    )
    effective_adaptive_universe_target_size = (
        strategy_runtime["adaptive_universe_target_size"]
        if adaptive_universe_target_size is None
        else int(adaptive_universe_target_size)
    )
    effective_adaptive_universe_file = (
        strategy_runtime["adaptive_universe_file"]
        if adaptive_universe_file is None
        else str(adaptive_universe_file)
    )
    learning_provider = _make_learning_historical_provider()
    effective_tickers, adaptive_universe_summary = _adaptive_watchlist_for_trade_date(
        base_tickers=base_tickers,
        pinned_tickers=pinned_tickers,
        trade_date=trade_date,
        provider=learning_provider,
        enabled=effective_adaptive_universe,
        universe_file=effective_adaptive_universe_file or None,
        target_size=effective_adaptive_universe_target_size,
    )
    strategy_runtime = _resolve_strategy_runtime(
        tickers=effective_tickers,
        selected_analysts=selected_analysts,
        fast_mode=fast_mode,
        strategy_profile=strategy_runtime["profile"],
        strategy_profile_path=strategy_runtime["profile_path"],
    )
    learning_control_state = _build_learning_control_state(
        provider=learning_provider,
        trade_date=trade_date,
        experience_db_path=experience_db_path,
        meta_model_path=meta_model_path,
    )
    return CurrentDateRuntimeBundle(
        strategy_runtime=strategy_runtime,
        effective_tickers=effective_tickers,
        adaptive_universe_summary=adaptive_universe_summary,
        learning_provider=learning_provider,
        learning_control_state=learning_control_state,
    )


def _build_current_date_hybrid_signal_provider(
    *,
    tickers: list[str],
    trade_date: str,
    strategy_runtime: dict[str, object],
    adaptive_universe_summary: dict[str, object],
    per_ticker_timeout_seconds: int,
    signal_max_concurrency: int | None = None,
):
    from tradingagents.dataflows import HistoricalDataProvider
    from tradingagents.signals import HybridWatchlistSignalProvider, WatchlistGraphSignalProvider
    from tradingagents.signals.fallback import RuleBasedSignalProvider

    return HybridWatchlistSignalProvider(
        primary_provider=WatchlistGraphSignalProvider(
            graph_factory=make_graph_factory(
                historical_mode=False,
                fast_mode=strategy_runtime["fast_mode"],
                selected_analysts=strategy_runtime["selected_analysts"],
                config_overrides=_live_shadow_current_date_graph_overrides(trade_date),
            ),
            tickers=tickers,
            continue_on_error=True,
            per_ticker_timeout_seconds=per_ticker_timeout_seconds,
            max_concurrency=signal_max_concurrency,
            snapshot_prefetch_analysts=strategy_runtime["selected_analysts"],
            ticker_state_overrides_provider=_adaptive_candidate_state_overrides_provider(
                adaptive_universe_summary
            ),
        ),
        fallback_provider=RuleBasedSignalProvider(
            historical_provider_factory=lambda: HistoricalDataProvider(
                config=build_runtime_graph_config(
                    historical_mode=True,
                    fast_mode=True,
                    require_api_key=False,
                )
            )
        ),
    )


def _enrich_signals_and_build_diagnostics(
    *,
    batch,
    channel: str,
    trade_date: str,
    output_dir: Path,
    requested_tickers: list[str],
    effective_tickers: list[str],
    strategy_runtime: dict[str, object],
    learning_provider,
    learning_control_state: dict[str, object],
    adaptive_universe_summary: dict[str, object],
    allocator_config,
    allocator_config_factory=None,
    signal_mode: str | None = None,
    kill_switch_state: dict[str, object] | None = None,
    additional_signal_runtime_fields: dict[str, object] | None = None,
    enable_learning_overlay: bool = True,
) -> SignalEnrichmentBundle:
    bundle = _platform_build_signal_enrichment_bundle(
        batch=batch,
        channel=channel,
        trade_date=trade_date,
        output_dir=output_dir,
        requested_tickers=requested_tickers,
        effective_tickers=effective_tickers,
        strategy_runtime=strategy_runtime,
        learning_provider=learning_provider,
        learning_control_state=learning_control_state,
        adaptive_universe_summary=adaptive_universe_summary,
        allocator_config=allocator_config,
        apply_learning_overlay=_apply_learning_overlay,
        attach_learning_runtime_context=_attach_learning_runtime_context,
        apply_runtime_learning_suppressor_controls=_apply_runtime_learning_suppressor_controls,
        apply_global_no_action_signals=_apply_global_no_action_signals,
        apply_learning_portfolio_constraints_to_signals=_apply_learning_portfolio_constraints_to_signals,
        annotate_signals_with_adaptive_universe=_annotate_signals_with_adaptive_universe,
        apply_native_long_quality_tier_veto=_apply_native_long_quality_tier_veto,
        apply_native_long_quality_veto=_apply_native_long_quality_veto,
        apply_adaptive_external_signal_adjustments=_apply_adaptive_external_signal_adjustments,
        cross_sectional_long_selection_from_signals=_cross_sectional_long_selection_from_signals,
        attach_signal_ids=_attach_signal_ids,
        extract_execution_profiles=extract_execution_profiles,
        native_long_quality_summary_from_signals=_native_long_quality_summary_from_signals,
        summarize_execution_profiles=summarize_execution_profiles,
        write_signal_diagnostics_artifacts=write_signal_diagnostics_artifacts,
        allocator_config_factory=allocator_config_factory,
        signal_mode=signal_mode,
        kill_switch_state=kill_switch_state,
        additional_signal_runtime_fields=additional_signal_runtime_fields,
        enable_learning_overlay=enable_learning_overlay,
    )
    quota_signals, quota_summary = _apply_bear_buyish_density_quota(
        bundle.effective_signals,
        allocator_config=bundle.allocator_config,
    )
    bundle.effective_signals = quota_signals
    bundle.signal_sources = {
        signal.ticker: signal.metadata.get("source", "unknown")
        for signal in quota_signals
    }
    bundle.signal_runtime["bear_buyish_density_quota"] = quota_summary
    bundle.signal_runtime["native_long_quality"] = _native_long_quality_summary_from_signals(
        quota_signals
    )
    signal_diagnostics_artifact_paths = write_signal_diagnostics_artifacts(
        output_dir=output_dir,
        trade_date=trade_date,
        requested_tickers=requested_tickers,
        effective_tickers=effective_tickers,
        signals=quota_signals,
        signal_errors=bundle.signal_errors,
        adaptive_universe=adaptive_universe_summary,
        cross_sectional_selection=bundle.cross_sectional_selection,
    )
    bundle.signal_diagnostics_artifact_paths = signal_diagnostics_artifact_paths
    bundle.signal_runtime["signal_diagnostics_artifact_paths"] = signal_diagnostics_artifact_paths
    return bundle


def _prepare_allocation_plan(
    *,
    base_tickers: list[str],
    effective_signals: list[object],
    trade_date: str,
    learning_provider,
    account,
    allocator,
    quote_provider,
    quote_seed: dict[str, dict] | None = None,
    current_weights_provider=None,
) -> AllocationPlanBundle:
    return _platform_build_allocation_plan(
        base_tickers=base_tickers,
        effective_signals=effective_signals,
        trade_date=trade_date,
        learning_provider=learning_provider,
        account=account,
        allocator=allocator,
        allocation_tickers_fn=_allocation_tickers,
        build_allocator_market_snapshot=_build_allocator_market_snapshot,
        quote_provider=quote_provider,
        quote_seed=quote_seed,
        current_weights_provider=current_weights_provider,
    )


def _apply_risk_plan_and_write_allocation_diagnostics(
    *,
    trade_date: str,
    output_dir: Path,
    effective_signals: list[object],
    account,
    allocator,
    allocation_plan: AllocationPlanBundle,
    learning_control_state: dict[str, object],
    nav_history: list[float] | None = None,
    kill_switch_state: dict[str, object] | None = None,
    include_runtime_suppressor_summary: bool = True,
) -> RiskPlanBundle:
    from tradingagents.risk import DeterministicRiskEngine

    return _platform_build_risk_plan(
        trade_date=trade_date,
        output_dir=output_dir,
        effective_signals=effective_signals,
        account=account,
        allocator=allocator,
        allocation_plan=allocation_plan,
        learning_control_state=learning_control_state,
        build_signal_sector_map=_build_signal_sector_map,
        risk_engine_factory=DeterministicRiskEngine,
        write_allocation_diagnostics_artifacts=write_allocation_diagnostics_artifacts,
        nav_history=nav_history,
        kill_switch_state=kill_switch_state,
        include_runtime_suppressor_summary=include_runtime_suppressor_summary,
    )


def _build_current_date_signal_plan(
    *,
    batch,
    channel: str,
    trade_date: str,
    output_dir: Path,
    requested_tickers: list[str],
    effective_tickers: list[str],
    strategy_runtime: dict[str, object],
    learning_provider,
    learning_control_state: dict[str, object],
    adaptive_universe_summary: dict[str, object],
    account,
    allocator,
    market_data_feed,
    signal_mode: str | None = None,
    quote_seed: dict[str, dict] | None = None,
    current_weights_provider=None,
    kill_switch_state: dict[str, object] | None = None,
) -> CurrentDateSignalPlanBundle:
    from tradingagents.portfolio import DeterministicAllocator

    signal_bundle = _enrich_signals_and_build_diagnostics(
        batch=batch,
        channel=channel,
        trade_date=trade_date,
        output_dir=output_dir,
        requested_tickers=requested_tickers,
        effective_tickers=effective_tickers,
        strategy_runtime=strategy_runtime,
        learning_provider=learning_provider,
        learning_control_state=learning_control_state,
        adaptive_universe_summary=adaptive_universe_summary,
        allocator_config=strategy_runtime["allocator_config"],
        allocator_config_factory=lambda state: _apply_learning_risk_controls(
            strategy_runtime["allocator_config"],
            state,
        ),
        signal_mode=signal_mode,
        kill_switch_state=kill_switch_state,
    )
    allocator = DeterministicAllocator(signal_bundle.allocator_config)
    allocation_bundle = _prepare_allocation_plan(
        base_tickers=effective_tickers,
        effective_signals=signal_bundle.effective_signals,
        trade_date=trade_date,
        learning_provider=learning_provider,
        account=account,
        allocator=allocator,
        quote_provider=lambda symbols: market_data_feed.get_quotes(symbols),
        quote_seed=quote_seed,
        current_weights_provider=current_weights_provider,
    )
    risk_bundle = _apply_risk_plan_and_write_allocation_diagnostics(
        trade_date=trade_date,
        output_dir=output_dir,
        effective_signals=signal_bundle.effective_signals,
        account=account,
        allocator=allocator,
        allocation_plan=allocation_bundle,
        learning_control_state=signal_bundle.learning_control_state,
        nav_history=[],
        kill_switch_state=kill_switch_state,
    )
    signal_bundle.signal_runtime["allocation_diagnostics_artifact_paths"] = (
        risk_bundle.allocation_diagnostics_artifact_paths
    )
    return CurrentDateSignalPlanBundle(
        effective_signals=signal_bundle.effective_signals,
        learning_runtime=signal_bundle.learning_runtime,
        learning_control_state=signal_bundle.learning_control_state,
        signal_errors=signal_bundle.signal_errors,
        signal_sources=signal_bundle.signal_sources,
        signal_runtime=signal_bundle.signal_runtime,
        signal_diagnostics_artifact_paths=signal_bundle.signal_diagnostics_artifact_paths,
        allocation_diagnostics_artifact_paths=risk_bundle.allocation_diagnostics_artifact_paths,
        cross_sectional_selection=signal_bundle.cross_sectional_selection,
        adaptive_external_override_summary=signal_bundle.adaptive_external_override_summary,
        risk_runtime=risk_bundle.risk_runtime,
        allocation_tickers=allocation_bundle.allocation_tickers,
        quotes=allocation_bundle.quotes,
        decision_prices=allocation_bundle.decision_prices,
        final_intents=risk_bundle.final_intents,
    )


def _execute_live_smoke_flow(
    *,
    trade_date: str,
    output_dir: Path,
    final_intents: list[object],
    auto_approve: bool,
    submit_approved: bool,
    use_real_orders: bool,
    paper: bool,
    broker_base_url: str | None,
    checklist,
    approval_queue,
    readiness_gate: dict[str, object],
    broker,
    market_data_feed,
    signal_provider,
    learning_provider,
    effective_signals: list[object],
    signal_sources: dict[str, str],
    signal_errors: dict[str, str],
    execution_profiles_by_ticker: dict[str, dict],
    cross_sectional_selection: dict[str, object],
    adaptive_universe_summary: dict[str, object],
    learning_runtime: dict[str, object],
    learning_control_state: dict[str, object],
    kill_switch_state: dict[str, object],
    live_mode_override: dict[str, object],
    broker_snapshot: dict[str, object],
    broker_positions: list[dict],
    account,
    projected_account,
    signal_runtime: dict[str, object],
    risk_runtime: dict[str, object],
) -> LiveExecutionBundle:
    from tradingagents.live import (
        AlpacaLiveOrderExecutionAdapter,
        ApprovalGatedLiveOrderService,
        LiveOrderResult,
        NoOpLiveOrderExecutionAdapter,
    )

    return _platform_execute_live_smoke_flow(
        trade_date=trade_date,
        output_dir=output_dir,
        final_intents=final_intents,
        auto_approve=auto_approve,
        submit_approved=submit_approved,
        use_real_orders=use_real_orders,
        paper=paper,
        broker_base_url=broker_base_url,
        checklist=checklist,
        approval_queue=approval_queue,
        readiness_gate=readiness_gate,
        broker=broker,
        market_data_feed=market_data_feed,
        signal_provider=signal_provider,
        learning_provider=learning_provider,
        effective_signals=effective_signals,
        signal_sources=signal_sources,
        signal_errors=signal_errors,
        execution_profiles_by_ticker=execution_profiles_by_ticker,
        cross_sectional_selection=cross_sectional_selection,
        adaptive_universe_summary=adaptive_universe_summary,
        learning_runtime=learning_runtime,
        learning_control_state=learning_control_state,
        kill_switch_state=kill_switch_state,
        live_mode_override=live_mode_override,
        broker_snapshot=broker_snapshot,
        broker_positions=broker_positions,
        account=account,
        projected_account=projected_account,
        signal_runtime=signal_runtime,
        risk_runtime=risk_runtime,
        live_order_execution_adapter_factory=AlpacaLiveOrderExecutionAdapter,
        approval_gated_order_service_factory=ApprovalGatedLiveOrderService,
        live_order_result_factory=LiveOrderResult,
        noop_order_execution_adapter_factory=NoOpLiveOrderExecutionAdapter,
        build_live_gateway_registry=_platform_build_live_gateway_registry,
        build_watchlist_summary=build_watchlist_summary,
        build_reconciliation_summary=build_reconciliation_summary,
        write_watchlist_summary_artifacts=write_watchlist_summary_artifacts,
        write_reconciliation_artifacts=write_reconciliation_artifacts,
        write_live_operator_artifacts=write_live_operator_artifacts,
    )


def _build_paper_batch_summary(
    *,
    aggregation: PaperBatchAggregationState,
    trade_dates: list[str],
    output_dir: Path,
    snapshot_store,
    historical_provider,
    strategy_runtime: dict[str, object],
    historical_graph_fast_mode,
    effective_selected_analysts: list[str],
    enable_learning: bool,
    refresh_learning_after_run: bool,
) -> tuple[dict[str, object], dict[str, object]]:
    return _platform_build_paper_batch_summary(
        aggregation=aggregation,
        trade_dates=trade_dates,
        output_dir=output_dir,
        snapshot_store=snapshot_store,
        historical_provider=historical_provider,
        strategy_runtime=strategy_runtime,
        historical_graph_fast_mode=historical_graph_fast_mode,
        effective_selected_analysts=effective_selected_analysts,
        enable_learning=enable_learning,
        refresh_learning_after_run=refresh_learning_after_run,
        graph_mode_label=_graph_mode_label,
        refresh_learning_state=_refresh_learning_state,
        build_learning_status=build_learning_status,
        write_learning_snapshot_artifacts=write_learning_snapshot_artifacts,
        summarize_beta_hedge_runtime=summarize_beta_hedge_runtime,
        summarize_turnover_summary=summarize_turnover_summary,
        summarize_cost_stress_summary=summarize_cost_stress_summary,
        summarize_trade_activity=summarize_trade_activity,
        build_batch_accounting_summary=_build_batch_accounting_summary,
        summarize_signal_sources=summarize_signal_sources,
        summarize_count_maps=summarize_count_maps,
        summarize_prefetch_summaries=summarize_prefetch_summaries,
        summarize_cross_sectional_selection=summarize_cross_sectional_selection,
        summarize_adaptive_universe=summarize_adaptive_universe,
        summarize_native_long_quality=summarize_native_long_quality,
        summarize_execution_profiles=summarize_execution_profiles,
        aggregate_learning_runtime_summary=_aggregate_learning_runtime_summary,
    )


def _build_learning_bootstrap_summary(
    *,
    aggregation: LearningBootstrapAggregationState,
    trade_dates: list[str],
    output_dir: Path,
    strategy_runtime: dict[str, object],
    effective_selected_analysts: list[str],
    historical_provider,
    pipeline_summary: dict[str, object],
    minimum_sample_count: int,
    horizon_days: list[int],
    use_existing_model_overlay: bool,
    experience_db_path: str | Path | None = None,
    meta_model_path: str | Path | None = None,
) -> tuple[dict[str, object], dict[str, object]]:
    return _platform_build_learning_bootstrap_summary(
        aggregation=aggregation,
        trade_dates=trade_dates,
        output_dir=output_dir,
        strategy_runtime=strategy_runtime,
        effective_selected_analysts=effective_selected_analysts,
        historical_provider=historical_provider,
        pipeline_summary=pipeline_summary,
        minimum_sample_count=minimum_sample_count,
        horizon_days=horizon_days,
        use_existing_model_overlay=use_existing_model_overlay,
        refresh_learning_state=_refresh_learning_state,
        build_learning_status=build_learning_status,
        write_learning_snapshot_artifacts=write_learning_snapshot_artifacts,
        summarize_signal_sources=summarize_signal_sources,
        experience_db_path=experience_db_path,
        meta_model_path=meta_model_path,
    )


def run_paper_once(
    *,
    tickers: list[str],
    trade_date: str,
    starting_cash: float,
    output_dir: Path,
    selected_analysts: list[str],
    fast_mode: bool,
    per_ticker_timeout_seconds: int,
    signal_max_concurrency: int | None = None,
    allow_rerun: bool = False,
    strategy_profile=None,
    strategy_profile_path: str | Path | None = None,
    enable_learning: bool = True,
    adaptive_universe: bool | None = None,
    adaptive_universe_file: str | Path | None = None,
    adaptive_universe_target_size: int | None = None,
    _runtime_bundle: PaperRuntimeBundle | None = None,
    _prefetched_signal_batch: object | None = None,
) -> dict:
    from tradingagents.dataflows import HistoricalDataProvider
    from tradingagents.signals import HybridWatchlistSignalProvider, WatchlistGraphSignalProvider
    from tradingagents.signals.fallback import RuleBasedSignalProvider
    from tradingagents.portfolio import AccountState, DeterministicAllocator
    from tradingagents.sim import (
        BrokerConfig,
        MemoryNotifier,
        PaperTradingConfig,
        PaperTradingService,
        RunStateStore,
        SimulatedBroker,
        TradingSimulationRunner,
    )
    from tradingagents.storage import SnapshotStore
    from tradingagents.live import AlpacaLiveMarketDataFeed, YFinanceLiveMarketDataFeed

    mode_spec = get_runtime_mode_spec("paper")
    lifecycle = StrategyLifecycleRecorder(mode=mode_spec.name, trade_date=trade_date)
    gateway_registry = GatewayCapabilityRegistry()
    output_dir.mkdir(parents=True, exist_ok=True)
    notifier = MemoryNotifier()
    snapshot_store = None
    state_store = None
    signal_errors: dict[str, str] = {}
    signal_sources: dict[str, str] = {}
    signal_runtime: dict[str, object] = {}
    risk_runtime: dict[str, object] = {}
    learning_runtime: dict[str, object] = {}
    signal_diagnostics_artifact_paths: dict[str, str] = {}
    allocation_diagnostics_artifact_paths: dict[str, str] = {}
    adaptive_external_override_summary: dict[str, object] = {}
    learning_control_state: dict[str, object] = {}
    strategy_runtime: dict[str, object] | None = None
    strategy_profile_payload: dict[str, object] | None = None
    historical_provider = None
    feed = None
    provider = None
    learning_provider = None
    effective_selected_analysts = list(selected_analysts)
    adaptive_universe_summary: dict[str, object] = {}
    use_historical_prices = is_historical_trade_date(trade_date)
    requested_tickers = list(
        dict.fromkeys([str(ticker).strip().upper() for ticker in tickers if str(ticker).strip()])
    )
    effective_tickers = list(requested_tickers)

    try:
        with lifecycle.stage(
            "initialize",
            requested_ticker_count=len(requested_tickers),
            starting_cash=starting_cash,
        ) as stage_metadata:
            snapshot_store = (
                _runtime_bundle.snapshot_store
                if _runtime_bundle is not None
                else SnapshotStore(str(output_dir / "paper_snapshots.db"))
            )
            state_store = (
                _runtime_bundle.state_store
                if _runtime_bundle is not None
                else RunStateStore(str(output_dir / "paper_state.json"))
            )
            stage_metadata["use_historical_prices"] = use_historical_prices
            stage_metadata["runtime_bundle_reused"] = _runtime_bundle is not None
            if _runtime_bundle is not None:
                historical_provider = _runtime_bundle.historical_provider
                feed = _runtime_bundle.feed
                provider = _runtime_bundle.signal_provider
            elif use_historical_prices:
                historical_provider = HistoricalDataProvider(
                    config=build_runtime_graph_config(
                        historical_mode=True,
                        fast_mode=True,
                        require_api_key=False,
                    )
                )
                feed = None
            else:
                try:
                    feed = AlpacaLiveMarketDataFeed()
                    stage_metadata["market_data_fallback"] = False
                except Exception:
                    feed = YFinanceLiveMarketDataFeed()
                    stage_metadata["market_data_fallback"] = True
                historical_provider = None

        with lifecycle.stage(
            "before_market",
            strategy_profile_path=None if strategy_profile_path is None else str(strategy_profile_path),
        ) as stage_metadata:
            account_restore_date = previous_calendar_date(trade_date)
            account = snapshot_store.load_latest_account_state(before_or_on=account_restore_date)
            if account is None:
                account = AccountState(cash=starting_cash)
                stage_metadata["restored_account"] = False
            else:
                stage_metadata["restored_account"] = True
                stage_metadata["restored_position_count"] = len(account.positions)

            strategy_runtime = _resolve_strategy_runtime(
                tickers=requested_tickers,
                selected_analysts=selected_analysts,
                fast_mode=fast_mode,
                strategy_profile=strategy_profile,
                strategy_profile_path=strategy_profile_path,
            )
            effective_adaptive_universe = (
                strategy_runtime["adaptive_universe"]
                if adaptive_universe is None
                else _resolve_adaptive_universe_enabled(adaptive_universe)
            )
            effective_adaptive_universe_target_size = (
                strategy_runtime["adaptive_universe_target_size"]
                if adaptive_universe_target_size is None
                else int(adaptive_universe_target_size)
            )
            effective_adaptive_universe_file = (
                strategy_runtime["adaptive_universe_file"]
                if adaptive_universe_file is None
                else str(adaptive_universe_file)
            )
            learning_provider = historical_provider or _make_learning_historical_provider()
            effective_tickers, adaptive_universe_summary = _adaptive_watchlist_for_trade_date(
                base_tickers=requested_tickers,
                pinned_tickers=[*requested_tickers, *(account.positions.keys() or [])],
                trade_date=trade_date,
                provider=learning_provider,
                enabled=effective_adaptive_universe,
                universe_file=effective_adaptive_universe_file or None,
                target_size=effective_adaptive_universe_target_size,
            )
            if adaptive_universe_summary.get("enabled"):
                provider = None
            strategy_runtime = _resolve_strategy_runtime(
                tickers=effective_tickers,
                selected_analysts=selected_analysts,
                fast_mode=fast_mode,
                strategy_profile=strategy_runtime["profile"],
                strategy_profile_path=strategy_runtime["profile_path"],
            )
            effective_selected_analysts = strategy_runtime["selected_analysts"]
            effective_fast_mode = strategy_runtime["fast_mode"]
            effective_primary_graph_fast_mode = (
                _historical_primary_fast_mode(effective_fast_mode)
                if use_historical_prices
                else effective_fast_mode
            )
            effective_primary_timeout_seconds = (
                _historical_primary_timeout_seconds(per_ticker_timeout_seconds)
                if use_historical_prices
                else per_ticker_timeout_seconds
            )
            strategy_profile_payload = (
                None
                if strategy_runtime["profile"] is None
                else strategy_runtime["profile"].to_dict()
            )
            learning_control_state = _build_learning_control_state(
                provider=learning_provider,
                trade_date=trade_date,
            )
            runner = TradingSimulationRunner(
                account,
                allocator=DeterministicAllocator(
                    _apply_learning_risk_controls(
                        strategy_runtime["allocator_config"],
                        learning_control_state,
                    )
                ),
                broker=SimulatedBroker(BrokerConfig(default_slippage_bps=10, fee_per_order=0.0)),
                snapshot_store=snapshot_store,
            )
            service = PaperTradingService(
                PaperTradingConfig(
                    name="paper-once",
                    tickers=effective_tickers,
                    starting_cash=starting_cash,
                ),
                runner=runner,
                reports_dir=str(output_dir / "reports"),
                state_store=state_store,
                notifier=notifier,
            )
            if provider is None:
                graph_historical_mode = bool(use_historical_prices)
                provider = HybridWatchlistSignalProvider(
                    primary_provider=WatchlistGraphSignalProvider(
                        graph_factory=make_graph_factory(
                            historical_mode=graph_historical_mode,
                            fast_mode=effective_primary_graph_fast_mode,
                            selected_analysts=effective_selected_analysts,
                            config_overrides=(
                                None
                                if graph_historical_mode
                                else _live_shadow_current_date_graph_overrides(trade_date)
                            ),
                        ),
                        tickers=effective_tickers,
                        continue_on_error=True,
                        per_ticker_timeout_seconds=effective_primary_timeout_seconds,
                        max_concurrency=signal_max_concurrency,
                        snapshot_prefetch_analysts=effective_selected_analysts,
                        ticker_state_overrides_provider=_adaptive_candidate_state_overrides_provider(
                            adaptive_universe_summary
                        ),
                    ),
                    fallback_provider=RuleBasedSignalProvider(
                        historical_provider_factory=lambda: HistoricalDataProvider(
                            config=build_runtime_graph_config(
                                historical_mode=True,
                                fast_mode=True,
                                require_api_key=False,
                            )
                        )
                    ),
                )

            gateway_registry = _platform_build_paper_gateway_registry(
                use_historical_prices=use_historical_prices,
                market_data_component=historical_provider if use_historical_prices else feed,
                signal_provider=provider,
                learning_provider=learning_provider,
            )
            stage_metadata["effective_ticker_count"] = len(effective_tickers)
            stage_metadata["adaptive_universe_enabled"] = bool(adaptive_universe_summary.get("enabled"))
            stage_metadata["selected_analyst_count"] = len(effective_selected_analysts)
            stage_metadata["graph_execution_mode"] = strategy_runtime["graph_mode"]

        quote_cache: dict[str, dict] = {}

        def _quotes_for(_trade_date: str, quote_tickers: list[str]):
            if use_historical_prices:
                return {
                    ticker: {"price": float(historical_provider.get_latest_bar_on_or_before(ticker, trade_date)["close"])}
                    for ticker in quote_tickers
                }
            missing = [ticker for ticker in quote_tickers if ticker not in quote_cache]
            if missing:
                quote_cache.update(feed.get_quotes(missing))
            return quote_cache

        def _execution_quotes_for(_trade_date: str, quote_tickers: list[str]):
            if use_historical_prices:
                return {
                    ticker: {
                        "open": float(historical_provider.get_next_bar_after(ticker, trade_date)["open"]),
                        "close": float(historical_provider.get_next_bar_after(ticker, trade_date)["close"]),
                        "price": float(historical_provider.get_next_bar_after(ticker, trade_date)["close"]),
                    }
                    for ticker in quote_tickers
                }
            return feed.get_quotes(quote_tickers)

        with lifecycle.stage(
            "generate_signals",
            signal_max_concurrency=signal_max_concurrency,
            per_ticker_timeout_seconds=per_ticker_timeout_seconds,
        ) as stage_metadata:
            batch = (
                provider.signals_for_date(trade_date)
                if adaptive_universe_summary.get("enabled")
                else (_prefetched_signal_batch or provider.signals_for_date(trade_date))
            )
            stage_metadata["signal_count"] = len(getattr(batch, "signals", []) or [])
            stage_metadata["prefetched_batch_used"] = _prefetched_signal_batch is not None
            stage_metadata["error_count"] = len(getattr(batch, "errors", {}) or {})

        with lifecycle.stage(
            "post_signal_enrichment",
            enable_learning=enable_learning,
        ) as stage_metadata:
            signal_bundle = _enrich_signals_and_build_diagnostics(
                batch=batch,
                channel="paper",
                trade_date=trade_date,
                output_dir=output_dir,
                requested_tickers=requested_tickers,
                effective_tickers=effective_tickers,
                strategy_runtime=strategy_runtime,
                learning_provider=learning_provider,
                learning_control_state=learning_control_state,
                adaptive_universe_summary=adaptive_universe_summary,
                allocator_config=strategy_runtime["allocator_config"],
                allocator_config_factory=lambda state: _apply_learning_risk_controls(
                    strategy_runtime["allocator_config"],
                    state,
                ),
                additional_signal_runtime_fields={
                    "graph_execution_mode": _graph_mode_label(effective_primary_graph_fast_mode),
                    "signal_batch_prefetched": _prefetched_signal_batch is not None,
                },
                enable_learning_overlay=enable_learning,
            )
            runner.allocator = DeterministicAllocator(signal_bundle.allocator_config)
            effective_signals = signal_bundle.effective_signals
            learning_runtime = signal_bundle.learning_runtime
            learning_control_state = signal_bundle.learning_control_state
            signal_errors = signal_bundle.signal_errors
            signal_sources = signal_bundle.signal_sources
            signal_runtime = signal_bundle.signal_runtime
            signal_runtime["learning_control_state"] = learning_control_state
            signal_diagnostics_artifact_paths = signal_bundle.signal_diagnostics_artifact_paths
            cross_sectional_selection = signal_bundle.cross_sectional_selection
            adaptive_external_override_summary = signal_bundle.adaptive_external_override_summary
            stage_metadata["effective_signal_count"] = len(effective_signals)
            stage_metadata["adaptive_override_count"] = int(
                adaptive_external_override_summary.get("applied_count", 0) or 0
            )

        with lifecycle.stage(
            "allocate",
        ) as stage_metadata:
            allocation_bundle = _prepare_allocation_plan(
                base_tickers=effective_tickers,
                effective_signals=effective_signals,
                trade_date=trade_date,
                learning_provider=learning_provider,
                account=account,
                allocator=runner.allocator,
                quote_provider=lambda symbols: _quotes_for(trade_date, symbols),
                current_weights_provider=lambda prices: runner._current_weights(prices),
            )
            stage_metadata["allocation_ticker_count"] = len(allocation_bundle.allocation_tickers)
            stage_metadata["decision_price_count"] = len(allocation_bundle.decision_prices)
            stage_metadata["preliminary_target_count"] = len(allocation_bundle.preliminary_targets)

        with lifecycle.stage("risk_check") as stage_metadata:
            nav_history = [
                item["nav"] for item in snapshot_store.load_equity_curve() if item.get("nav") is not None
            ]
            risk_bundle = _apply_risk_plan_and_write_allocation_diagnostics(
                trade_date=trade_date,
                output_dir=output_dir,
                effective_signals=effective_signals,
                account=account,
                allocator=runner.allocator,
                allocation_plan=allocation_bundle,
                learning_control_state=learning_control_state,
                nav_history=nav_history,
                include_runtime_suppressor_summary=False,
            )
            risk_runtime = dict(risk_bundle.risk_runtime)
            allocation_diagnostics_artifact_paths = (
                risk_bundle.allocation_diagnostics_artifact_paths
            )
            signal_runtime["allocation_diagnostics_artifact_paths"] = allocation_diagnostics_artifact_paths
            decision_prices = allocation_bundle.decision_prices
            adjusted_targets = risk_bundle.adjusted_targets
            final_intents = risk_bundle.final_intents
            stage_metadata["final_intent_count"] = len(final_intents)
            stage_metadata["forced_exit_count"] = int(
                risk_runtime.get("forced_exit_count", 0) or 0
            )

        with lifecycle.stage("execute", allow_rerun=allow_rerun) as stage_metadata:
            result = service.run_day(
                trade_date,
                signal_provider=lambda _date: effective_signals,
                decision_price_provider=lambda _date: decision_prices,
                execution_price_provider=lambda _date: {
                    ticker: {
                        "open": data["open"] if data.get("open") is not None else data["price"],
                        "close": data["price"],
                    }
                    for ticker, data in _execution_quotes_for(
                        _date,
                        allocation_bundle.allocation_tickers,
                    ).items()
                },
                allow_rerun=allow_rerun,
                timestamp_provider=lambda _date: f"{trade_date}T16:00:00Z",
                precomputed_targets=adjusted_targets,
                precomputed_intents=final_intents,
                benchmark_return=(
                    _daily_benchmark_return(
                        historical_provider,
                        trade_date=trade_date,
                    )
                    if historical_provider is not None
                    else None
                ),
            )
            stage_metadata["execution_count"] = int(getattr(result, "execution_count", 0) or 0)
            stage_metadata["intent_count"] = int(getattr(result, "intent_count", 0) or 0)

        lifecycle.mark_skipped(
            "after_market",
            reason="paper_once_has_no_separate_after_market_phase",
        )
        if _runtime_bundle is None and enable_learning:
            with lifecycle.stage("label_and_learn") as stage_metadata:
                learning_runtime["refresh"] = _refresh_learning_state(provider=learning_provider)
                stage_metadata["refresh_status"] = (
                    (learning_runtime.get("refresh") or {}).get("status")
                )
        else:
            lifecycle.mark_skipped(
                "label_and_learn",
                reason="shared_runtime_bundle" if _runtime_bundle is not None else "enable_learning_false",
            )

        return {
            "status": "ok",
            "trade_date": trade_date,
            "result": result,
            "requested_tickers": requested_tickers,
            "effective_tickers": effective_tickers,
            "signal_errors": signal_errors,
            "signal_sources": signal_sources,
            "signal_runtime": signal_runtime,
            "signal_diagnostics_artifact_paths": signal_diagnostics_artifact_paths,
            "allocation_diagnostics_artifact_paths": allocation_diagnostics_artifact_paths,
            "risk_runtime": risk_runtime,
            "strategy_profile": strategy_profile_payload,
            "strategy_profile_path": strategy_runtime["profile_path"],
            "graph_mode": strategy_runtime["graph_mode"],
            "effective_selected_analysts": effective_selected_analysts,
            "learning_runtime": learning_runtime,
            "learning_control_state": learning_control_state,
            "runtime_contract": _platform_build_runtime_contract_payload(
                mode_spec=mode_spec,
                gateway_registry=gateway_registry,
                lifecycle=lifecycle,
            ),
            "runtime_error": None,
            "notifier_messages": notifier.messages,
            "output_dir": str(output_dir),
        }
    except Exception as exc:
        notifier.error(str(exc))
        return {
            "status": "error",
            "trade_date": trade_date,
            "result": None,
            "requested_tickers": requested_tickers,
            "effective_tickers": requested_tickers,
            "signal_errors": signal_errors,
            "signal_sources": signal_sources,
            "signal_runtime": signal_runtime,
            "signal_diagnostics_artifact_paths": signal_diagnostics_artifact_paths,
            "allocation_diagnostics_artifact_paths": allocation_diagnostics_artifact_paths,
            "risk_runtime": risk_runtime,
            "strategy_profile": strategy_profile_payload,
            "strategy_profile_path": (
                (
                    None
                    if strategy_runtime is None
                    else strategy_runtime.get("profile_path")
                )
                or (None if strategy_profile_path is None else str(_resolve_repo_path(strategy_profile_path)))
            ),
            "graph_mode": (
                strategy_runtime["graph_mode"]
                if strategy_runtime is not None
                else _graph_mode_label(fast_mode)
            ),
            "effective_selected_analysts": effective_selected_analysts,
            "learning_runtime": learning_runtime,
            "learning_control_state": learning_control_state,
            "runtime_contract": _platform_build_runtime_contract_payload(
                mode_spec=mode_spec,
                gateway_registry=gateway_registry,
                lifecycle=lifecycle,
            ),
            "runtime_error": str(exc),
            "notifier_messages": notifier.messages,
            "output_dir": str(output_dir),
        }


def run_paper_batch(
    *,
    tickers: list[str],
    start_date: str,
    end_date: str,
    starting_cash: float,
    output_dir: Path,
    selected_analysts: list[str],
    fast_mode: bool,
    per_ticker_timeout_seconds: int,
    signal_max_concurrency: int | None = None,
    pipeline_prefetch_workers: int | None = None,
    strategy_profile=None,
    strategy_profile_path: str | Path | None = None,
    enable_learning: bool = True,
    refresh_learning_after_run: bool = True,
    adaptive_universe: bool | None = None,
    adaptive_universe_file: str | Path | None = None,
    adaptive_universe_target_size: int | None = None,
) -> dict:
    from tradingagents.dataflows import HistoricalDataProvider
    output_dir.mkdir(parents=True, exist_ok=True)
    snapshot_store = __import__("tradingagents.storage", fromlist=["SnapshotStore"]).SnapshotStore(
        str(output_dir / "paper_snapshots.db")
    )
    historical_provider = HistoricalDataProvider(
        config=build_runtime_graph_config(
            historical_mode=True,
            fast_mode=True,
            require_api_key=False,
        )
    )
    state_store = __import__("tradingagents.sim", fromlist=["RunStateStore"]).RunStateStore(
        str(output_dir / "paper_state.json")
    )
    strategy_runtime = _resolve_strategy_runtime(
        tickers=tickers,
        selected_analysts=selected_analysts,
        fast_mode=fast_mode,
        strategy_profile=strategy_profile,
        strategy_profile_path=strategy_profile_path,
    )
    effective_selected_analysts = strategy_runtime["selected_analysts"]
    effective_fast_mode = strategy_runtime["fast_mode"]
    historical_graph_fast_mode = _historical_primary_fast_mode(effective_fast_mode)
    historical_timeout_seconds = _historical_primary_timeout_seconds(
        per_ticker_timeout_seconds
    )
    adaptive_universe_enabled = (
        bool(strategy_runtime["adaptive_universe"])
        if adaptive_universe is None
        else _resolve_adaptive_universe_enabled(adaptive_universe)
    )
    effective_adaptive_universe_file = (
        strategy_runtime["adaptive_universe_file"]
        if adaptive_universe_file is None
        else str(adaptive_universe_file)
    )
    effective_adaptive_universe_target_size = (
        strategy_runtime["adaptive_universe_target_size"]
        if adaptive_universe_target_size is None
        else int(adaptive_universe_target_size)
    )
    primary_provider = None
    fallback_provider = None
    shared_signal_provider = None
    if not adaptive_universe_enabled:
        primary_provider = __import__("tradingagents.signals", fromlist=["WatchlistGraphSignalProvider"]).WatchlistGraphSignalProvider(
            graph_factory=make_graph_factory(
                historical_mode=True,
                fast_mode=historical_graph_fast_mode,
                selected_analysts=effective_selected_analysts,
            ),
            tickers=tickers,
            continue_on_error=True,
            per_ticker_timeout_seconds=historical_timeout_seconds,
            max_concurrency=signal_max_concurrency,
            snapshot_prefetch_analysts=effective_selected_analysts,
        )
        fallback_provider = __import__("tradingagents.signals.fallback", fromlist=["RuleBasedSignalProvider"]).RuleBasedSignalProvider(
            historical_provider_factory=lambda: historical_provider
        )
        shared_signal_provider = __import__("tradingagents.signals", fromlist=["HybridWatchlistSignalProvider"]).HybridWatchlistSignalProvider(
            primary_provider=primary_provider,
            fallback_provider=fallback_provider,
        )
    shared_runtime_bundle = PaperRuntimeBundle(
        snapshot_store=snapshot_store,
        state_store=state_store,
        historical_provider=historical_provider,
        signal_provider=shared_signal_provider,
        feed=None,
    )
    trade_dates = _collect_batch_trade_dates(
        historical_provider=historical_provider,
        tickers=tickers,
        start_date=start_date,
        end_date=end_date,
    )

    aggregation = PaperBatchAggregationState(
        results=[],
        signal_sources_by_date=[],
        snapshot_cache_counts_by_date=[],
        prefetch_summaries_by_date=[],
        signal_generation_durations=[],
        primary_signal_counts=[],
        fallback_signal_counts=[],
        cross_sectional_selection_summaries=[],
        adaptive_universe_summaries=[],
        adaptive_external_override_summaries=[],
        native_long_quality_summaries=[],
        runtime_contracts=[],
        signal_diagnostics_paths_by_date={},
        allocation_diagnostics_paths_by_date={},
        learning_runtimes=[],
    )
    pipeline_summary = {
        "enabled": bool(trade_dates) and not adaptive_universe_enabled,
        "prefetched_dates": 0,
        "scheduled_dates": 0,
        "prefetch_errors": 0,
        "fallback_recomputes": 0,
        "adaptive_universe_enabled": adaptive_universe_enabled,
        "prefetch_workers": (
            max(1, int(pipeline_prefetch_workers))
            if pipeline_prefetch_workers is not None
            else (max(1, min(4, len(trade_dates))) if trade_dates else 0)
        ),
        "signal_max_concurrency": signal_max_concurrency,
    }

    def _submit_prefetch(executor, trade_date: str):
        pipeline_summary["scheduled_dates"] += 1
        return executor.submit(shared_runtime_bundle.signal_provider.signals_for_date, trade_date)

    pending_futures: dict[str, object] = {}
    next_trade_index = 0

    def _fill_prefetch_queue(executor):
        nonlocal next_trade_index
        while next_trade_index < len(trade_dates) and len(pending_futures) < pipeline_summary["prefetch_workers"]:
            future_trade_date = trade_dates[next_trade_index]
            pending_futures[future_trade_date] = _submit_prefetch(executor, future_trade_date)
            next_trade_index += 1

    if adaptive_universe_enabled:
        for trade_date in trade_dates:
            result = run_paper_once(
                tickers=tickers,
                trade_date=trade_date,
                starting_cash=starting_cash,
                output_dir=output_dir,
                selected_analysts=effective_selected_analysts,
                fast_mode=effective_fast_mode,
                per_ticker_timeout_seconds=per_ticker_timeout_seconds,
                signal_max_concurrency=signal_max_concurrency,
                allow_rerun=False,
                strategy_profile=strategy_runtime["profile"],
                strategy_profile_path=strategy_runtime["profile_path"],
                enable_learning=enable_learning,
                adaptive_universe=adaptive_universe_enabled,
                adaptive_universe_file=effective_adaptive_universe_file or None,
                adaptive_universe_target_size=effective_adaptive_universe_target_size,
                _runtime_bundle=shared_runtime_bundle,
            )
            _platform_record_paper_batch_result(aggregation=aggregation, result=result)
    else:
        with __import__("concurrent.futures", fromlist=["ThreadPoolExecutor"]).ThreadPoolExecutor(
            max_workers=max(1, pipeline_summary["prefetch_workers"])
        ) as prefetch_executor:
            _fill_prefetch_queue(prefetch_executor)

            for index, trade_date in enumerate(trade_dates):
                prefetched_batch = None
                future = pending_futures.pop(trade_date, None)
                if future is not None:
                    try:
                        prefetched_batch = future.result()
                        pipeline_summary["prefetched_dates"] += 1
                    except Exception:
                        pipeline_summary["prefetch_errors"] += 1
                        pipeline_summary["fallback_recomputes"] += 1

                _fill_prefetch_queue(prefetch_executor)

                result = run_paper_once(
                    tickers=tickers,
                    trade_date=trade_date,
                    starting_cash=starting_cash,
                    output_dir=output_dir,
                    selected_analysts=effective_selected_analysts,
                    fast_mode=effective_fast_mode,
                    per_ticker_timeout_seconds=per_ticker_timeout_seconds,
                    signal_max_concurrency=signal_max_concurrency,
                    allow_rerun=False,
                    strategy_profile=strategy_runtime["profile"],
                    strategy_profile_path=strategy_runtime["profile_path"],
                    enable_learning=enable_learning,
                    _runtime_bundle=shared_runtime_bundle,
                    _prefetched_signal_batch=prefetched_batch,
                )
                _platform_record_paper_batch_result(aggregation=aggregation, result=result)

    close_provider = getattr(shared_runtime_bundle.signal_provider, "close", None)
    if callable(close_provider):
        close_provider()
    summary, learning_artifact_paths = _build_paper_batch_summary(
        aggregation=aggregation,
        trade_dates=trade_dates,
        output_dir=output_dir,
        snapshot_store=snapshot_store,
        historical_provider=historical_provider,
        strategy_runtime=strategy_runtime,
        historical_graph_fast_mode=historical_graph_fast_mode,
        effective_selected_analysts=effective_selected_analysts,
        enable_learning=enable_learning,
        refresh_learning_after_run=refresh_learning_after_run,
    )
    summary["signal_pipeline_summary"] = pipeline_summary

    summary_path = output_dir / "batch_summary.json"
    summary_path.write_text(__import__("json").dumps(summary, indent=2, sort_keys=True), encoding="utf-8")

    return {
        "results": aggregation.results,
        "summary": summary,
        "summary_path": str(summary_path),
        "output_dir": str(output_dir),
        "learning_artifact_paths": learning_artifact_paths,
    }


def run_learning_bootstrap(
    *,
    tickers: list[str],
    start_date: str,
    end_date: str,
    output_dir: Path,
    selected_analysts: list[str],
    fast_mode: bool,
    per_ticker_timeout_seconds: int,
    signal_max_concurrency: int | None = None,
    pipeline_prefetch_workers: int | None = None,
    minimum_sample_count: int = 20,
    horizon_days: list[int] | None = None,
    use_existing_model_overlay: bool = False,
    strategy_profile=None,
    strategy_profile_path: str | Path | None = None,
    experience_db_path: str | Path | None = None,
    meta_model_path: str | Path | None = None,
) -> dict:
    from concurrent.futures import ThreadPoolExecutor

    from tradingagents.dataflows import HistoricalDataProvider
    from tradingagents.signals import HybridWatchlistSignalProvider, WatchlistGraphSignalProvider
    from tradingagents.signals.fallback import RuleBasedSignalProvider

    output_dir.mkdir(parents=True, exist_ok=True)
    historical_provider = HistoricalDataProvider(
        config=build_runtime_graph_config(
            historical_mode=True,
            fast_mode=True,
            require_api_key=False,
        )
    )
    trade_dates = _collect_batch_trade_dates(
        historical_provider=historical_provider,
        tickers=tickers,
        start_date=start_date,
        end_date=end_date,
    )
    strategy_runtime = _resolve_strategy_runtime(
        tickers=tickers,
        selected_analysts=selected_analysts,
        fast_mode=fast_mode,
        strategy_profile=strategy_profile,
        strategy_profile_path=strategy_profile_path,
    )
    effective_selected_analysts = strategy_runtime["selected_analysts"]
    effective_fast_mode = strategy_runtime["fast_mode"]

    primary_provider = WatchlistGraphSignalProvider(
        graph_factory=make_graph_factory(
            historical_mode=True,
            fast_mode=effective_fast_mode,
            selected_analysts=effective_selected_analysts,
        ),
        tickers=tickers,
        continue_on_error=True,
        per_ticker_timeout_seconds=per_ticker_timeout_seconds,
        max_concurrency=signal_max_concurrency,
        snapshot_prefetch_analysts=effective_selected_analysts,
    )
    fallback_provider = RuleBasedSignalProvider(
        historical_provider_factory=lambda: historical_provider
    )
    signal_provider = HybridWatchlistSignalProvider(
        primary_provider=primary_provider,
        fallback_provider=fallback_provider,
    )

    aggregation = LearningBootstrapAggregationState(
        runs=[],
        signal_source_summaries=[],
    )
    pipeline_summary = {
        "enabled": bool(trade_dates),
        "prefetched_dates": 0,
        "scheduled_dates": 0,
        "prefetch_errors": 0,
        "prefetch_workers": (
            max(1, int(pipeline_prefetch_workers))
            if pipeline_prefetch_workers is not None
            else (max(1, min(4, len(trade_dates))) if trade_dates else 0)
        ),
        "signal_max_concurrency": signal_max_concurrency,
    }

    def _submit_prefetch(executor, trade_date: str):
        pipeline_summary["scheduled_dates"] += 1
        return executor.submit(signal_provider.signals_for_date, trade_date)

    pending_futures: dict[str, object] = {}
    next_trade_index = 0

    def _fill_prefetch_queue(executor):
        nonlocal next_trade_index
        while next_trade_index < len(trade_dates) and len(pending_futures) < pipeline_summary["prefetch_workers"]:
            future_trade_date = trade_dates[next_trade_index]
            pending_futures[future_trade_date] = _submit_prefetch(executor, future_trade_date)
            next_trade_index += 1

    with ThreadPoolExecutor(max_workers=max(1, pipeline_summary["prefetch_workers"])) as prefetch_executor:
        _fill_prefetch_queue(prefetch_executor)
        for trade_date in trade_dates:
            prefetched_batch = None
            future = pending_futures.pop(trade_date, None)
            if future is not None:
                try:
                    prefetched_batch = future.result()
                    pipeline_summary["prefetched_dates"] += 1
                except Exception as exc:
                    pipeline_summary["prefetch_errors"] += 1
                    _platform_record_learning_bootstrap_run(
                        aggregation=aggregation,
                        trade_date=trade_date,
                        status="error",
                        signal_errors={},
                        signal_sources={},
                        learning_runtime={},
                        runtime_error=f"prefetch_failed: {exc}",
                    )
                    _fill_prefetch_queue(prefetch_executor)
                    continue

            _fill_prefetch_queue(prefetch_executor)
            batch = prefetched_batch or signal_provider.signals_for_date(trade_date)
            effective_signals, learning_runtime = _apply_learning_overlay(
                signals=list(getattr(batch, "signals", []) or []),
                trade_date=trade_date,
                channel="bootstrap",
                run_tag=str(output_dir.resolve()),
                graph_mode=strategy_runtime["graph_mode"],
                selected_analysts=effective_selected_analysts,
                provider=historical_provider,
                experience_db_path=experience_db_path,
                meta_model_path=meta_model_path,
                use_model_overlay=use_existing_model_overlay,
            )
            signal_sources = {
                signal.ticker: signal.metadata.get("source", "unknown")
                for signal in effective_signals
            }
            _platform_record_learning_bootstrap_run(
                aggregation=aggregation,
                trade_date=trade_date,
                status="ok",
                signal_errors=dict(getattr(batch, "errors", {}) or {}),
                signal_sources=signal_sources,
                learning_runtime=learning_runtime,
                signal_count=len(effective_signals),
            )

    close_provider = getattr(signal_provider, "close", None)
    if callable(close_provider):
        close_provider()

    summary, learning_artifact_paths = _build_learning_bootstrap_summary(
        aggregation=aggregation,
        trade_dates=trade_dates,
        output_dir=output_dir,
        strategy_runtime=strategy_runtime,
        effective_selected_analysts=effective_selected_analysts,
        historical_provider=historical_provider,
        pipeline_summary=pipeline_summary,
        minimum_sample_count=minimum_sample_count,
        horizon_days=(horizon_days or [3, 5, 10]),
        use_existing_model_overlay=use_existing_model_overlay,
        experience_db_path=experience_db_path,
        meta_model_path=meta_model_path,
    )
    report_path = output_dir / "learning_bootstrap_report.json"
    report_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    return {
        "runs": aggregation.runs,
        "summary": summary,
        "report_path": str(report_path),
        "output_dir": str(output_dir),
        "learning_artifact_paths": learning_artifact_paths,
    }


def build_bootstrap_date_segments(
    *,
    start_date: str,
    end_date: str,
    batch_days: int,
) -> list[dict[str, str]]:
    if batch_days <= 0:
        raise ValueError("batch_days must be positive.")
    start_ts = pd.Timestamp(start_date)
    end_ts = pd.Timestamp(end_date)
    if end_ts < start_ts:
        raise ValueError("end_date must be on or after start_date.")

    windows: list[dict[str, str]] = []
    current = start_ts
    while current <= end_ts:
        window_end = min(current + pd.Timedelta(days=batch_days - 1), end_ts)
        windows.append(
            {
                "start_date": current.strftime("%Y-%m-%d"),
                "end_date": window_end.strftime("%Y-%m-%d"),
            }
        )
        current = window_end + pd.Timedelta(days=1)
    return windows


def run_learning_bootstrap_batches(
    *,
    tickers: list[str],
    start_date: str,
    end_date: str,
    output_dir: Path,
    selected_analysts: list[str],
    fast_mode: bool,
    per_ticker_timeout_seconds: int,
    signal_max_concurrency: int | None = None,
    pipeline_prefetch_workers: int | None = None,
    minimum_sample_count: int = 20,
    horizon_days: list[int] | None = None,
    use_existing_model_overlay: bool = False,
    strategy_profile=None,
    strategy_profile_path: str | Path | None = None,
    experience_db_path: str | Path | None = None,
    meta_model_path: str | Path | None = None,
    batch_days: int = 14,
    max_batches: int | None = None,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    windows = build_bootstrap_date_segments(
        start_date=start_date,
        end_date=end_date,
        batch_days=batch_days,
    )
    if max_batches is not None:
        windows = windows[: max(0, int(max_batches))]

    batch_results: list[dict[str, object]] = []
    for index, window in enumerate(windows, start=1):
        batch_output_dir = output_dir / f"batch_{index:03d}_{window['start_date'].replace('-', '')}_{window['end_date'].replace('-', '')}"
        result = run_learning_bootstrap(
            tickers=tickers,
            start_date=window["start_date"],
            end_date=window["end_date"],
            output_dir=batch_output_dir,
            selected_analysts=selected_analysts,
            fast_mode=fast_mode,
            per_ticker_timeout_seconds=per_ticker_timeout_seconds,
            signal_max_concurrency=signal_max_concurrency,
            pipeline_prefetch_workers=pipeline_prefetch_workers,
            minimum_sample_count=minimum_sample_count,
            horizon_days=horizon_days,
            use_existing_model_overlay=use_existing_model_overlay,
            strategy_profile=strategy_profile,
            strategy_profile_path=strategy_profile_path,
            experience_db_path=experience_db_path,
            meta_model_path=meta_model_path,
        )
        batch_results.append(
            {
                "batch_index": index,
                "window": window,
                "output_dir": result["output_dir"],
                "report_path": result["report_path"],
                "status": result["summary"]["status"],
                "completed_count": result["summary"]["completed_count"],
                "error_count": result["summary"]["error_count"],
                "learning_artifact_paths": result.get("learning_artifact_paths", {}),
            }
        )

    final_learning_status = build_learning_status(
        experience_db_path=Path(experience_db_path) if experience_db_path else None,
        meta_model_path=Path(meta_model_path) if meta_model_path else None,
    )
    payload = build_learning_bootstrap_batches_summary(
        batch_days=batch_days,
        start_date=start_date,
        end_date=end_date,
        batch_results=batch_results,
        final_learning_status=final_learning_status,
    )
    report_path = output_dir / "learning_bootstrap_batches_report.json"
    report_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return {
        "summary": payload,
        "report_path": str(report_path),
        "output_dir": str(output_dir),
    }


@contextmanager
def _temporary_learning_artifact_environment(
    *,
    output_dir: Path,
    seed_current_models: bool = True,
    seed_model_path: str | Path | None = None,
    seed_challenger_path: str | Path | None = None,
) -> dict[str, str]:
    from tradingagents.learning import safe_load_meta_model

    artifact_dir = output_dir / "learning_store"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    isolated_paths = {
        "experience_db_path": str((artifact_dir / "experience.db").resolve()),
        "meta_model_path": str((artifact_dir / "meta_model.json").resolve()),
        "challenger_meta_model_path": str((artifact_dir / "meta_model_challenger.json").resolve()),
        "learning_history_path": str((artifact_dir / "learning_metrics_history.jsonl").resolve()),
    }
    seeded_model_available = False
    seeded_challenger_available = False

    if seed_current_models or seed_model_path or seed_challenger_path:
        source_paths = _learning_artifact_paths()
        source_model = Path(seed_model_path) if seed_model_path else Path(source_paths["meta_model_path"])
        source_challenger = (
            Path(seed_challenger_path)
            if seed_challenger_path
            else Path(source_paths["challenger_meta_model_path"])
        )
        if source_model.exists():
            shutil.copy2(source_model, isolated_paths["meta_model_path"])
            seeded_model_available = True
        seeded_challenger_model, challenger_load_error = safe_load_meta_model(source_challenger)
        if source_challenger.exists() and seeded_challenger_model is not None and challenger_load_error is None:
            shutil.copy2(source_challenger, isolated_paths["challenger_meta_model_path"])
            seeded_challenger_available = True

    resolved_ops_env_path = Path(
        os.environ.get("OPS_ENV_PATH", str(_repo_root() / "scripts" / "ops_daily.env"))
    ).resolve()
    ops_env_values = _read_env_assignments(resolved_ops_env_path)
    ops_env_values.update(
        {
            "TRADINGAGENTS_EXPERIENCE_DB_PATH": isolated_paths["experience_db_path"],
            "TRADINGAGENTS_META_MODEL_PATH": isolated_paths["meta_model_path"],
            "TRADINGAGENTS_CHALLENGER_META_MODEL_PATH": isolated_paths["challenger_meta_model_path"],
            "TRADINGAGENTS_LEARNING_HISTORY_PATH": isolated_paths["learning_history_path"],
        }
    )
    isolated_ops_env_path = artifact_dir / "isolated_ops.env"
    _write_env_assignments(
        isolated_ops_env_path,
        ops_env_values,
    )

    previous_values = {
        "OPS_ENV_PATH": os.environ.get("OPS_ENV_PATH"),
        "TRADINGAGENTS_EXPERIENCE_DB_PATH": os.environ.get("TRADINGAGENTS_EXPERIENCE_DB_PATH"),
        "TRADINGAGENTS_META_MODEL_PATH": os.environ.get("TRADINGAGENTS_META_MODEL_PATH"),
        "TRADINGAGENTS_CHALLENGER_META_MODEL_PATH": os.environ.get("TRADINGAGENTS_CHALLENGER_META_MODEL_PATH"),
        "TRADINGAGENTS_LEARNING_HISTORY_PATH": os.environ.get("TRADINGAGENTS_LEARNING_HISTORY_PATH"),
        "TRADINGAGENTS_DISABLE_ROLE_RUNTIME_OVERRIDES": os.environ.get(
            "TRADINGAGENTS_DISABLE_ROLE_RUNTIME_OVERRIDES"
        ),
    }
    os.environ["OPS_ENV_PATH"] = str(isolated_ops_env_path.resolve())
    os.environ["TRADINGAGENTS_EXPERIENCE_DB_PATH"] = isolated_paths["experience_db_path"]
    os.environ["TRADINGAGENTS_META_MODEL_PATH"] = isolated_paths["meta_model_path"]
    os.environ["TRADINGAGENTS_CHALLENGER_META_MODEL_PATH"] = isolated_paths["challenger_meta_model_path"]
    os.environ["TRADINGAGENTS_LEARNING_HISTORY_PATH"] = isolated_paths["learning_history_path"]
    if "TRADINGAGENTS_DISABLE_ROLE_RUNTIME_OVERRIDES" in ops_env_values:
        os.environ["TRADINGAGENTS_DISABLE_ROLE_RUNTIME_OVERRIDES"] = str(
            ops_env_values["TRADINGAGENTS_DISABLE_ROLE_RUNTIME_OVERRIDES"]
        )
    try:
        yield {
            **isolated_paths,
            "ops_env_path": str(isolated_ops_env_path.resolve()),
            "seeded_model_available": seeded_model_available,
            "seeded_challenger_available": seeded_challenger_available,
        }
    finally:
        for key, value in previous_values.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _performance_delta(
    baseline: dict[str, object],
    learning_enabled: dict[str, object],
    key: str,
    *,
    lower_is_better: bool = False,
) -> float | None:
    baseline_value = baseline.get(key)
    learning_value = learning_enabled.get(key)
    if baseline_value is None or learning_value is None:
        return None
    baseline_float = float(baseline_value)
    learning_float = float(learning_value)
    delta = (
        abs(baseline_float) - abs(learning_float)
        if lower_is_better
        else learning_float - baseline_float
    )
    return round(delta, 6)


def _summarize_learning_effect(
    baseline_summary: dict[str, object],
    learning_summary: dict[str, object],
    *,
    seeded_model_available: bool,
) -> dict[str, object]:
    baseline_performance = _summary_performance_metrics(baseline_summary)
    learning_performance = _summary_performance_metrics(learning_summary)
    baseline_trade_activity = _normalized_trade_activity_summary(baseline_summary)
    learning_trade_activity = _normalized_trade_activity_summary(learning_summary)
    comparison = {
        "baseline_performance": baseline_performance,
        "learning_enabled_performance": learning_performance,
        "baseline_trade_activity": (
            baseline_trade_activity if baseline_trade_activity["available"] else None
        ),
        "learning_enabled_trade_activity": (
            learning_trade_activity if learning_trade_activity["available"] else None
        ),
        "delta": {
            "total_return": _performance_delta(baseline_performance, learning_performance, "total_return"),
            "annualized_return": _performance_delta(
                baseline_performance,
                learning_performance,
                "annualized_return",
            ),
            "sharpe": _performance_delta(baseline_performance, learning_performance, "sharpe"),
            "excess_total_return": _performance_delta(
                baseline_performance,
                learning_performance,
                "excess_total_return",
            ),
            "information_ratio": _performance_delta(
                baseline_performance,
                learning_performance,
                "information_ratio",
            ),
            "max_drawdown_improvement": _performance_delta(
                baseline_performance,
                learning_performance,
                "max_drawdown",
                lower_is_better=True,
            ),
        },
        "baseline_completed_count": int(baseline_summary.get("completed_count", 0) or 0),
        "learning_enabled_completed_count": int(learning_summary.get("completed_count", 0) or 0),
        "baseline_error_count": int(baseline_summary.get("error_count", 0) or 0),
        "learning_enabled_error_count": int(learning_summary.get("error_count", 0) or 0),
        "learning_model_loaded_runs": int(
            ((learning_summary.get("learning_runtime") or {}).get("model_loaded_runs", 0) or 0)
        ),
        "learning_prediction_count": int(
            ((learning_summary.get("learning_runtime") or {}).get("prediction_count", 0) or 0)
        ),
        "learning_adjusted_count": int(
            ((learning_summary.get("learning_runtime") or {}).get("adjusted_count", 0) or 0)
        ),
    }

    deltas = comparison["delta"]
    total_return_delta = deltas["total_return"]
    sharpe_delta = deltas["sharpe"]
    max_drawdown_improvement = deltas["max_drawdown_improvement"]
    if not seeded_model_available:
        comparison["verdict"] = "inconclusive_no_seed_model"
        comparison["recommendation"] = (
            "Seed a trained champion model before comparing learning on/off performance."
        )
    elif _comparison_is_inconclusive_no_trades(baseline_summary, learning_summary):
        comparison["verdict"] = "inconclusive_no_trades"
        comparison["recommendation"] = (
            "This holdout window was cash-only for both runs. Expand or shift the range until the strategy takes positions."
        )
    elif not baseline_performance or not learning_performance:
        comparison["verdict"] = "inconclusive_no_performance"
        comparison["recommendation"] = (
            "Expand the historical range until both baseline and learning-enabled runs produce performance summaries."
        )
    elif total_return_delta is None or sharpe_delta is None or max_drawdown_improvement is None:
        comparison["verdict"] = "inconclusive_partial_metrics"
        comparison["recommendation"] = (
            "Re-run with complete benchmark-aligned performance metrics before using this result for promotion."
        )
    elif total_return_delta > 0 and sharpe_delta >= 0 and max_drawdown_improvement >= 0:
        comparison["verdict"] = "learning_improves_sample_out"
        comparison["recommendation"] = (
            "Learning currently helps on this sample. Repeat across more windows before enabling it for live capital."
        )
    elif total_return_delta < 0 and sharpe_delta <= 0 and max_drawdown_improvement <= 0:
        comparison["verdict"] = "learning_degrades_sample_out"
        comparison["recommendation"] = (
            "Learning currently hurts this sample. Keep it gated and inspect the overlay, labels, and training set mix."
        )
    else:
        comparison["verdict"] = "learning_mixed_sample_out"
        comparison["recommendation"] = (
            "Learning has mixed impact on this sample. Run additional windows and require consistent after-cost gains."
        )
    return comparison


def run_paper_batch_isolated_learning(
    *,
    tickers: list[str],
    start_date: str,
    end_date: str,
    starting_cash: float,
    output_dir: Path,
    selected_analysts: list[str],
    fast_mode: bool,
    per_ticker_timeout_seconds: int,
    signal_max_concurrency: int | None = None,
    pipeline_prefetch_workers: int | None = None,
    strategy_profile=None,
    strategy_profile_path: str | Path | None = None,
    adaptive_universe: bool | None = None,
    adaptive_universe_file: str | Path | None = None,
    adaptive_universe_target_size: int | None = None,
    seed_current_models: bool = True,
    seed_model_path: str | Path | None = None,
    seed_challenger_path: str | Path | None = None,
    refresh_learning_after_run: bool = False,
) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    with _temporary_learning_artifact_environment(
        output_dir=output_dir,
        seed_current_models=seed_current_models,
        seed_model_path=seed_model_path,
        seed_challenger_path=seed_challenger_path,
    ) as artifact_env:
        result = run_paper_batch(
            tickers=tickers,
            start_date=start_date,
            end_date=end_date,
            starting_cash=starting_cash,
            output_dir=output_dir,
            selected_analysts=selected_analysts,
            fast_mode=fast_mode,
            per_ticker_timeout_seconds=per_ticker_timeout_seconds,
            signal_max_concurrency=signal_max_concurrency,
            pipeline_prefetch_workers=pipeline_prefetch_workers,
            strategy_profile=strategy_profile,
            strategy_profile_path=strategy_profile_path,
            enable_learning=True,
            refresh_learning_after_run=refresh_learning_after_run,
            adaptive_universe=adaptive_universe,
            adaptive_universe_file=adaptive_universe_file,
            adaptive_universe_target_size=adaptive_universe_target_size,
        )
    return {
        **result,
        "isolated_learning_artifacts": artifact_env,
    }


def run_learning_effect_evaluation(
    *,
    tickers: list[str],
    start_date: str,
    end_date: str,
    starting_cash: float,
    output_dir: Path,
    selected_analysts: list[str],
    fast_mode: bool,
    per_ticker_timeout_seconds: int,
    signal_max_concurrency: int | None = None,
    pipeline_prefetch_workers: int | None = None,
    strategy_profile=None,
    strategy_profile_path: str | Path | None = None,
    seed_current_models: bool = True,
) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    baseline_dir = output_dir / "baseline_learning_off"
    learning_dir = output_dir / "learning_on"

    with _temporary_learning_artifact_environment(
        output_dir=output_dir,
        seed_current_models=seed_current_models,
    ) as artifact_env:
        baseline_result = run_paper_batch(
            tickers=tickers,
            start_date=start_date,
            end_date=end_date,
            starting_cash=starting_cash,
            output_dir=baseline_dir,
            selected_analysts=selected_analysts,
            fast_mode=fast_mode,
            per_ticker_timeout_seconds=per_ticker_timeout_seconds,
            signal_max_concurrency=signal_max_concurrency,
            pipeline_prefetch_workers=pipeline_prefetch_workers,
            strategy_profile=strategy_profile,
            strategy_profile_path=strategy_profile_path,
            enable_learning=False,
            refresh_learning_after_run=False,
        )
        learning_result = run_paper_batch(
            tickers=tickers,
            start_date=start_date,
            end_date=end_date,
            starting_cash=starting_cash,
            output_dir=learning_dir,
            selected_analysts=selected_analysts,
            fast_mode=fast_mode,
            per_ticker_timeout_seconds=per_ticker_timeout_seconds,
            signal_max_concurrency=signal_max_concurrency,
            pipeline_prefetch_workers=pipeline_prefetch_workers,
            strategy_profile=strategy_profile,
            strategy_profile_path=strategy_profile_path,
            enable_learning=True,
            refresh_learning_after_run=False,
        )

    comparison = _summarize_learning_effect(
        baseline_result["summary"],
        learning_result["summary"],
        seeded_model_available=bool(artifact_env["seeded_model_available"]),
    )
    payload = build_learning_comparison_report_payload(
        status="ok",
        start_date=start_date,
        end_date=end_date,
        tickers=tickers,
        comparison=comparison,
        left_key="baseline_learning_off",
        left_payload={
            "output_dir": baseline_result["output_dir"],
            "summary_path": baseline_result["summary_path"],
            "summary": baseline_result["summary"],
        },
        right_key="learning_on",
        right_payload={
            "output_dir": learning_result["output_dir"],
            "summary_path": learning_result["summary_path"],
            "summary": learning_result["summary"],
        },
        extra_sections={
            "isolated_learning_artifacts": {
                "experience_db_path": artifact_env["experience_db_path"],
                "meta_model_path": artifact_env["meta_model_path"],
                "challenger_meta_model_path": artifact_env["challenger_meta_model_path"],
                "seeded_model_available": bool(artifact_env["seeded_model_available"]),
                "seeded_challenger_available": bool(artifact_env["seeded_challenger_available"]),
            }
        },
    )
    report_path = output_dir / "learning_effect_report.json"
    report_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return {
        "report": payload,
        "report_path": str(report_path.resolve()),
        "output_dir": str(output_dir.resolve()),
        "baseline_output_dir": str(baseline_dir.resolve()),
        "learning_output_dir": str(learning_dir.resolve()),
    }


def _summarize_learning_model_comparison(
    baseline_summary: dict[str, object],
    candidate_summary: dict[str, object],
    *,
    baseline_label: str,
    candidate_label: str,
) -> dict[str, object]:
    baseline_performance = _summary_performance_metrics(baseline_summary)
    candidate_performance = _summary_performance_metrics(candidate_summary)
    baseline_trade_activity = _normalized_trade_activity_summary(baseline_summary)
    candidate_trade_activity = _normalized_trade_activity_summary(candidate_summary)
    comparison = {
        "baseline_label": baseline_label,
        "candidate_label": candidate_label,
        "baseline_performance": baseline_performance,
        "candidate_performance": candidate_performance,
        "baseline_trade_activity": (
            baseline_trade_activity if baseline_trade_activity["available"] else None
        ),
        "candidate_trade_activity": (
            candidate_trade_activity if candidate_trade_activity["available"] else None
        ),
        "delta": {
            "total_return": _performance_delta(baseline_performance, candidate_performance, "total_return"),
            "annualized_return": _performance_delta(
                baseline_performance,
                candidate_performance,
                "annualized_return",
            ),
            "sharpe": _performance_delta(baseline_performance, candidate_performance, "sharpe"),
            "excess_total_return": _performance_delta(
                baseline_performance,
                candidate_performance,
                "excess_total_return",
            ),
            "information_ratio": _performance_delta(
                baseline_performance,
                candidate_performance,
                "information_ratio",
            ),
            "max_drawdown_improvement": _performance_delta(
                baseline_performance,
                candidate_performance,
                "max_drawdown",
                lower_is_better=True,
            ),
        },
        "baseline_completed_count": int(baseline_summary.get("completed_count", 0) or 0),
        "candidate_completed_count": int(candidate_summary.get("completed_count", 0) or 0),
        "baseline_error_count": int(baseline_summary.get("error_count", 0) or 0),
        "candidate_error_count": int(candidate_summary.get("error_count", 0) or 0),
        "baseline_model_loaded_runs": int(
            ((baseline_summary.get("learning_runtime") or {}).get("model_loaded_runs", 0) or 0)
        ),
        "candidate_model_loaded_runs": int(
            ((candidate_summary.get("learning_runtime") or {}).get("model_loaded_runs", 0) or 0)
        ),
        "baseline_prediction_count": int(
            ((baseline_summary.get("learning_runtime") or {}).get("prediction_count", 0) or 0)
        ),
        "candidate_prediction_count": int(
            ((candidate_summary.get("learning_runtime") or {}).get("prediction_count", 0) or 0)
        ),
        "baseline_adjusted_count": int(
            ((baseline_summary.get("learning_runtime") or {}).get("adjusted_count", 0) or 0)
        ),
        "candidate_adjusted_count": int(
            ((candidate_summary.get("learning_runtime") or {}).get("adjusted_count", 0) or 0)
        ),
    }

    deltas = comparison["delta"]
    total_return_delta = deltas["total_return"]
    sharpe_delta = deltas["sharpe"]
    max_drawdown_improvement = deltas["max_drawdown_improvement"]
    if _comparison_is_inconclusive_no_trades(baseline_summary, candidate_summary):
        comparison["verdict"] = "inconclusive_no_trades"
        comparison["recommendation"] = (
            f"This holdout window was cash-only for both {baseline_label} and {candidate_label}. Use a window that actually trades."
        )
    elif not baseline_performance or not candidate_performance:
        comparison["verdict"] = "inconclusive_no_performance"
        comparison["recommendation"] = (
            "Expand the historical range until both model runs produce performance summaries."
        )
    elif total_return_delta is None or sharpe_delta is None or max_drawdown_improvement is None:
        comparison["verdict"] = "inconclusive_partial_metrics"
        comparison["recommendation"] = (
            "Re-run with complete benchmark-aligned metrics before using this result for promotion."
        )
    elif total_return_delta > 0 and sharpe_delta >= 0 and max_drawdown_improvement >= 0:
        comparison["verdict"] = "candidate_improves_sample_out"
        comparison["recommendation"] = (
            f"{candidate_label} currently outperforms {baseline_label} on this sample. Promotion can be considered after more holdout windows."
        )
    elif total_return_delta < 0 and sharpe_delta <= 0 and max_drawdown_improvement <= 0:
        comparison["verdict"] = "candidate_degrades_sample_out"
        comparison["recommendation"] = (
            f"{candidate_label} currently underperforms {baseline_label} on this sample. Do not promote it yet."
        )
    else:
        comparison["verdict"] = "candidate_mixed_sample_out"
        comparison["recommendation"] = (
            f"{candidate_label} has mixed sample-out impact versus {baseline_label}. Require more holdout evidence before promotion."
        )
    return comparison


def run_learning_model_comparison(
    *,
    tickers: list[str],
    start_date: str,
    end_date: str,
    starting_cash: float,
    output_dir: Path,
    selected_analysts: list[str],
    fast_mode: bool,
    per_ticker_timeout_seconds: int,
    baseline_model_path: str | Path | None = None,
    candidate_model_path: str | Path | None = None,
    baseline_label: str = "champion",
    candidate_label: str = "challenger",
    signal_max_concurrency: int | None = None,
    pipeline_prefetch_workers: int | None = None,
    strategy_profile=None,
    strategy_profile_path: str | Path | None = None,
) -> dict[str, object]:
    from tradingagents.learning import safe_load_meta_model

    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_paths = _learning_artifact_paths()
    resolved_baseline_model = _resolve_repo_path(
        baseline_model_path or artifact_paths["meta_model_path"]
    )
    resolved_candidate_model = _resolve_repo_path(
        candidate_model_path or artifact_paths["challenger_meta_model_path"]
    )
    if not resolved_baseline_model.exists():
        raise FileNotFoundError(f"Baseline model path does not exist: {resolved_baseline_model}")
    if not resolved_candidate_model.exists():
        raise FileNotFoundError(f"Candidate model path does not exist: {resolved_candidate_model}")
    baseline_model, baseline_load_error = safe_load_meta_model(resolved_baseline_model)
    if baseline_model is None:
        raise ValueError(
            f"Baseline model path is not a valid learning model: {resolved_baseline_model} ({baseline_load_error})"
        )
    candidate_model, candidate_load_error = safe_load_meta_model(resolved_candidate_model)
    if candidate_model is None:
        raise ValueError(
            f"Candidate model path is not a valid learning model: {resolved_candidate_model} ({candidate_load_error})"
        )

    baseline_dir = output_dir / f"{baseline_label}_run"
    candidate_dir = output_dir / f"{candidate_label}_run"

    with _temporary_learning_artifact_environment(
        output_dir=baseline_dir,
        seed_current_models=False,
        seed_model_path=resolved_baseline_model,
    ) as baseline_env:
        baseline_result = run_paper_batch(
            tickers=tickers,
            start_date=start_date,
            end_date=end_date,
            starting_cash=starting_cash,
            output_dir=baseline_dir,
            selected_analysts=selected_analysts,
            fast_mode=fast_mode,
            per_ticker_timeout_seconds=per_ticker_timeout_seconds,
            signal_max_concurrency=signal_max_concurrency,
            pipeline_prefetch_workers=pipeline_prefetch_workers,
            strategy_profile=strategy_profile,
            strategy_profile_path=strategy_profile_path,
            enable_learning=True,
            refresh_learning_after_run=False,
        )

    with _temporary_learning_artifact_environment(
        output_dir=candidate_dir,
        seed_current_models=False,
        seed_model_path=resolved_candidate_model,
    ) as candidate_env:
        candidate_result = run_paper_batch(
            tickers=tickers,
            start_date=start_date,
            end_date=end_date,
            starting_cash=starting_cash,
            output_dir=candidate_dir,
            selected_analysts=selected_analysts,
            fast_mode=fast_mode,
            per_ticker_timeout_seconds=per_ticker_timeout_seconds,
            signal_max_concurrency=signal_max_concurrency,
            pipeline_prefetch_workers=pipeline_prefetch_workers,
            strategy_profile=strategy_profile,
            strategy_profile_path=strategy_profile_path,
            enable_learning=True,
            refresh_learning_after_run=False,
        )

    comparison = _summarize_learning_model_comparison(
        baseline_result["summary"],
        candidate_result["summary"],
        baseline_label=baseline_label,
        candidate_label=candidate_label,
    )
    payload = build_learning_comparison_report_payload(
        status="ok",
        start_date=start_date,
        end_date=end_date,
        tickers=tickers,
        comparison=comparison,
        left_key="baseline_model",
        left_payload={
            "label": baseline_label,
            "source_model_path": str(resolved_baseline_model.resolve()),
            "isolated_model_path": baseline_env["meta_model_path"],
            "output_dir": baseline_result["output_dir"],
            "summary_path": baseline_result["summary_path"],
            "summary": baseline_result["summary"],
        },
        right_key="candidate_model",
        right_payload={
            "label": candidate_label,
            "source_model_path": str(resolved_candidate_model.resolve()),
            "isolated_model_path": candidate_env["meta_model_path"],
            "output_dir": candidate_result["output_dir"],
            "summary_path": candidate_result["summary_path"],
            "summary": candidate_result["summary"],
        },
    )
    report_path = output_dir / "learning_model_compare_report.json"
    report_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return {
        "report": payload,
        "report_path": str(report_path.resolve()),
        "output_dir": str(output_dir.resolve()),
        "baseline_output_dir": str(baseline_dir.resolve()),
        "candidate_output_dir": str(candidate_dir.resolve()),
    }


def run_auto_strategy_optimization(
    *,
    tickers: list[str],
    start_date: str,
    end_date: str,
    starting_cash: float,
    output_dir: Path,
    selected_analysts: list[str],
    per_ticker_timeout_seconds: int,
    signal_max_concurrency: int | None = None,
    pipeline_prefetch_workers: int | None = None,
    train_size: int = 10,
    validation_size: int = 5,
    test_size: int = 5,
    step_size: int = 5,
    train_validation_gap: int = 0,
    validation_test_gap: int = 0,
    candidate_catalog_path: Path | None = None,
    promote_path: Path | None = None,
) -> dict:
    from tradingagents.backtest import (
        compute_overfitting_diagnostics,
        generate_walk_forward_windows,
        rank_parameter_sweeps,
    )
    from tradingagents.dataflows import HistoricalDataProvider
    from tradingagents.optimizer import (
        StrategyCandidateEvaluation,
        StrategyProfile,
        average_metric_maps,
        default_strategy_profiles,
        evaluate_promotion_eligibility,
        read_strategy_profile_list,
        score_batch_metrics,
        select_champion_candidate,
        summarize_batch_metrics,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    historical_provider = HistoricalDataProvider(
        config=build_runtime_graph_config(
            historical_mode=True,
            fast_mode=True,
            require_api_key=False,
        )
    )
    trade_dates = _collect_batch_trade_dates(
        historical_provider=historical_provider,
        tickers=tickers,
        start_date=start_date,
        end_date=end_date,
    )
    windows = generate_walk_forward_windows(
        trade_dates,
        train_size=train_size,
        validation_size=validation_size,
        test_size=test_size,
        step_size=step_size,
        train_validation_gap=train_validation_gap,
        validation_test_gap=validation_test_gap,
    )
    if not windows:
        raise ValueError(
            "No walk-forward windows were generated. Expand the date range or reduce window sizes."
        )

    resolved_candidate_catalog_path = (
        None
        if candidate_catalog_path is None
        else _resolve_repo_path(candidate_catalog_path)
    )
    if resolved_candidate_catalog_path is not None:
        candidates = read_strategy_profile_list(resolved_candidate_catalog_path)
    else:
        candidates = default_strategy_profiles(selected_analysts)

    candidate_names = [candidate.name for candidate in candidates]
    if len(candidate_names) != len(set(candidate_names)):
        raise ValueError("Candidate strategy profile names must be unique.")

    evaluations: list[StrategyCandidateEvaluation] = []
    candidate_payloads: list[dict[str, object]] = []

    for candidate in candidates:
        train_metric_maps: list[dict[str, object]] = []
        validation_metric_maps: list[dict[str, object]] = []
        test_metric_maps: list[dict[str, object]] = []
        train_scores: list[float] = []
        validation_scores: list[float] = []
        test_scores: list[float] = []
        window_payloads: list[dict[str, object]] = []

        for index, window in enumerate(windows, start=1):
            candidate_root = output_dir / candidate.name / f"window_{index:03d}"
            train_result = run_paper_batch(
                tickers=tickers,
                start_date=window.train_start,
                end_date=window.train_end,
                starting_cash=starting_cash,
                output_dir=candidate_root / "train",
                selected_analysts=selected_analysts,
                fast_mode=candidate.fast_mode,
                per_ticker_timeout_seconds=per_ticker_timeout_seconds,
                signal_max_concurrency=signal_max_concurrency,
                pipeline_prefetch_workers=pipeline_prefetch_workers,
                strategy_profile=candidate,
                enable_learning=False,
            )
            validation_result = run_paper_batch(
                tickers=tickers,
                start_date=window.validation_start,
                end_date=window.validation_end,
                starting_cash=starting_cash,
                output_dir=candidate_root / "validation",
                selected_analysts=selected_analysts,
                fast_mode=candidate.fast_mode,
                per_ticker_timeout_seconds=per_ticker_timeout_seconds,
                signal_max_concurrency=signal_max_concurrency,
                pipeline_prefetch_workers=pipeline_prefetch_workers,
                strategy_profile=candidate,
                enable_learning=False,
            )
            test_result = run_paper_batch(
                tickers=tickers,
                start_date=window.test_start,
                end_date=window.test_end,
                starting_cash=starting_cash,
                output_dir=candidate_root / "test",
                selected_analysts=selected_analysts,
                fast_mode=candidate.fast_mode,
                per_ticker_timeout_seconds=per_ticker_timeout_seconds,
                signal_max_concurrency=signal_max_concurrency,
                pipeline_prefetch_workers=pipeline_prefetch_workers,
                strategy_profile=candidate,
                enable_learning=False,
            )

            train_metrics = summarize_batch_metrics(train_result["summary"])
            validation_metrics = summarize_batch_metrics(validation_result["summary"])
            test_metrics = summarize_batch_metrics(test_result["summary"])
            train_score = score_batch_metrics(train_metrics)
            validation_score = score_batch_metrics(validation_metrics)
            test_score = score_batch_metrics(test_metrics)

            train_metric_maps.append(train_metrics)
            validation_metric_maps.append(validation_metrics)
            test_metric_maps.append(test_metrics)
            train_scores.append(train_score)
            validation_scores.append(validation_score)
            test_scores.append(test_score)
            window_payloads.append(
                build_optimizer_window_payload(
                    window_index=index,
                    window=window,
                    train_result=train_result,
                    validation_result=validation_result,
                    test_result=test_result,
                    train_metrics=train_metrics,
                    validation_metrics=validation_metrics,
                    test_metrics=test_metrics,
                    train_score=train_score,
                    validation_score=validation_score,
                    test_score=test_score,
                )
            )

        average_train_metrics = average_metric_maps(train_metric_maps)
        average_validation_metrics = average_metric_maps(validation_metric_maps)
        average_test_metrics = average_metric_maps(test_metric_maps)
        evaluation = StrategyCandidateEvaluation(
            profile=candidate,
            train_metrics=average_train_metrics,
            validation_metrics=average_validation_metrics,
            test_metrics=average_test_metrics,
            train_score=round(sum(train_scores) / len(train_scores), 6),
            validation_score=round(sum(validation_scores) / len(validation_scores), 6),
            test_score=round(sum(test_scores) / len(test_scores), 6),
            eligible_for_promotion=False,
        )
        eligible_for_promotion, promotion_blockers = evaluate_promotion_eligibility(
            average_validation_metrics,
            min_stressed_excess_total_return=0.0,
            max_false_breakout_rate=0.35,
        )
        evaluation = StrategyCandidateEvaluation(
            profile=evaluation.profile,
            train_metrics=evaluation.train_metrics,
            validation_metrics=evaluation.validation_metrics,
            test_metrics=evaluation.test_metrics,
            train_score=evaluation.train_score,
            validation_score=evaluation.validation_score,
            test_score=evaluation.test_score,
            eligible_for_promotion=eligible_for_promotion,
            promotion_blockers=promotion_blockers,
        )
        mainline_readiness = _build_mainline_readiness_snapshot(
            profile=evaluation.profile,
            selected_metrics=evaluation.validation_metrics,
            comparison_eligible_for_promotion=evaluation.eligible_for_promotion,
            promotion_blockers=evaluation.promotion_blockers,
        )
        evaluations.append(evaluation)
        candidate_payloads.append(
            {
                **evaluation.to_dict(),
                "windows": window_payloads,
                "mainline_readiness": mainline_readiness,
            }
        )

    parameter_sweep = [evaluation.to_parameter_sweep_result() for evaluation in evaluations]
    diagnostics = compute_overfitting_diagnostics(parameter_sweep)
    ranked = rank_parameter_sweeps(parameter_sweep, sort_by="validation_score")
    ranking = [item.params["name"] for item in ranked]
    mainline_ready_names = {
        str(item.get("profile", {}).get("name", "") or "")
        for item in candidate_payloads
        if bool(((item.get("mainline_readiness") or {}).get("ready_for_mainline_promotion")))
    }
    mainline_ready_evaluations = [
        item for item in evaluations if item.profile.name in mainline_ready_names
    ]
    champion_selection = {
        "policy": "prefer_mainline_ready_candidate_when_available",
        "mainline_ready_candidate_names": sorted(name for name in mainline_ready_names if name),
        "used_mainline_ready_pool": bool(mainline_ready_evaluations),
    }
    champion = select_champion_candidate(mainline_ready_evaluations or evaluations)

    champion_profile_path: str | None = None
    promoted_profile_path: str | None = None
    promotion_performed = False
    promoted_profile_payload: dict[str, object] | None = None
    champion_mainline_readiness: dict[str, object] | None = None
    if champion is not None:
        champion_mainline_readiness = _build_mainline_readiness_snapshot(
            profile=champion.profile,
            selected_metrics=champion.validation_metrics,
            comparison_eligible_for_promotion=champion.eligible_for_promotion,
            promotion_blockers=champion.promotion_blockers,
        )
        champion_selection["selected_profile_name"] = champion.profile.name
        champion_selection["champion_mainline_ready"] = bool(
            champion_mainline_readiness.get("ready_for_mainline_promotion")
        )
        champion_mainline_ready = bool(
            champion_mainline_readiness.get("ready_for_mainline_promotion")
        )
        champion_metadata = {
            "selected_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "optimizer_output_dir": str(output_dir.resolve()),
            "start_date": start_date,
            "end_date": end_date,
            "windowing": {
                "train_size": train_size,
                "validation_size": validation_size,
                "test_size": test_size,
                "step_size": step_size,
                "train_validation_gap": train_validation_gap,
                "validation_test_gap": validation_test_gap,
                "window_count": len(windows),
            },
            "validation_metrics": champion.validation_metrics,
            "validation_score": champion.validation_score,
            "test_metrics": champion.test_metrics,
            "test_score": champion.test_score,
            "promotion_blockers": list(champion.promotion_blockers),
            "mainline_readiness": champion_mainline_readiness,
            "champion_selection": champion_selection,
        }
        promoted_profile = StrategyProfile.from_dict(
            champion.profile.to_dict()
            | {
                "source": "auto_optimizer",
                "promotion_metadata": champion_metadata,
            }
        )
        champion_file = output_dir / "champion_strategy_profile.json"
        promoted_profile.write_json(champion_file)
        champion_profile_path = str(champion_file.resolve())
        promoted_profile_payload = promoted_profile.to_dict()

        if champion.eligible_for_promotion and champion_mainline_ready and promote_path is not None:
            resolved_promote_path = _resolve_repo_path(promote_path)
            promoted_profile.write_json(resolved_promote_path)
            promoted_profile_path = str(resolved_promote_path)
            promotion_performed = True
        elif champion.eligible_for_promotion and not champion_mainline_ready:
            champion_selection["promotion_blocked_by_mainline_gate"] = True

    payload = build_auto_optimizer_report_payload(
        start_date=start_date,
        end_date=end_date,
        tickers=tickers,
        trade_dates=trade_dates,
        windows=windows,
        candidate_count=len(candidates),
        candidate_catalog_path=(
            None
            if resolved_candidate_catalog_path is None
            else str(resolved_candidate_catalog_path)
        ),
        ranking=ranking,
        diagnostics=diagnostics,
        champion=champion,
        champion_profile_path=champion_profile_path,
        promoted_profile_path=promoted_profile_path,
        promotion_performed=promotion_performed,
        promoted_profile_payload=promoted_profile_payload,
        candidate_payloads=candidate_payloads,
        champion_mainline_readiness=champion_mainline_readiness,
        champion_selection=champion_selection,
    )
    report_path = output_dir / "optimizer_report.json"
    report_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return {
        "report": payload,
        "report_path": str(report_path.resolve()),
        "output_dir": str(output_dir.resolve()),
        "champion_strategy_profile_path": champion_profile_path,
        "promoted_strategy_profile_path": promoted_profile_path,
    }




def run_shadow_once(
    *,
    tickers: list[str],
    trade_date: str,
    output_dir: Path,
    selected_analysts: list[str],
    fast_mode: bool,
    per_ticker_timeout_seconds: int,
    signal_max_concurrency: int | None = None,
    signal_mode: str = "hybrid",
    strategy_profile=None,
    strategy_profile_path: str | Path | None = None,
    adaptive_universe: bool | None = None,
    adaptive_universe_file: str | Path | None = None,
    adaptive_universe_target_size: int | None = None,
) -> dict:
    mode_spec = get_runtime_mode_spec("shadow")
    lifecycle = StrategyLifecycleRecorder(mode=mode_spec.name, trade_date=trade_date)
    gateway_registry = GatewayCapabilityRegistry()
    runtime: dict[str, object] = {}
    notifier = None
    strategy_runtime = {
        "profile": None,
        "profile_path": None,
        "graph_mode": "full",
        "selected_analysts": list(selected_analysts),
    }
    try:
        with lifecycle.stage(
            "initialize",
            requested_ticker_count=len(tickers),
            signal_mode=_normalize_shadow_signal_mode(signal_mode),
        ) as stage_metadata:
            runtime = _build_shadow_runtime(
                tickers=tickers,
                trade_date=trade_date,
                output_dir=output_dir,
                selected_analysts=selected_analysts,
                fast_mode=fast_mode,
                per_ticker_timeout_seconds=per_ticker_timeout_seconds,
                signal_max_concurrency=signal_max_concurrency,
                signal_mode=signal_mode,
                strategy_profile=strategy_profile,
                strategy_profile_path=strategy_profile_path,
                adaptive_universe=adaptive_universe,
                adaptive_universe_file=adaptive_universe_file,
                adaptive_universe_target_size=adaptive_universe_target_size,
            )
            notifier = runtime["notifier"]
            strategy_runtime = runtime.get("strategy_runtime") or strategy_runtime
            gateway_registry = _platform_build_shadow_gateway_registry(
                market_data_component=runtime.get("market_data_feed"),
                signal_provider=runtime.get("signal_provider"),
                learning_provider=runtime.get("learning_provider"),
            )
            stage_metadata["effective_ticker_count"] = len(runtime.get("effective_tickers") or [])
            stage_metadata["intent_count"] = len(runtime.get("intents") or [])

        with lifecycle.stage(
            "execute",
            generated_at=f"{trade_date}T09:00:00Z",
            measured_at=f"{trade_date}T09:31:00Z",
        ) as stage_metadata:
            shadow_service = runtime["shadow_service"]
            proposal_tickers = list(runtime.get("proposal_tickers") or tickers)
            intents = list(runtime.get("intents") or [])
            result, proposals, drifts = shadow_service.run_cycle(
                intents=intents,
                tickers=proposal_tickers,
                generated_at=f"{trade_date}T09:00:00Z",
                measured_at=f"{trade_date}T09:31:00Z",
            )
            stage_metadata["proposal_count"] = len(proposals)
            stage_metadata["drift_count"] = len(drifts)

        lifecycle.mark_skipped(
            "after_market",
            reason="shadow_once_completes_cycle_during_execute",
        )
        learning_provider = runtime.get("learning_provider")
        if learning_provider is not None:
            with lifecycle.stage("label_and_learn") as stage_metadata:
                learning_refresh = _refresh_learning_state(provider=learning_provider)
                stage_metadata["refresh_status"] = (learning_refresh or {}).get("status")
        else:
            learning_refresh = None
            lifecycle.mark_skipped(
                "label_and_learn",
                reason="learning_provider_unavailable",
            )

        batch = runtime["batch"]
        effective_signals = list(runtime.get("effective_signals") or list(getattr(batch, "signals", []) or []))
        normalized_signal_mode = runtime.get("signal_mode", _normalize_shadow_signal_mode(signal_mode))
        return {
            "status": "ok",
            "trade_date": trade_date,
            "result": result,
            "requested_tickers": list(runtime.get("requested_tickers") or tickers),
            "effective_tickers": list(runtime.get("effective_tickers") or tickers),
            "strategy_profile": (
                None
                if strategy_runtime["profile"] is None
                else strategy_runtime["profile"].to_dict()
            ),
            "strategy_profile_path": strategy_runtime["profile_path"],
            "graph_mode": strategy_runtime["graph_mode"],
            "signal_mode": normalized_signal_mode,
            "effective_selected_analysts": strategy_runtime["selected_analysts"],
            "signal_errors": batch.errors,
            "signal_sources": {signal.ticker: signal.metadata.get("source", "unknown") for signal in effective_signals},
            "signal_runtime": dict(runtime.get("signal_runtime") or {}),
            "learning_runtime": {
                **dict(runtime.get("learning_runtime") or {}),
                **({} if learning_refresh is None else {"refresh": learning_refresh}),
            },
            "learning_control_state": dict(runtime.get("learning_control_state") or {}),
            "cross_sectional_selection": dict(runtime.get("cross_sectional_selection") or {}),
            "adaptive_universe": dict(runtime.get("adaptive_universe") or {}),
            "adaptive_external_override": dict(runtime.get("adaptive_external_override") or {}),
            "signal_diagnostics_artifact_paths": dict(runtime.get("signal_diagnostics_artifact_paths") or {}),
            "runtime_contract": _platform_build_runtime_contract_payload(
                mode_spec=mode_spec,
                gateway_registry=gateway_registry,
                lifecycle=lifecycle,
            ),
            "runtime_error": None,
            "risk_runtime": dict(runtime.get("risk_runtime") or {}),
            "proposal_count": len(proposals),
            "drift_count": len(drifts),
            "notifier_messages": notifier.messages,
            "output_dir": str(output_dir),
        }
    except Exception as exc:
        if notifier is not None:
            notifier.error(str(exc))
        return {
            "status": "error",
            "trade_date": trade_date,
            "result": None,
            "signal_mode": runtime.get("signal_mode", _normalize_shadow_signal_mode(signal_mode)),
            "signal_errors": dict(getattr(runtime.get("batch"), "errors", {}) or {}),
            "signal_sources": {},
            "signal_runtime": dict(runtime.get("signal_runtime") or {}),
            "learning_runtime": dict(runtime.get("learning_runtime") or {}),
            "runtime_contract": _platform_build_runtime_contract_payload(
                mode_spec=mode_spec,
                gateway_registry=gateway_registry,
                lifecycle=lifecycle,
            ),
            "runtime_error": str(exc),
            "risk_runtime": dict(runtime.get("risk_runtime") or {}),
            "proposal_count": 0,
            "drift_count": 0,
            "signal_diagnostics_artifact_paths": dict(runtime.get("signal_diagnostics_artifact_paths") or {}),
            "notifier_messages": [] if notifier is None else notifier.messages,
            "output_dir": str(output_dir),
        }


def _build_shadow_runtime(
    *,
    tickers: list[str],
    trade_date: str,
    output_dir: Path,
    selected_analysts: list[str],
    fast_mode: bool,
    per_ticker_timeout_seconds: int,
    signal_max_concurrency: int | None = None,
    signal_mode: str = "hybrid",
    strategy_profile=None,
    strategy_profile_path: str | Path | None = None,
    adaptive_universe: bool | None = None,
    adaptive_universe_file: str | Path | None = None,
    adaptive_universe_target_size: int | None = None,
):
    from tradingagents.portfolio import AccountState, DeterministicAllocator
    from tradingagents.sim import MemoryNotifier
    from tradingagents.storage import ShadowStore
    from tradingagents.live import (
        ShadowLiveMonitor,
        ShadowLiveService,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    notifier = MemoryNotifier()
    shadow_store = ShadowStore(str(output_dir / "shadow.db"))
    feed = _build_shadow_market_data_feed_strict()

    shadow_service = ShadowLiveService(
        market_data_feed=feed,
        monitor=ShadowLiveMonitor(),
        shadow_store=shadow_store,
        notifier=notifier,
    )
    normalized_signal_mode = _normalize_shadow_signal_mode(signal_mode)
    current_date_runtime = _prepare_current_date_runtime(
        base_tickers=tickers,
        pinned_tickers=tickers,
        trade_date=trade_date,
        selected_analysts=selected_analysts,
        fast_mode=fast_mode,
        strategy_profile=strategy_profile,
        strategy_profile_path=strategy_profile_path,
        adaptive_universe=adaptive_universe,
        adaptive_universe_file=adaptive_universe_file,
        adaptive_universe_target_size=adaptive_universe_target_size,
    )
    strategy_runtime = current_date_runtime.strategy_runtime
    effective_tickers = current_date_runtime.effective_tickers
    adaptive_universe_summary = current_date_runtime.adaptive_universe_summary
    learning_provider = current_date_runtime.learning_provider
    if normalized_signal_mode == "fallback_only":
        provider = None
        batch = _build_fallback_only_shadow_batch(
            tickers=effective_tickers,
            trade_date=trade_date,
            historical_provider=learning_provider,
        )
    else:
        provider = _build_current_date_hybrid_signal_provider(
            tickers=effective_tickers,
            trade_date=trade_date,
            strategy_runtime=strategy_runtime,
            adaptive_universe_summary=adaptive_universe_summary,
            per_ticker_timeout_seconds=per_ticker_timeout_seconds,
            signal_max_concurrency=signal_max_concurrency,
        )
        batch = provider.signals_for_date(trade_date)
        learning_provider = _make_learning_historical_provider()
    learning_control_state = _build_learning_control_state(
        provider=learning_provider,
        trade_date=trade_date,
    )
    account = AccountState(cash=100_000.0)
    allocator = DeterministicAllocator(
        _apply_learning_risk_controls(
            strategy_runtime["allocator_config"],
            learning_control_state,
        )
    )
    signal_plan = _build_current_date_signal_plan(
        batch=batch,
        channel="shadow",
        trade_date=trade_date,
        output_dir=output_dir,
        requested_tickers=list(tickers),
        effective_tickers=effective_tickers,
        strategy_runtime=strategy_runtime,
        learning_provider=learning_provider,
        learning_control_state=learning_control_state,
        adaptive_universe_summary=adaptive_universe_summary,
        account=account,
        allocator=allocator,
        market_data_feed=feed,
        signal_mode=normalized_signal_mode,
    )

    return {
        "shadow_store": shadow_store,
        "shadow_service": shadow_service,
        "batch": batch,
        "signal_provider": provider,
        "market_data_feed": feed,
        "requested_tickers": list(tickers),
        "effective_tickers": effective_tickers,
        "effective_signals": signal_plan.effective_signals,
        "intents": signal_plan.final_intents,
        "notifier": notifier,
        "strategy_runtime": strategy_runtime,
        "signal_mode": normalized_signal_mode,
        "proposal_tickers": signal_plan.allocation_tickers,
        "learning_provider": learning_provider,
        "cross_sectional_selection": signal_plan.cross_sectional_selection,
        "adaptive_universe": adaptive_universe_summary,
        "adaptive_external_override": signal_plan.adaptive_external_override_summary,
        "signal_runtime": signal_plan.signal_runtime,
        "signal_diagnostics_artifact_paths": signal_plan.signal_diagnostics_artifact_paths,
        "allocation_diagnostics_artifact_paths": signal_plan.allocation_diagnostics_artifact_paths,
        "learning_runtime": signal_plan.learning_runtime,
        "learning_control_state": signal_plan.learning_control_state,
        "risk_runtime": signal_plan.risk_runtime,
    }


def run_shadow_capture(
    *,
    tickers: list[str],
    trade_date: str,
    output_dir: Path,
    selected_analysts: list[str],
    fast_mode: bool,
    per_ticker_timeout_seconds: int,
    signal_max_concurrency: int | None = None,
    signal_mode: str = "hybrid",
    generated_at: str | None = None,
    strategy_profile=None,
    strategy_profile_path: str | Path | None = None,
    adaptive_universe: bool | None = None,
    adaptive_universe_file: str | Path | None = None,
    adaptive_universe_target_size: int | None = None,
) -> dict:
    mode_spec = get_runtime_mode_spec("shadow")
    lifecycle = StrategyLifecycleRecorder(mode=mode_spec.name, trade_date=trade_date)
    gateway_registry = GatewayCapabilityRegistry()
    runtime: dict[str, object] = {}
    shadow_service = None
    batch = None
    effective_signals = []
    intents = []
    proposal_tickers = list(tickers)
    notifier = None
    strategy_runtime = {
        "profile": None,
        "profile_path": None,
        "graph_mode": "full",
        "selected_analysts": list(selected_analysts),
    }
    learning_provider = None
    generated_timestamp = generated_at or f"{trade_date}T09:00:00Z"
    artifact_path = output_dir / "shadow_capture_result.json"

    try:
        with lifecycle.stage(
            "initialize",
            requested_ticker_count=len(tickers),
            signal_mode=_normalize_shadow_signal_mode(signal_mode),
        ) as stage_metadata:
            runtime = _build_shadow_runtime(
                tickers=tickers,
                trade_date=trade_date,
                output_dir=output_dir,
                selected_analysts=selected_analysts,
                fast_mode=fast_mode,
                per_ticker_timeout_seconds=per_ticker_timeout_seconds,
                signal_max_concurrency=signal_max_concurrency,
                signal_mode=signal_mode,
                strategy_profile=strategy_profile,
                strategy_profile_path=strategy_profile_path,
                adaptive_universe=adaptive_universe,
                adaptive_universe_file=adaptive_universe_file,
                adaptive_universe_target_size=adaptive_universe_target_size,
            )
            shadow_service = runtime["shadow_service"]
            batch = runtime["batch"]
            effective_signals = runtime.get("effective_signals") or list(getattr(batch, "signals", []) or [])
            intents = list(runtime["intents"])
            proposal_tickers = list(runtime.get("proposal_tickers") or tickers)
            notifier = runtime["notifier"]
            strategy_runtime = runtime.get("strategy_runtime") or strategy_runtime
            learning_provider = runtime.get("learning_provider")
            gateway_registry = _platform_build_shadow_gateway_registry(
                market_data_component=runtime.get("market_data_feed"),
                signal_provider=runtime.get("signal_provider"),
                learning_provider=learning_provider,
            )
            stage_metadata["effective_ticker_count"] = len(runtime.get("effective_tickers") or proposal_tickers)
            stage_metadata["intent_count"] = len(intents)
            stage_metadata["signal_count"] = len(effective_signals)

        with lifecycle.stage("execute", generated_at=generated_timestamp) as stage_metadata:
            result, proposals = shadow_service.capture_proposals(
                intents=intents,
                tickers=proposal_tickers,
                generated_at=generated_timestamp,
            )
            stage_metadata["proposal_count"] = len(proposals)

        lifecycle.mark_skipped(
            "after_market",
            reason="shadow_capture_has_no_separate_after_market_phase",
        )
        if learning_provider is not None:
            with lifecycle.stage("label_and_learn") as stage_metadata:
                learning_refresh = _refresh_learning_state(provider=learning_provider)
                stage_metadata["refresh_status"] = (learning_refresh or {}).get("status")
        else:
            learning_refresh = None
            lifecycle.mark_skipped(
                "label_and_learn",
                reason="learning_provider_unavailable",
            )
        payload = {
            "status": "ok",
            "trade_date": trade_date,
            "generated_at": generated_timestamp,
            "proposal_count": len(proposals),
            "requested_tickers": list(runtime.get("requested_tickers") or tickers),
            "effective_tickers": list(runtime.get("effective_tickers") or proposal_tickers),
            "strategy_profile": (
                None
                if strategy_runtime["profile"] is None
                else strategy_runtime["profile"].to_dict()
            ),
            "strategy_profile_path": strategy_runtime["profile_path"],
            "graph_mode": strategy_runtime["graph_mode"],
            "signal_mode": runtime.get("signal_mode", _normalize_shadow_signal_mode(signal_mode)),
            "effective_selected_analysts": strategy_runtime["selected_analysts"],
            "signal_errors": batch.errors,
            "signal_sources": {signal.ticker: signal.metadata.get("source", "unknown") for signal in effective_signals},
            "signal_runtime": dict(runtime.get("signal_runtime") or {}),
            "learning_runtime": {
                **dict(runtime.get("learning_runtime") or {}),
                **({} if learning_refresh is None else {"refresh": learning_refresh}),
            },
            "adaptive_universe": dict(runtime.get("adaptive_universe") or {}),
            "signal_diagnostics_artifact_paths": dict(runtime.get("signal_diagnostics_artifact_paths") or {}),
            "risk_runtime": dict(runtime.get("risk_runtime") or {}),
            "runtime_contract": _platform_build_runtime_contract_payload(
                mode_spec=mode_spec,
                gateway_registry=gateway_registry,
                lifecycle=lifecycle,
            ),
            "result_path": str(artifact_path),
            "output_dir": str(output_dir),
            "notifier_messages": notifier.messages,
        }
        artifact_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        return payload
    except Exception as exc:
        if notifier is not None:
            notifier.error(str(exc))
        payload = {
            "status": "error",
            "trade_date": trade_date,
            "generated_at": generated_timestamp,
            "proposal_count": 0,
            "requested_tickers": list(runtime.get("requested_tickers") or tickers),
            "effective_tickers": list(runtime.get("effective_tickers") or tickers),
            "signal_mode": runtime.get("signal_mode", _normalize_shadow_signal_mode(signal_mode)),
            "signal_errors": {},
            "signal_sources": {},
            "signal_runtime": dict(runtime.get("signal_runtime") or {}),
            "learning_runtime": dict(runtime.get("learning_runtime") or {}),
            "adaptive_universe": dict(runtime.get("adaptive_universe") or {}),
            "signal_diagnostics_artifact_paths": dict(runtime.get("signal_diagnostics_artifact_paths") or {}),
            "risk_runtime": dict(runtime.get("risk_runtime") or {}),
            "runtime_contract": _platform_build_runtime_contract_payload(
                mode_spec=mode_spec,
                gateway_registry=gateway_registry,
                lifecycle=lifecycle,
            ),
            "runtime_error": str(exc),
            "result_path": str(artifact_path),
            "output_dir": str(output_dir),
            "notifier_messages": [] if notifier is None else notifier.messages,
        }
        artifact_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        return payload


def run_shadow_measure(
    *,
    output_dir: Path,
    generated_at: str,
    measured_at: str,
    tickers: list[str] | None = None,
    allow_latest_generated_at_fallback: bool = True,
) -> dict:
    from tradingagents.live import ShadowLiveMonitor, ShadowLiveService, summarize_drift
    from tradingagents.sim import MemoryNotifier
    from tradingagents.storage import ShadowStore

    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = output_dir / "shadow_measure_result.json"
    notifier = MemoryNotifier()
    shadow_store = ShadowStore(str(output_dir / "shadow.db"))
    feed = _build_shadow_market_data_feed_strict()

    shadow_service = ShadowLiveService(
        market_data_feed=feed,
        monitor=ShadowLiveMonitor(),
        shadow_store=shadow_store,
        notifier=notifier,
    )
    requested_generated_at = generated_at
    capture_result_path = output_dir / "shadow_capture_result.json"
    capture_payload = _load_json_payload(capture_result_path)
    if not tickers:
        saved = shadow_store.load_proposals_for_generated_at(generated_at)
        if not saved and allow_latest_generated_at_fallback:
            latest_generated_at = shadow_store.load_latest_generated_at()
            if latest_generated_at and latest_generated_at != generated_at:
                notifier.info(
                    "No proposals matched requested generated_at; "
                    f"falling back to latest batch {latest_generated_at}."
                )
                generated_at = latest_generated_at
                saved = shadow_store.load_proposals_for_generated_at(generated_at)
        if not saved:
            capture_generated_at = str(capture_payload.get("generated_at", "") or "")
            capture_status = str(capture_payload.get("status", "") or "")
            capture_proposal_count = int(capture_payload.get("proposal_count", 0) or 0)
            if (
                capture_status == "ok"
                and capture_generated_at == requested_generated_at
                and capture_proposal_count == 0
            ):
                drift_summary = summarize_drift([])
                payload = {
                    "status": "ok",
                    "generated_at": generated_at,
                    "requested_generated_at": requested_generated_at,
                    "measured_at": measured_at,
                    "ticker_count": 0,
                    "drift_count": 0,
                    "proposal_count": 0,
                    "no_proposal_batch": True,
                    "drift_summary": drift_summary.__dict__,
                    "result_path": str(artifact_path),
                    "output_dir": str(output_dir),
                    "notifier_messages": notifier.messages,
                }
                artifact_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
                return payload
            raise RuntimeError(
                f"No shadow proposals found for generated_at={requested_generated_at}."
            )
        tickers = [item["ticker"] for item in saved]
    tickers = list(dict.fromkeys([ticker.strip().upper() for ticker in (tickers or []) if ticker.strip()]))
    drifts = shadow_service.measure_saved_drifts(
        generated_at=generated_at,
        tickers=tickers,
        measured_at=measured_at,
    )
    drift_summary = summarize_drift(drifts)
    payload = {
        "status": "ok",
        "generated_at": generated_at,
        "requested_generated_at": requested_generated_at,
        "measured_at": measured_at,
        "ticker_count": len(tickers),
        "drift_count": len(drifts),
        "proposal_count": len(tickers),
        "no_proposal_batch": False,
        "drift_summary": drift_summary.__dict__,
        "result_path": str(artifact_path),
        "output_dir": str(output_dir),
        "notifier_messages": notifier.messages,
    }
    artifact_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return payload


def run_shadow_summary(
    *,
    shadow_db_path: Path,
    output_path: Path | None = None,
    recent_days: int | None = None,
    reference_time_utc: dt.datetime | None = None,
) -> dict:
    from tradingagents.live import DriftRecord, summarize_drift
    from tradingagents.signals import OrderSide
    from tradingagents.storage import ShadowStore

    shadow_store = ShadowStore(str(shadow_db_path))
    proposals = shadow_store.load_proposals()
    measured_at_from = None
    if recent_days is not None and recent_days > 0:
        reference_time_utc = reference_time_utc or dt.datetime.now(dt.timezone.utc)
        measured_at_from = (
            reference_time_utc - dt.timedelta(days=int(recent_days))
        ).strftime("%Y-%m-%dT%H:%M:%SZ")
    drifts = _filter_shadow_drifts_to_same_market_date(
        shadow_store.load_drifts(measured_at_from=measured_at_from)
    )
    generated_at_values = sorted({item["generated_at"] for item in proposals})
    measured_at_values = sorted({item["measured_at"] for item in drifts})
    drift_summary = summarize_drift(
        [
            DriftRecord(
                ticker=item["ticker"],
                side=OrderSide(item["side"]),
                measured_at=item["measured_at"],
                expected_price=float(item["expected_price"]),
                observed_price=float(item["observed_price"]),
                raw_drift_bps=float(item["raw_drift_bps"]),
                adverse_drift_bps=float(item["adverse_drift_bps"]),
                generated_at=item.get("generated_at"),
            )
            for item in drifts
        ]
    )
    payload = {
        "shadow_db_path": str(shadow_db_path),
        "proposal_count": len(proposals),
        "drift_count": len(drifts),
        "generated_at_count": len(generated_at_values),
        "measured_at_count": len(measured_at_values),
        "latest_generated_at": None if not generated_at_values else generated_at_values[-1],
        "latest_measured_at": None if not measured_at_values else measured_at_values[-1],
        "recent_days": recent_days,
        "drift_summary": drift_summary.__dict__,
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return payload


def run_shadow_cycle(
    *,
    tickers: list[str],
    trade_date: str,
    output_dir: Path,
    selected_analysts: list[str],
    fast_mode: bool,
    per_ticker_timeout_seconds: int,
    signal_max_concurrency: int | None = None,
    signal_mode: str = "hybrid",
    generated_at: str | None = None,
    measured_at: str | None = None,
    allow_latest_generated_at_fallback: bool = True,
    strategy_profile=None,
    strategy_profile_path: str | Path | None = None,
    adaptive_universe: bool | None = None,
    adaptive_universe_file: str | Path | None = None,
    adaptive_universe_target_size: int | None = None,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = output_dir / "shadow_cycle_result.json"

    if generated_at:
        measure_result = run_shadow_measure(
            output_dir=output_dir,
            generated_at=generated_at,
            measured_at=measured_at or f"{trade_date}T09:31:00Z",
            tickers=tickers or None,
            allow_latest_generated_at_fallback=allow_latest_generated_at_fallback,
        )
        payload = {
            "status": measure_result.get("status", "ok"),
            "mode": "measure",
            "trade_date": trade_date,
            "signal_mode": _normalize_shadow_signal_mode(signal_mode),
            "generated_at": generated_at,
            "measured_at": measured_at or f"{trade_date}T09:31:00Z",
            "result_path": str(artifact_path),
            "output_dir": str(output_dir),
            "measure_result": measure_result,
        }
        artifact_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        _append_shadow_cycle_journal(output_dir=output_dir, payload=payload)
        return payload

    capture_result = run_shadow_capture(
        tickers=tickers,
        trade_date=trade_date,
        output_dir=output_dir,
        selected_analysts=selected_analysts,
        fast_mode=fast_mode,
        per_ticker_timeout_seconds=per_ticker_timeout_seconds,
        signal_max_concurrency=signal_max_concurrency,
        signal_mode=signal_mode,
        generated_at=generated_at,
        strategy_profile=strategy_profile,
        strategy_profile_path=strategy_profile_path,
        adaptive_universe=adaptive_universe,
        adaptive_universe_file=adaptive_universe_file,
        adaptive_universe_target_size=adaptive_universe_target_size,
    )
    payload = {
        "status": capture_result.get("status", "ok"),
        "mode": "capture",
        "trade_date": trade_date,
        "signal_mode": capture_result.get("signal_mode", _normalize_shadow_signal_mode(signal_mode)),
        "generated_at": capture_result.get("generated_at"),
        "result_path": str(artifact_path),
        "output_dir": str(output_dir),
        "capture_result": capture_result,
    }
    artifact_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    _append_shadow_cycle_journal(output_dir=output_dir, payload=payload)
    return payload


def _append_shadow_cycle_journal(*, output_dir: Path, payload: dict) -> None:
    journal_path = output_dir / "shadow_cycle_journal.jsonl"
    entry = {
        "recorded_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        **payload,
    }
    with journal_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, sort_keys=True) + "\n")


def _resolve_live_approval_request_context(
    *,
    approval_queue_path: Path | None = None,
    live_smoke_result_path: Path | None = None,
    request_id: str | None = None,
) -> tuple[Path, str]:
    result_payload = _load_json_payload(live_smoke_result_path) if live_smoke_result_path else {}

    resolved_queue_path = approval_queue_path
    if resolved_queue_path is None:
        queue_value = str(result_payload.get("approval_queue_path", "") or "").strip()
        if queue_value:
            resolved_queue_path = Path(queue_value)
    if resolved_queue_path is None:
        raise ValueError("approval_queue_path or live_smoke_result_path with approval_queue_path is required.")

    resolved_request_id = str(request_id or "").strip()
    if not resolved_request_id:
        resolved_request_id = str(result_payload.get("approval_request_id", "") or "").strip()
    if not resolved_request_id:
        raise ValueError("request_id or live_smoke_result_path with approval_request_id is required.")

    return resolved_queue_path, resolved_request_id


def sync_live_smoke_approval_status(
    *,
    live_smoke_result_path: Path,
    approval_queue_path: Path | None = None,
    request_id: str | None = None,
) -> dict[str, object]:
    if not live_smoke_result_path.exists():
        raise FileNotFoundError(f"live_smoke_result_path does not exist: {live_smoke_result_path}")

    result_payload = _load_json_payload(live_smoke_result_path)
    resolved_queue_path, resolved_request_id = _resolve_live_approval_request_context(
        approval_queue_path=approval_queue_path,
        live_smoke_result_path=live_smoke_result_path,
        request_id=request_id,
    )
    previous_status = result_payload.get("approval_status")
    resolved_status = resolve_approval_status(
        str(resolved_queue_path),
        resolved_request_id,
        fallback_status=str(previous_status or "") or None,
    )
    result_payload["approval_queue_path"] = str(resolved_queue_path)
    result_payload["approval_request_id"] = resolved_request_id
    result_payload["approval_status"] = resolved_status
    result_payload["approval_status_synced_at_utc"] = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    live_smoke_result_path.parent.mkdir(parents=True, exist_ok=True)
    live_smoke_result_path.write_text(json.dumps(result_payload, indent=2, sort_keys=True), encoding="utf-8")
    return {
        "live_smoke_result_path": str(live_smoke_result_path.resolve()),
        "approval_queue_path": str(resolved_queue_path),
        "request_id": resolved_request_id,
        "previous_status": previous_status,
        "status": resolved_status,
        "changed": previous_status != resolved_status,
    }


def _transition_live_approval_request(
    *,
    action: str,
    approval_queue_path: Path | None = None,
    live_smoke_result_path: Path | None = None,
    request_id: str | None = None,
    notes: str = "",
    audit_log_path: Path | None = None,
) -> dict[str, object]:
    from tradingagents.live import ManualApprovalQueue

    resolved_queue_path, resolved_request_id = _resolve_live_approval_request_context(
        approval_queue_path=approval_queue_path,
        live_smoke_result_path=live_smoke_result_path,
        request_id=request_id,
    )
    queue = ManualApprovalQueue(str(resolved_queue_path))
    current = queue.get(resolved_request_id)
    if current.status != "pending":
        raise ValueError(
            f"Only pending approval requests can be manually {action}. Current status: {current.status}"
        )
    if action == "approve":
        updated = queue.approve(resolved_request_id, notes=notes)
        audit_action = "approve_pending_request"
    elif action == "reject":
        updated = queue.reject(resolved_request_id, notes=notes)
        audit_action = "reject_pending_request"
    else:
        raise ValueError(f"Unsupported approval action: {action}")

    result = {
        "approval_queue_path": str(resolved_queue_path),
        "request_id": resolved_request_id,
        "previous_status": current.status,
        "status": updated.status,
        "notes": updated.notes,
        "order_count": len(updated.orders),
        "submission_record_count": len(updated.submission_records),
        "submission_records": list(updated.submission_records),
        "last_error": updated.last_error,
    }
    result["audit_log_path"] = _append_live_approval_recovery_audit(
        action=audit_action,
        payload=result,
        audit_log_path=audit_log_path,
    )
    if live_smoke_result_path is not None:
        result["live_smoke_sync"] = sync_live_smoke_approval_status(
            live_smoke_result_path=live_smoke_result_path,
            approval_queue_path=resolved_queue_path,
            request_id=resolved_request_id,
        )
    return result


def approve_live_approval_request(
    *,
    approval_queue_path: Path | None = None,
    live_smoke_result_path: Path | None = None,
    request_id: str | None = None,
    notes: str = "operator_approved_pending_request",
    audit_log_path: Path | None = None,
) -> dict[str, object]:
    return _transition_live_approval_request(
        action="approve",
        approval_queue_path=approval_queue_path,
        live_smoke_result_path=live_smoke_result_path,
        request_id=request_id,
        notes=notes,
        audit_log_path=audit_log_path,
    )


def reject_live_approval_request(
    *,
    approval_queue_path: Path | None = None,
    live_smoke_result_path: Path | None = None,
    request_id: str | None = None,
    notes: str = "operator_rejected_pending_request",
    audit_log_path: Path | None = None,
) -> dict[str, object]:
    return _transition_live_approval_request(
        action="reject",
        approval_queue_path=approval_queue_path,
        live_smoke_result_path=live_smoke_result_path,
        request_id=request_id,
        notes=notes,
        audit_log_path=audit_log_path,
    )


def confirm_live_submission_failure(
    *,
    approval_queue_path: Path | None = None,
    live_smoke_result_path: Path | None = None,
    request_id: str | None = None,
    notes: str = "operator_confirmed_after_broker_check",
    audit_log_path: Path | None = None,
) -> dict[str, object]:
    from tradingagents.live import ManualApprovalQueue

    resolved_queue_path, resolved_request_id = _resolve_live_approval_request_context(
        approval_queue_path=approval_queue_path,
        live_smoke_result_path=live_smoke_result_path,
        request_id=request_id,
    )
    queue = ManualApprovalQueue(str(resolved_queue_path))
    updated = queue.confirm_submission_after_failure(
        resolved_request_id,
        notes=notes,
    )
    result = {
        "approval_queue_path": str(resolved_queue_path),
        "request_id": resolved_request_id,
        "status": updated.status,
        "notes": updated.notes,
        "order_count": len(updated.orders),
        "submission_record_count": len(updated.submission_records),
        "submission_records": list(updated.submission_records),
        "last_error": updated.last_error,
    }
    result["audit_log_path"] = _append_live_approval_recovery_audit(
        action="confirm_submission_failed",
        payload=result,
        audit_log_path=audit_log_path,
    )
    if live_smoke_result_path is not None:
        result["live_smoke_sync"] = sync_live_smoke_approval_status(
            live_smoke_result_path=live_smoke_result_path,
            approval_queue_path=resolved_queue_path,
            request_id=resolved_request_id,
        )
    return result


def reopen_live_submission_failure(
    *,
    approval_queue_path: Path | None = None,
    live_smoke_result_path: Path | None = None,
    request_id: str | None = None,
    retry_tickers: list[str] | None = None,
    notes: str = "reopened_after_submission_failure",
    audit_log_path: Path | None = None,
) -> dict[str, object]:
    from tradingagents.live import ManualApprovalQueue

    resolved_queue_path, resolved_request_id = _resolve_live_approval_request_context(
        approval_queue_path=approval_queue_path,
        live_smoke_result_path=live_smoke_result_path,
        request_id=request_id,
    )
    queue = ManualApprovalQueue(str(resolved_queue_path))
    updated = queue.reopen_submission_failed(
        resolved_request_id,
        retry_tickers=retry_tickers,
        notes=notes,
    )
    result = {
        "approval_queue_path": str(resolved_queue_path),
        "request_id": resolved_request_id,
        "status": updated.status,
        "notes": updated.notes,
        "order_count": len(updated.orders),
        "retry_tickers": [order.get("ticker") for order in updated.orders],
        "submission_record_count": len(updated.submission_records),
        "submission_records": list(updated.submission_records),
        "last_error": updated.last_error,
    }
    result["audit_log_path"] = _append_live_approval_recovery_audit(
        action="reopen_submission_failed",
        payload=result,
        audit_log_path=audit_log_path,
    )
    if live_smoke_result_path is not None:
        result["live_smoke_sync"] = sync_live_smoke_approval_status(
            live_smoke_result_path=live_smoke_result_path,
            approval_queue_path=resolved_queue_path,
            request_id=resolved_request_id,
        )
    return result


def _append_live_approval_recovery_audit(
    *,
    action: str,
    payload: dict[str, object],
    audit_log_path: Path | None = None,
) -> str:
    resolved_path = (audit_log_path or _default_live_approval_recovery_log_path()).resolve()
    resolved_path.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "recorded_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "action": str(action),
        **dict(payload),
    }
    with resolved_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, sort_keys=True) + "\n")
    return str(resolved_path)


def run_live_smoke(
    *,
    tickers: list[str],
    trade_date: str,
    output_dir: Path,
    selected_analysts: list[str],
    fast_mode: bool,
    per_ticker_timeout_seconds: int,
    signal_max_concurrency: int | None = None,
    paper: bool = True,
    broker_base_url: str | None = None,
    auto_approve: bool = False,
    submit_approved: bool = False,
    mark_checklist_ready: bool = False,
    use_real_orders: bool = False,
    approval_queue_path: Path | None = None,
    checklist_path: Path | None = None,
    readiness_report_path: Path | None = None,
    strategy_profile=None,
    strategy_profile_path: str | Path | None = None,
    adaptive_universe: bool | None = None,
    adaptive_universe_file: str | Path | None = None,
    adaptive_universe_target_size: int | None = None,
) -> dict:
    from tradingagents.portfolio import DeterministicAllocator
    from tradingagents.sim import MemoryNotifier
    from tradingagents.live import (
        AlpacaLiveMarketDataFeed,
        AlpacaReadOnlyBroker,
        ManualApprovalQueue,
        build_account_state_from_broker_snapshot,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    notifier = MemoryNotifier()
    artifact_path = output_dir / "live_smoke_result.json"
    queue_path = approval_queue_path or (output_dir / "approval" / "queue.json")
    checklist_file = checklist_path or (output_dir / "live_checklist.json")
    signal_errors: dict[str, str] = {}
    signal_sources: dict[str, str] = {}
    signal_runtime: dict[str, object] = {}
    risk_runtime: dict[str, object] = {}
    learning_runtime: dict[str, object] = {}
    learning_control_state: dict[str, object] = {}
    kill_switch_state: dict[str, object] = {}
    live_mode_override: dict[str, object] = {}
    signal_diagnostics_artifact_paths: dict[str, str] = {}
    allocation_diagnostics_artifact_paths: dict[str, str] = {}
    mode_spec = get_runtime_mode_spec("live_submit" if use_real_orders else "live_smoke")
    lifecycle = StrategyLifecycleRecorder(mode=mode_spec.name, trade_date=trade_date)
    gateway_registry = GatewayCapabilityRegistry()
    strategy_runtime: dict[str, object] | None = None
    learning_source_artifact_paths: dict[str, object] = {}
    adaptive_universe_summary: dict[str, object] = {}
    broker = None
    feed = None
    provider = None
    approval_queue = None
    execution_adapter = None

    try:
        with lifecycle.stage(
            "initialize",
            requested_ticker_count=len(tickers),
            use_real_orders=use_real_orders,
        ) as stage_metadata:
            broker = AlpacaReadOnlyBroker(
                api_key=os.getenv("APCA_API_KEY_ID", ""),
                secret_key=os.getenv("APCA_API_SECRET_KEY", ""),
                paper=paper,
                base_url=broker_base_url,
            )
            feed = AlpacaLiveMarketDataFeed(
                api_key=os.getenv("APCA_API_KEY_ID"),
                secret_key=os.getenv("APCA_API_SECRET_KEY"),
            )

            broker_snapshot = broker.get_account_snapshot()
            broker_positions = broker.get_positions()
            effective_tickers = list(
                dict.fromkeys(
                    [
                        *tickers,
                        *[
                            str(item.get("ticker", "")).strip().upper()
                            for item in broker_positions
                            if str(item.get("ticker", "")).strip()
                        ],
                    ]
                )
            )
            quotes = feed.get_quotes(effective_tickers)
            account, account_sync = build_account_state_from_broker_snapshot(
                broker_snapshot,
                broker_positions,
                quotes=quotes,
                position_metadata_by_ticker={
                    str(item.get("ticker", "")).strip().upper(): dict(
                        item.get("metadata", {}) or {}
                    )
                    for item in broker_positions
                    if str(item.get("ticker", "")).strip()
                },
                as_of=f"{trade_date}T09:00:00Z",
            )
            strategy_runtime = _resolve_strategy_runtime(
                tickers=effective_tickers,
                selected_analysts=selected_analysts,
                fast_mode=fast_mode,
                strategy_profile=strategy_profile,
                strategy_profile_path=strategy_profile_path,
            )
            learning_source_artifact_paths = _learning_artifact_paths()
            current_date_runtime = _prepare_current_date_runtime(
                base_tickers=effective_tickers,
                pinned_tickers=effective_tickers,
                trade_date=trade_date,
                selected_analysts=selected_analysts,
                fast_mode=fast_mode,
                strategy_profile=strategy_runtime["profile"],
                strategy_profile_path=strategy_runtime["profile_path"],
                adaptive_universe=adaptive_universe,
                adaptive_universe_file=adaptive_universe_file,
                adaptive_universe_target_size=adaptive_universe_target_size,
                experience_db_path=learning_source_artifact_paths["experience_db_path"],
                meta_model_path=learning_source_artifact_paths["meta_model_path"],
            )
            strategy_runtime = current_date_runtime.strategy_runtime
            effective_tickers = current_date_runtime.effective_tickers
            adaptive_universe_summary = current_date_runtime.adaptive_universe_summary
            learning_provider = current_date_runtime.learning_provider
            learning_control_state = current_date_runtime.learning_control_state
            kill_switch_state = _build_learning_kill_switch_state(learning_control_state)
            live_mode_override = _load_live_mode_override(trade_date=trade_date)
            kill_switch_state = _merge_live_mode_override_into_kill_switch(
                kill_switch_state,
                live_mode_override,
            )

            checklist = _load_or_create_live_checklist(
                checklist_path=checklist_file,
                mark_ready=mark_checklist_ready,
            )
            readiness_gate = _apply_readiness_gate_to_checklist(
                checklist,
                readiness_report_path=readiness_report_path,
            )
            if use_real_orders:
                readiness_gate = _enforce_real_order_readiness_gate(
                    checklist,
                    readiness_gate,
                )
                readiness_gate = _apply_learning_alert_gate(
                    readiness_gate,
                    learning_control_state,
            )
            checklist.write_json(str(checklist_file))
            approval_queue = ManualApprovalQueue(str(queue_path))
            provider = _build_current_date_hybrid_signal_provider(
                tickers=effective_tickers,
                trade_date=trade_date,
                strategy_runtime=strategy_runtime,
                adaptive_universe_summary=adaptive_universe_summary,
                per_ticker_timeout_seconds=per_ticker_timeout_seconds,
                signal_max_concurrency=signal_max_concurrency,
            )
            stage_metadata["effective_ticker_count"] = len(effective_tickers)
            stage_metadata["adaptive_universe_enabled"] = bool(adaptive_universe_summary.get("enabled"))
            stage_metadata["checklist_enabled"] = readiness_report_path is not None

        with lifecycle.stage("generate_signals") as stage_metadata:
            batch = provider.signals_for_date(trade_date)
            stage_metadata["signal_count"] = len(getattr(batch, "signals", []) or [])
            stage_metadata["error_count"] = len(getattr(batch, "errors", {}) or {})
        with lifecycle.stage("risk_check") as stage_metadata:
            kill_switch_state = _merge_live_mode_override_into_kill_switch(
                _build_learning_kill_switch_state(learning_control_state),
                live_mode_override,
            )
            effective_kill_switch_state = (
                kill_switch_state
                if use_real_orders
                else {**dict(kill_switch_state), "active": False}
            )
            allocator = DeterministicAllocator(
                _apply_learning_risk_controls(
                    strategy_runtime["allocator_config"],
                    learning_control_state,
                )
            )
            signal_plan = _build_current_date_signal_plan(
                batch=batch,
                channel="live_smoke",
                trade_date=trade_date,
                output_dir=output_dir,
                requested_tickers=list(tickers),
                effective_tickers=effective_tickers,
                strategy_runtime=strategy_runtime,
                learning_provider=learning_provider,
                learning_control_state=learning_control_state,
                adaptive_universe_summary=adaptive_universe_summary,
                account=account,
                allocator=allocator,
                market_data_feed=feed,
                quote_seed=quotes,
                current_weights_provider=lambda prices: _current_account_weights(account, prices),
                kill_switch_state=effective_kill_switch_state,
            )
            effective_signals = signal_plan.effective_signals
            learning_runtime = signal_plan.learning_runtime
            learning_control_state = signal_plan.learning_control_state
            signal_errors = signal_plan.signal_errors
            signal_sources = signal_plan.signal_sources
            signal_runtime = signal_plan.signal_runtime
            signal_diagnostics_artifact_paths = signal_plan.signal_diagnostics_artifact_paths
            allocation_diagnostics_artifact_paths = signal_plan.allocation_diagnostics_artifact_paths
            risk_runtime = signal_plan.risk_runtime
            risk_runtime["kill_switch_active"] = bool(kill_switch_state.get("active"))
            risk_runtime["kill_switch_reasons"] = kill_switch_state.get("reasons")
            execution_profiles_by_ticker = dict(signal_runtime.get("execution_profiles_by_ticker", {}) or {})
            cross_sectional_selection = dict(signal_plan.cross_sectional_selection or {})
            quotes = signal_plan.quotes
            final_intents = signal_plan.final_intents
            stage_metadata["effective_signal_count"] = len(effective_signals)
            stage_metadata["final_intent_count"] = len(final_intents)
        if kill_switch_state.get("active"):
            readiness_gate = {
                **readiness_gate,
                "passed": False if readiness_gate.get("passed") is not False else False,
                "required_for_real_orders": True,
                "real_order_submission_allowed": False,
                "kill_switch_active": True,
                "failed_checks": [
                    *list(readiness_gate.get("failed_checks", []) or []),
                    "learning_kill_switch",
                ],
            }
        projected_account = _project_account_state_for_reconciliation(
            account=account,
            intents=final_intents,
            prices=signal_plan.decision_prices,
            as_of=f"{trade_date}T09:31:00Z",
        )

        with lifecycle.stage("execute", auto_approve=auto_approve, submit_approved=submit_approved) as stage_metadata:
            execution_bundle = _execute_live_smoke_flow(
                trade_date=trade_date,
                output_dir=output_dir,
                final_intents=final_intents,
                auto_approve=auto_approve,
                submit_approved=submit_approved,
                use_real_orders=use_real_orders,
                paper=paper,
                broker_base_url=broker_base_url,
                checklist=checklist,
                approval_queue=approval_queue,
                readiness_gate=readiness_gate,
                broker=broker,
                market_data_feed=feed,
                signal_provider=provider,
                learning_provider=learning_provider,
                effective_signals=effective_signals,
                signal_sources=signal_sources,
                signal_errors=signal_errors,
                execution_profiles_by_ticker=execution_profiles_by_ticker,
                cross_sectional_selection=cross_sectional_selection,
                adaptive_universe_summary=adaptive_universe_summary,
                learning_runtime=learning_runtime,
                learning_control_state=learning_control_state,
                kill_switch_state=kill_switch_state,
                live_mode_override=live_mode_override,
                broker_snapshot=broker_snapshot,
                broker_positions=broker_positions,
                account=account,
                projected_account=projected_account,
                signal_runtime=signal_runtime,
                risk_runtime=risk_runtime,
            )
            gateway_registry = execution_bundle.gateway_registry
            watchlist_summary = execution_bundle.watchlist_summary
            watchlist_artifact_paths = execution_bundle.watchlist_artifact_paths
            reconciliation_summary = execution_bundle.reconciliation_summary
            reconciliation_artifact_paths = execution_bundle.reconciliation_artifact_paths
            operator_artifact_paths = execution_bundle.operator_artifact_paths
            approval_request_id = execution_bundle.approval_request_id
            approval_status = execution_bundle.approval_status
            order_count = execution_bundle.order_count
            orders = execution_bundle.orders
            submission = execution_bundle.submission
            stage_metadata["approval_status"] = approval_status
            stage_metadata["order_count"] = order_count

        lifecycle.mark_skipped(
            "after_market",
            reason="live_smoke_operator_artifacts_written_during_execute",
        )
        with lifecycle.stage("label_and_learn") as stage_metadata:
            learning_status = build_learning_status(
                experience_db_path=learning_source_artifact_paths["experience_db_path"],
                meta_model_path=learning_source_artifact_paths["meta_model_path"],
            )
            learning_refresh = _refresh_learning_state(provider=learning_provider)
            learning_artifact_paths = write_learning_snapshot_artifacts(
                output_dir=output_dir,
                learning_status=learning_status,
                learning_runtime={
                    **learning_runtime,
                    "refresh": learning_refresh,
                },
                learning_control_state=learning_control_state,
                kill_switch_state=kill_switch_state,
                trade_date=trade_date,
            )
            stage_metadata["refresh_status"] = (learning_refresh or {}).get("status")

        result = {
            "status": "ok",
            "trade_date": trade_date,
            "paper": paper,
            "requested_tickers": tickers,
            "effective_tickers": effective_tickers,
            "adaptive_universe": adaptive_universe_summary,
            "broker_snapshot": broker_snapshot,
            "broker_positions": broker_positions,
            "quotes": quotes,
            "account_sync": account_sync.to_dict(),
            "strategy_profile": (
                None
                if strategy_runtime["profile"] is None
                else strategy_runtime["profile"].to_dict()
            ),
            "strategy_profile_path": strategy_runtime["profile_path"],
            "graph_mode": strategy_runtime["graph_mode"],
            "effective_selected_analysts": strategy_runtime["selected_analysts"],
            "account_state": {
                "cash": account.cash,
                "market_value": account.market_value,
                "nav": account.nav,
                "position_count": len(account.positions),
            },
            "signal_errors": signal_errors,
            "signal_sources": signal_sources,
            "signal_runtime": signal_runtime,
            "signal_diagnostics_artifact_paths": signal_diagnostics_artifact_paths,
            "allocation_diagnostics_artifact_paths": allocation_diagnostics_artifact_paths,
            "learning_source_artifact_paths": learning_source_artifact_paths,
            "learning_runtime": {
                **learning_runtime,
                "refresh": learning_refresh,
            },
            "learning_control_state": learning_control_state,
            "kill_switch_state": kill_switch_state,
            "live_mode_override": live_mode_override,
            "learning_artifact_paths": learning_artifact_paths,
            "watchlist_summary": watchlist_summary,
            "watchlist_artifact_paths": watchlist_artifact_paths,
            "reconciliation_summary": reconciliation_summary,
            "reconciliation_artifact_paths": reconciliation_artifact_paths,
            "operator_artifact_paths": operator_artifact_paths,
            "readiness_gate": readiness_gate,
            "risk_runtime": risk_runtime,
            "approval_queue_path": str(queue_path),
            "checklist_path": str(checklist_file),
            "approval_request_id": approval_request_id,
            "approval_status": approval_status,
            "order_count": order_count,
            "orders": orders,
            "submission": submission,
            "runtime_contract": _platform_build_runtime_contract_payload(
                mode_spec=mode_spec,
                gateway_registry=gateway_registry,
                lifecycle=lifecycle,
            ),
            "runtime_error": None,
            "notifier_messages": notifier.messages,
            "result_path": str(artifact_path),
            "output_dir": str(output_dir),
        }
        artifact_path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
        return result
    except Exception as exc:
        notifier.error(str(exc))
        result = {
            "status": "error",
            "trade_date": trade_date,
            "paper": paper,
            "requested_tickers": tickers,
            "effective_tickers": tickers,
            "signal_errors": signal_errors,
            "signal_sources": signal_sources,
            "signal_runtime": signal_runtime,
            "signal_diagnostics_artifact_paths": signal_diagnostics_artifact_paths,
            "allocation_diagnostics_artifact_paths": allocation_diagnostics_artifact_paths,
            "learning_runtime": learning_runtime,
            "learning_control_state": learning_control_state,
            "kill_switch_state": kill_switch_state,
            "live_mode_override": live_mode_override,
            "learning_artifact_paths": {},
            "watchlist_summary": {
                "ticker_count": len(tickers),
                "signal_count": 0,
                "error_count": len(signal_errors),
                "rating_counts": {},
                "source_counts": {},
                "actionable_tickers": [],
                "no_action_tickers": [],
                "order_count": 0,
                "order_tickers": [],
                "rows": [],
                "top_conviction": [],
                "slowest_tickers": [],
            },
            "watchlist_artifact_paths": {},
            "reconciliation_summary": {
                "status": "unknown",
                "anomaly_flags": [],
                "account_snapshot_difference": {},
                "position_differences": [],
                "broker_position_count": 0,
                "internal_position_count": 0,
            },
            "reconciliation_artifact_paths": {},
            "operator_artifact_paths": {},
            "readiness_gate": {
                "enabled": readiness_report_path is not None,
                "path": None if readiness_report_path is None else str(readiness_report_path),
                "passed": None,
            },
            "risk_runtime": risk_runtime,
            "approval_queue_path": str(queue_path),
            "checklist_path": str(checklist_file),
            "approval_request_id": None,
            "approval_status": None,
            "order_count": 0,
            "orders": [],
            "submission": None,
            "runtime_contract": _platform_build_runtime_contract_payload(
                mode_spec=mode_spec,
                gateway_registry=gateway_registry,
                lifecycle=lifecycle,
            ),
            "runtime_error": str(exc),
            "notifier_messages": notifier.messages,
            "result_path": str(artifact_path),
            "output_dir": str(output_dir),
        }
        artifact_path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
        return result
