from __future__ import annotations

from contextlib import closing
import datetime as dt
import json
import os
import sqlite3
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from tradingagents.live.approval import resolve_approval_status


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _read_recent_jsonl(path: Path, *, limit: int = 12) -> list[dict]:
    if not path.exists():
        return []
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            rows.append(payload)
    return rows[-limit:]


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


def _resolve_repo_path(repo_root: Path, raw_path: str | None, default_path: str) -> Path:
    candidate = Path(raw_path or default_path)
    if candidate.is_absolute():
        return candidate
    return (repo_root / candidate).resolve()


def _resolve_preferred_repo_path(repo_root: Path, *raw_paths: str | None, default_path: str) -> Path:
    for raw_path in raw_paths:
        if raw_path and str(raw_path).strip():
            return _resolve_repo_path(repo_root, str(raw_path).strip(), default_path)
    return _resolve_repo_path(repo_root, None, default_path)


def _resolve_live_smoke_approval_status(repo_root: Path, live_smoke: dict) -> str | None:
    fallback_status = live_smoke.get("approval_status")
    raw_queue_path = live_smoke.get("approval_queue_path")
    request_id = live_smoke.get("approval_request_id")
    if not raw_queue_path or not request_id:
        return fallback_status

    queue_path = _resolve_repo_path(repo_root, str(raw_queue_path), str(raw_queue_path))
    return resolve_approval_status(
        str(queue_path),
        str(request_id),
        fallback_status=fallback_status,
    )


def _find_latest_artifact(repo_root: Path, pattern: str) -> Path | None:
    matches = [item for item in repo_root.glob(pattern) if item.is_file()]
    if not matches:
        return None
    return max(matches, key=lambda item: item.stat().st_mtime)


def _fmt_pct(value, *, digits: int = 2) -> str:
    if value is None:
        return "n/a"
    return f"{float(value) * 100:.{digits}f}%"


def _load_nav_curve(batch_summary_path: Path) -> list[dict]:
    db_path = batch_summary_path.parent / "paper_snapshots.db"
    if not db_path.exists():
        return []
    rows: list[dict] = []
    try:
        with closing(sqlite3.connect(str(db_path))) as connection:
            for row in connection.execute(
                """
                SELECT snapshot_date, cash, market_value, nav
                FROM account_snapshots
                ORDER BY snapshot_date
                """
            ).fetchall():
                rows.append(
                    {
                        "date": row[0],
                        "cash": float(row[1]),
                        "market_value": float(row[2]),
                        "nav": float(row[3]),
                    }
                )
    except sqlite3.Error:
        return []
    return rows


def _build_regression_maps(payload: dict) -> tuple[dict[str, dict], dict[str, dict]]:
    optimized: dict[str, dict] = {}
    reference: dict[str, dict] = {}
    for item in payload.get("optimized_results", []) or []:
        signal = item.get("signal") or {}
        ticker = str(signal.get("ticker", "")).strip().upper()
        if ticker:
            optimized[ticker] = item
    for item in payload.get("reference_results", []) or []:
        signal = item.get("signal") or {}
        ticker = str(signal.get("ticker", "")).strip().upper()
        if ticker:
            reference[ticker] = item
    return optimized, reference


def _derive_rationale(
    *,
    ticker: str,
    row: dict,
    metadata: dict,
    optimized_item: dict | None,
    reference_item: dict | None,
) -> list[str]:
    reasons: list[str] = []
    execution_profile = (metadata.get("execution_profile") or {}) if isinstance(metadata, dict) else {}
    if execution_profile.get("investment_short_circuit"):
        reasons.append(f"研究阶段短路: {execution_profile['investment_short_circuit']}")
    if execution_profile.get("risk_short_circuit"):
        reasons.append(f"风控阶段短路: {execution_profile['risk_short_circuit']}")
    if metadata.get("mode"):
        reasons.append(f"当前信号生成模式: {metadata['mode']}")
    snapshot_meta = metadata.get("snapshot_meta") or {}
    if isinstance(snapshot_meta, dict) and snapshot_meta:
        parts = []
        for key, value in snapshot_meta.items():
            if isinstance(value, dict):
                parts.append(f"{key}={value.get('cache_status', 'unknown')}")
        if parts:
            reasons.append("快照命中情况: " + ", ".join(parts))

    optimized_signal = (optimized_item or {}).get("signal") or {}
    reference_signal = (reference_item or {}).get("signal") or {}
    if optimized_signal.get("thesis"):
        reasons.append(f"优化 live 路径观点: {optimized_signal['thesis']}")
    if reference_signal.get("thesis"):
        reasons.append(f"严格参考路径观点: {reference_signal['thesis']}")

    if not reasons:
        reasons.append(
            f"{ticker} 当前结论为 {row.get('rating')}，来源 {row.get('source')}，"
            f"入场时机 {row.get('entry_timing')}。"
        )
    return reasons


def _build_ticker_insights(
    *,
    watchlist_rows: list[dict],
    quotes: dict[str, dict],
    metadata_by_ticker: dict[str, dict],
    optimized_map: dict[str, dict],
    reference_map: dict[str, dict],
) -> list[dict]:
    insights: list[dict] = []
    for row in watchlist_rows:
        ticker = str(row.get("ticker", "")).strip().upper()
        quote = quotes.get(ticker, {}) or {}
        metadata = metadata_by_ticker.get(ticker, {}) or {}
        optimized_item = optimized_map.get(ticker)
        reference_item = reference_map.get(ticker)
        previous_close = quote.get("previous_close")
        price = quote.get("price")
        change_pct = None
        if price is not None and previous_close not in (None, 0, 0.0):
            change_pct = (float(price) / float(previous_close)) - 1.0
        insight = dict(row)
        insight["price"] = price
        insight["previous_close"] = previous_close
        insight["change_pct"] = change_pct
        insight["metadata"] = metadata
        insight["optimized_reference"] = {
            "optimized": (optimized_item or {}).get("signal") or {},
            "reference": (reference_item or {}).get("signal") or {},
        }
        insight["rationale"] = _derive_rationale(
            ticker=ticker,
            row=row,
            metadata=metadata,
            optimized_item=optimized_item,
            reference_item=reference_item,
        )
        insights.append(insight)
    return insights


def _load_recent_ticker_trend(
    *,
    ticker: str,
    as_of_date: str | None,
    lookback_days: int = 45,
) -> tuple[list[dict], str | None]:
    if not ticker:
        return [], "missing_ticker"
    try:
        from tradingagents.dataflows import HistoricalDataProvider

        end_date = str(as_of_date or dt.datetime.now(dt.timezone.utc).date())
        end_dt = dt.datetime.strptime(end_date, "%Y-%m-%d").date()
        start_date = (end_dt - dt.timedelta(days=max(lookback_days * 2, 60))).strftime("%Y-%m-%d")
        provider = HistoricalDataProvider()
        bars = provider.get_daily_bars(ticker, start_date, end_date)
        if bars.empty:
            return [], "no_trend_data"
        trend_points = []
        for row in bars.itertuples(index=False):
            trend_points.append(
                {
                    "date": row.date.strftime("%Y-%m-%d"),
                    "open": float(row.open),
                    "high": float(row.high),
                    "low": float(row.low),
                    "close": float(row.close),
                    "volume": float(row.volume),
                }
            )
        return trend_points[-lookback_days:], None
    except Exception as exc:
        return [], str(exc)


def build_ticker_detail_payload(
    *,
    base_payload: dict,
    ticker: str,
) -> dict:
    normalized_ticker = str(ticker or "").strip().upper()
    insight = next(
        (
            item
            for item in (base_payload.get("ticker_insights", []) or [])
            if str(item.get("ticker", "")).strip().upper() == normalized_ticker
        ),
        None,
    )
    if insight is None:
        return {
            "ticker": normalized_ticker,
            "found": False,
            "message": "Ticker detail not found in current dashboard payload.",
            "trend_points": [],
        }

    trend_points, trend_error = _load_recent_ticker_trend(
        ticker=normalized_ticker,
        as_of_date=base_payload.get("trade_date"),
    )
    latest_close = trend_points[-1]["close"] if trend_points else None
    five_day_return = None
    twenty_day_high = None
    twenty_day_low = None
    if len(trend_points) >= 6:
        five_day_return = (trend_points[-1]["close"] / trend_points[-6]["close"]) - 1.0
    if trend_points:
        recent_window = trend_points[-20:]
        twenty_day_high = max(item["high"] for item in recent_window)
        twenty_day_low = min(item["low"] for item in recent_window)

    return {
        "ticker": normalized_ticker,
        "found": True,
        "trade_date": base_payload.get("trade_date"),
        "signal": {
            "rating": insight.get("rating"),
            "confidence": insight.get("confidence"),
            "entry_timing": insight.get("entry_timing"),
            "source": insight.get("source"),
            "target_weight_hint": insight.get("target_weight_hint"),
            "order_side": insight.get("order_side"),
            "order_quantity_hint": insight.get("order_quantity_hint"),
        },
        "market": {
            "price": insight.get("price"),
            "previous_close": insight.get("previous_close"),
            "change_pct": insight.get("change_pct"),
            "latest_close": latest_close,
            "five_day_return": five_day_return,
            "twenty_day_high": twenty_day_high,
            "twenty_day_low": twenty_day_low,
        },
        "trend_points": trend_points,
        "trend_error": trend_error,
        "rationale": list(insight.get("rationale", []) or []),
        "optimized_reference": dict(insight.get("optimized_reference", {}) or {}),
        "metadata": dict(insight.get("metadata", {}) or {}),
    }


def build_user_dashboard_payload(
    *,
    live_smoke_result_path: Path | None = None,
    batch_summary_path: Path | None = None,
    go_live_package_path: Path | None = None,
    ops_status_path: Path | None = None,
    live_path_regression_path: Path | None = None,
) -> dict:
    repo_root = _repo_root()
    ops_env_path = Path(os.getenv("OPS_ENV_PATH", str(repo_root / "scripts" / "ops_daily.env")))
    ops_env = _read_env_assignments(ops_env_path)
    try:
        from tradingagents.learning import build_learning_monitor_payload
    except Exception:
        build_learning_monitor_payload = None

    live_smoke_result_path = (
        live_smoke_result_path
        or _resolve_repo_path(
            repo_root,
            ops_env.get("LIVE_SMOKE_RESULT_PATH"),
            "./live_runs/20260329_watchlist_8_closure/live_smoke_result.json",
        )
        or _find_latest_artifact(repo_root, "live_runs/**/live_smoke_result.json")
    )
    batch_summary_path = (
        batch_summary_path
        or _resolve_repo_path(
            repo_root,
            ops_env.get("BATCH_SUMMARY_PATH"),
            "./paper_runs/20260328_readiness_batch/batch_summary.json",
        )
        or _find_latest_artifact(repo_root, "paper_runs/**/batch_summary.json")
    )
    go_live_package_path = (
        go_live_package_path
        or _resolve_repo_path(
            repo_root,
            None,
            f"{ops_env.get('GO_LIVE_PACKAGE_DIR', './go_live_packages/daily')}/go_live_package.json",
        )
        or _find_latest_artifact(repo_root, "go_live_packages/**/go_live_package.json")
    )
    ops_status_path = (
        ops_status_path
        or _resolve_repo_path(
            repo_root,
            None,
            "./results/automation_logs/ops_status.json",
        )
    )
    live_path_regression_path = (
        live_path_regression_path
        or _resolve_repo_path(
            repo_root,
            None,
            f"{ops_env.get('LIVE_PATH_REGRESSION_DIR', './mode_compare/live_path_regression_daily')}/live_path_regression.json",
        )
        or _find_latest_artifact(repo_root, "mode_compare/**/live_path_regression.json")
    )

    live_smoke = dict(_read_json(live_smoke_result_path))
    live_smoke["approval_status"] = _resolve_live_smoke_approval_status(repo_root, live_smoke)
    batch_summary = _read_json(batch_summary_path)
    go_live = _read_json(go_live_package_path)
    ops_status = _read_json(ops_status_path)
    live_path_regression = _read_json(live_path_regression_path)

    watchlist_summary_path = None
    watchlist_artifact_paths = live_smoke.get("watchlist_artifact_paths") or {}
    if watchlist_artifact_paths.get("watchlist_summary_json"):
        watchlist_summary_path = _resolve_repo_path(
            repo_root,
            watchlist_artifact_paths.get("watchlist_summary_json"),
            "./live_runs/20260329_watchlist_8_closure/watchlist_summary.json",
        )
    elif live_smoke_result_path is not None:
        watchlist_summary_path = live_smoke_result_path.parent / "watchlist_summary.json"
    watchlist_summary = _read_json(watchlist_summary_path or Path())

    quotes = dict(live_smoke.get("quotes", {}) or {})
    performance = dict(batch_summary.get("performance", {}) or {})
    native_long_quality_summary = dict(batch_summary.get("native_long_quality_summary", {}) or {})
    paper_runtime_contract = dict(batch_summary.get("runtime_contract", {}) or {})
    live_runtime_contract = dict(live_smoke.get("runtime_contract", {}) or {})
    total_primary = int(batch_summary.get("total_primary_signal_count", 0) or 0)
    total_fallback = int(batch_summary.get("total_fallback_signal_count", 0) or 0)
    fallback_ratio = None if total_primary + total_fallback == 0 else total_fallback / (total_primary + total_fallback)
    metadata_by_ticker = dict((live_smoke.get("signal_runtime") or {}).get("signal_metadata_by_ticker", {}) or {})
    optimized_map, reference_map = _build_regression_maps(live_path_regression)
    watchlist_rows = list(watchlist_summary.get("rows", []) or [])
    nav_curve = _load_nav_curve(batch_summary_path)
    learning_source_artifact_paths = dict(live_smoke.get("learning_source_artifact_paths", {}) or {})
    learning_artifact_paths = dict(live_smoke.get("learning_artifact_paths", {}) or {})
    experience_db_path = _resolve_preferred_repo_path(
        repo_root,
        learning_source_artifact_paths.get("experience_db_path"),
        ops_env.get("TRADINGAGENTS_EXPERIENCE_DB_PATH"),
        default_path="./results/learning/experience.db",
    )
    meta_model_path = _resolve_preferred_repo_path(
        repo_root,
        learning_source_artifact_paths.get("meta_model_path"),
        ops_env.get("TRADINGAGENTS_META_MODEL_PATH"),
        default_path="./results/learning/meta_model.json",
    )
    challenger_model_path = _resolve_preferred_repo_path(
        repo_root,
        learning_source_artifact_paths.get("challenger_meta_model_path"),
        ops_env.get("TRADINGAGENTS_CHALLENGER_META_MODEL_PATH"),
        default_path="./results/learning/meta_model_challenger.json",
    )
    learning_history_path = _resolve_preferred_repo_path(
        repo_root,
        learning_artifact_paths.get("learning_metrics_history_jsonl"),
        default_path="./results/learning/learning_metrics_history.jsonl",
    )
    ops_learning_monitor = dict((((ops_status.get("learning") or {}).get("monitor")) or {}))
    learning_monitor = (
        ops_learning_monitor
        if ops_learning_monitor
        else (
            {}
            if build_learning_monitor_payload is None
            else build_learning_monitor_payload(
                experience_db_path=experience_db_path,
                meta_model_path=meta_model_path,
                challenger_model_path=challenger_model_path,
            )
        )
    )
    learning_history = _read_recent_jsonl(learning_history_path, limit=10)
    live_learning_runtime = dict(
        ((live_smoke.get("signal_runtime") or {}).get("learning_runtime", {}) or {})
    )
    live_learning_control = dict(live_smoke.get("learning_control_state", {}) or {})
    live_kill_switch = dict(live_smoke.get("kill_switch_state", {}) or {})
    live_mode_override = dict(live_smoke.get("live_mode_override", {}) or {})

    mainline_status = dict((ops_status.get("mainline") or {}) or {})
    return {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dashboard_service_error": None,
        "trade_date": live_smoke.get("trade_date") or ops_status.get("trade_date_et"),
        "automation_health": ops_status.get("automation_health"),
        "go_live_status": go_live.get("overall_status") or ops_status.get("go_live_status"),
        "approval_status": live_smoke.get("approval_status"),
        "mainline_status": mainline_status,
        "focus_tickers": live_smoke.get("effective_tickers") or live_smoke.get("requested_tickers") or [],
        "nav_curve": nav_curve,
        "paper_completed_count": batch_summary.get("completed_count"),
        "fallback_ratio": fallback_ratio,
        "paper_performance": performance,
        "native_long_quality_summary": native_long_quality_summary,
        "watchlist_summary": watchlist_summary,
        "ticker_insights": _build_ticker_insights(
            watchlist_rows=watchlist_rows,
            quotes=quotes,
            metadata_by_ticker=metadata_by_ticker,
            optimized_map=optimized_map,
            reference_map=reference_map,
        ),
        "learning_monitor": learning_monitor,
        "learning_history": learning_history,
        "current_market_regime": dict(live_learning_runtime.get("market_regime", {}) or {}),
        "learning_suppressor_summary": dict(live_learning_runtime.get("suppressor_summary", {}) or {}),
        "learning_suppressor_history_summary": dict(
            (live_learning_control.get("suppressor_history_summary", {}) or {})
        ),
        "learning_control_state": live_learning_control,
        "kill_switch_state": live_kill_switch,
        "live_mode_override": live_mode_override,
        "runtime_contract": {
            "paper": paper_runtime_contract,
            "live": live_runtime_contract,
        },
        "live_smoke": {
            "status": live_smoke.get("status"),
            "approval_request_id": live_smoke.get("approval_request_id"),
            "approval_status": live_smoke.get("approval_status"),
            "order_count": live_smoke.get("order_count"),
            "account_state": live_smoke.get("account_state"),
            "account_sync": live_smoke.get("account_sync"),
            "reconciliation_summary": live_smoke.get("reconciliation_summary"),
            "projected_target_difference": (
                ((live_smoke.get("reconciliation_summary") or {}).get("projected_target_difference"))
            ),
            "broker_snapshot": live_smoke.get("broker_snapshot"),
            "risk_runtime": live_smoke.get("risk_runtime"),
            "signal_runtime": live_smoke.get("signal_runtime"),
            "signal_errors": live_smoke.get("signal_errors"),
            "learning_control_state": live_learning_control,
            "kill_switch_state": live_kill_switch,
            "live_mode_override": live_mode_override,
        },
        "go_live_package": go_live,
        "ops_status": ops_status,
        "live_path_regression_summary": dict(live_path_regression.get("summary", {}) or {}),
        "artifact_paths": {
            "live_smoke_result_path": str(live_smoke_result_path),
            "watchlist_summary_path": None if watchlist_summary_path is None else str(watchlist_summary_path),
            "batch_summary_path": str(batch_summary_path),
            "go_live_package_path": str(go_live_package_path),
            "ops_status_path": str(ops_status_path),
            "live_path_regression_path": str(live_path_regression_path),
            "experience_db_path": str(experience_db_path),
            "meta_model_path": str(meta_model_path),
            "challenger_meta_model_path": str(challenger_model_path),
            "learning_metrics_history_path": str(learning_history_path),
        },
    }


def _safe_dashboard_payload(fetch_payload, *, previous_payload: dict | None = None) -> dict:
    try:
        payload = fetch_payload()
        payload["dashboard_service_error"] = None
        return payload
    except Exception as exc:
        fallback = dict(previous_payload or {})
        if not fallback:
            fallback = {
                "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "dashboard_service_error": str(exc),
                "trade_date": None,
                "automation_health": "error",
                "go_live_status": "unknown",
                "approval_status": None,
                "focus_tickers": [],
                "nav_curve": [],
                "paper_completed_count": None,
                "fallback_ratio": None,
                "paper_performance": {},
                "watchlist_summary": {},
                "ticker_insights": [],
                "live_smoke": {},
                "go_live_package": {},
                "ops_status": {"blockers": [], "warnings": [], "notes": []},
                "live_path_regression_summary": {},
                "artifact_paths": {},
            }
        fallback["dashboard_service_error"] = str(exc)
        return fallback


def _html_template(initial_payload: dict, *, api_path: str = "", auto_refresh_seconds: int = 0) -> str:
    initial_json = json.dumps(initial_payload, ensure_ascii=False).replace("</", "<\\/")
    api_json = json.dumps(api_path, ensure_ascii=False)
    refresh_ms = max(0, int(auto_refresh_seconds)) * 1000
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>TradingAgents 动态看盘面板</title>
  <style>
    :root {{
      --bg: #f6f0e4;
      --panel: rgba(255,255,255,0.84);
      --ink: #1f2833;
      --muted: #697887;
      --line: rgba(31,40,51,0.10);
      --good: #1c7c59;
      --good-bg: #dbf3e7;
      --bad: #b54d39;
      --bad-bg: #f8ddd5;
      --neutral: #8f6f18;
      --neutral-bg: #f3ebc8;
      --shadow: 0 18px 50px rgba(32, 45, 56, 0.11);
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background:
        radial-gradient(circle at top left, rgba(206,171,88,0.25), transparent 30%),
        radial-gradient(circle at top right, rgba(45,88,129,0.18), transparent 22%),
        linear-gradient(180deg, #f8f3eb 0%, #ecdfcd 100%);
      color: var(--ink);
      font-family: "IBM Plex Sans", "Segoe UI", "PingFang SC", "Hiragino Sans GB", sans-serif;
    }}
    .shell {{ max-width: 1380px; margin: 0 auto; padding: 24px 18px 48px; }}
    .hero, .panel {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 26px;
      box-shadow: var(--shadow);
    }}
    .hero {{ padding: 26px; position: relative; overflow: hidden; }}
    .hero::after {{
      content: "";
      position: absolute;
      top: -90px;
      right: -80px;
      width: 260px;
      height: 260px;
      background: radial-gradient(circle, rgba(45,88,129,0.20), transparent 65%);
      pointer-events: none;
    }}
    h1, h2, h3 {{ font-family: "Iowan Old Style", Georgia, serif; margin: 0; }}
    h1 {{ font-size: clamp(2rem, 4vw, 3.1rem); margin-bottom: 8px; }}
    h2 {{ font-size: 1.35rem; margin-bottom: 14px; }}
    h3 {{ font-size: 1.05rem; margin-bottom: 10px; }}
    p.subtle {{ margin: 0 0 18px; color: var(--muted); line-height: 1.65; max-width: 760px; }}
    .grid-status, .grid-metrics, .grid-main, .grid-dual, .mini-grid {{
      display: grid;
      gap: 16px;
    }}
    .grid-status {{ grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); }}
    .grid-metrics {{ grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); margin-top: 20px; }}
    .grid-main {{ grid-template-columns: 1.3fr 1fr; margin-top: 22px; }}
    .grid-dual {{ grid-template-columns: 1fr 1fr; margin-top: 22px; }}
    .panel {{ padding: 22px; }}
    .metric-card, .mini-card, .status-pill {{
      border-radius: 18px;
      border: 1px solid var(--line);
      background: rgba(255,255,255,0.72);
      padding: 16px;
    }}
    .metric-title {{ color: var(--muted); font-size: 0.88rem; margin-bottom: 8px; }}
    .metric-value {{ font-size: 1.9rem; font-weight: 700; }}
    .metric-note {{ color: var(--muted); font-size: 0.9rem; line-height: 1.5; margin-top: 6px; }}
    .status-pill {{ display: flex; justify-content: space-between; gap: 12px; align-items: center; }}
    .status-pill.good, .badge.good, .bar.good {{ background: var(--good-bg); color: var(--good); }}
    .status-pill.bad, .badge.bad, .bar.bad {{ background: var(--bad-bg); color: var(--bad); }}
    .status-pill.neutral, .badge.neutral, .bar.neutral {{ background: var(--neutral-bg); color: var(--neutral); }}
    .toolbar {{ display: flex; flex-wrap: wrap; gap: 10px; margin: 14px 0 0; align-items: center; color: var(--muted); }}
    button {{
      border: 0;
      border-radius: 999px;
      background: #20486f;
      color: white;
      padding: 10px 16px;
      font-weight: 700;
      cursor: pointer;
    }}
    button.secondary {{ background: #e8eef4; color: #20486f; }}
    table {{ width: 100%; border-collapse: collapse; }}
    th, td {{ padding: 12px 10px; border-bottom: 1px solid var(--line); text-align: left; vertical-align: top; }}
    th {{ color: var(--muted); text-transform: uppercase; font-size: 0.8rem; letter-spacing: 0.06em; }}
    td.ticker {{ font-weight: 700; }}
    .badge {{
      display: inline-flex; padding: 4px 10px; border-radius: 999px; font-size: 0.78rem; font-weight: 700;
    }}
    .chart {{
      width: 100%;
      height: 260px;
      border-radius: 18px;
      background: rgba(255,255,255,0.66);
      border: 1px solid var(--line);
      padding: 12px;
    }}
    .spark-caption {{ color: var(--muted); font-size: 0.85rem; margin-top: 10px; }}
    .dist-row, .bar-row {{
      display: grid;
      grid-template-columns: 90px 1fr 56px;
      gap: 10px;
      align-items: center;
      margin-bottom: 10px;
    }}
    .track {{
      height: 12px;
      border-radius: 999px;
      background: rgba(31,40,51,0.08);
      overflow: hidden;
    }}
    .track > span {{
      display: block;
      height: 100%;
      border-radius: 999px;
    }}
    ul {{ margin: 0; padding-left: 18px; line-height: 1.65; }}
    .mini-grid {{ grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); margin-top: 12px; }}
    .ticker-card {{
      padding: 18px;
      border: 1px solid var(--line);
      border-radius: 20px;
      background: rgba(255,255,255,0.68);
      margin-bottom: 14px;
    }}
    .modal {{
      position: fixed;
      inset: 0;
      display: none;
      align-items: center;
      justify-content: center;
      padding: 18px;
      background: rgba(16, 23, 31, 0.58);
      z-index: 1000;
    }}
    .modal.visible {{ display: flex; }}
    .modal-card {{
      width: min(1080px, 100%);
      max-height: 92vh;
      overflow: auto;
      background: rgba(248,244,237,0.98);
      border-radius: 24px;
      border: 1px solid var(--line);
      box-shadow: 0 24px 80px rgba(16,23,31,0.24);
      padding: 22px;
    }}
    .modal-head {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 16px;
      margin-bottom: 16px;
    }}
    .close-btn {{
      border: 0;
      background: transparent;
      color: var(--muted);
      cursor: pointer;
      font-size: 1.4rem;
      line-height: 1;
      padding: 6px;
    }}
    .detail-chart {{
      width: 100%;
      height: 280px;
      border-radius: 18px;
      background: rgba(255,255,255,0.72);
      border: 1px solid var(--line);
      padding: 12px;
    }}
    .link-btn {{
      border: 0;
      background: transparent;
      padding: 0;
      cursor: pointer;
      color: #20486f;
      font-weight: 700;
      text-decoration: underline;
    }}
    .ticker-header {{
      display: flex;
      justify-content: space-between;
      gap: 10px;
      align-items: center;
      margin-bottom: 12px;
    }}
    .ticker-meta {{
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
      margin-bottom: 10px;
      color: var(--muted);
      font-size: 0.9rem;
    }}
    .footer-note {{
      color: var(--muted);
      font-size: 0.86rem;
      line-height: 1.6;
      margin-top: 18px;
    }}
    @media (max-width: 1040px) {{
      .grid-main, .grid-dual {{ grid-template-columns: 1fr; }}
    }}
    @media (max-width: 720px) {{
      .shell {{ padding: 16px 12px 32px; }}
      .hero, .panel {{ padding: 18px; border-radius: 20px; }}
      table {{ font-size: 0.88rem; }}
    }}
  </style>
</head>
<body>
  <main class="shell">
    <section class="hero">
      <h1>TradingAgents 动态看盘面板</h1>
      <p class="subtle">
        这个页面面向炒股用户，把系统当前关注的股票、交易状态、盈利情况、判断一致性、趋势、风控门禁和判断依据集中起来。
        页面每次刷新都会重新读取最新产物；如果开启自动刷新，会定时重新加载。
      </p>
      <div id="serviceBanner" class="mini-card" style="display:none; margin-bottom:14px;"></div>
      <div class="toolbar">
        <button id="refreshBtn">立即刷新</button>
        <button id="toggleAutoBtn" class="secondary">开启自动刷新</button>
        <span id="timestampLabel"></span>
      </div>
      <div id="statusGrid" class="grid-status" style="margin-top:18px;"></div>
      <div id="metricsGrid" class="grid-metrics"></div>
    </section>

    <section class="grid-main">
      <article class="panel">
        <h2>关注股票与交易状态</h2>
        <table>
          <thead>
            <tr>
              <th>股票</th>
              <th>现价</th>
              <th>日变动</th>
              <th>评级</th>
              <th>置信度</th>
              <th>入场时机</th>
              <th>来源</th>
              <th>目标仓位</th>
              <th>方向</th>
              <th>数量</th>
              <th>详情</th>
            </tr>
          </thead>
          <tbody id="watchlistBody"></tbody>
        </table>
      </article>

      <article class="panel">
        <h2>趋势与分布</h2>
        <div id="ratingDist"></div>
        <h3 style="margin-top:18px;">最慢股票</h3>
        <div id="slowestBars"></div>
        <div class="mini-grid" id="summaryMiniGrid"></div>
      </article>
    </section>

    <section class="grid-dual">
      <article class="panel">
        <h2>盈利走势</h2>
        <div id="navChart" class="chart"></div>
        <div class="spark-caption" id="navCaption"></div>
      </article>

      <article class="panel">
        <h2>盈利与判断准度</h2>
        <div class="mini-grid" id="performanceGrid"></div>
      </article>
    </section>

    <section class="grid-dual">
      <article class="panel">
        <h2>学习引擎状态</h2>
        <div class="mini-grid" id="learningGrid"></div>
      </article>

      <article class="panel">
        <h2>Regime 学习表现</h2>
        <div id="learningRegimeBars"></div>
        <h3 style="margin-top:18px;">学习告警</h3>
        <ul id="learningAlerts"></ul>
      </article>
    </section>

    <section class="panel" style="margin-top:22px;">
      <h2>最近学习事件</h2>
      <ul id="learningHistoryList"></ul>
    </section>

    <section class="grid-dual">
      <article class="panel">
        <h2>风控门禁</h2>
        <table>
          <thead>
            <tr>
              <th>检查项</th>
              <th>结果</th>
              <th>观测值</th>
              <th>阈值</th>
              <th>说明</th>
            </tr>
          </thead>
          <tbody id="readinessBody"></tbody>
        </table>
      </article>

      <article class="panel">
        <h2>需要处理的问题</h2>
        <ul id="remediationList"></ul>
        <div class="footer-note" id="opsNote"></div>
      </article>
    </section>

    <section class="panel" style="margin-top:22px;">
      <h2>每只股票的判断依据</h2>
      <div id="tickerInsights"></div>
    </section>

    <section class="grid-dual">
      <article class="panel">
        <h2>自动化状态</h2>
        <h3>Blockers</h3>
        <ul id="blockersList"></ul>
        <h3 style="margin-top:16px;">Warnings</h3>
        <ul id="warningsList"></ul>
        <h3 style="margin-top:16px;">Notes</h3>
        <ul id="notesList"></ul>
      </article>

      <article class="panel">
        <h2>数据来源</h2>
        <ul id="artifactList"></ul>
      </article>
    </section>
    <div id="tickerModal" class="modal" aria-hidden="true">
      <div class="modal-card">
        <div class="modal-head">
          <div>
            <h2 id="modalTitle">股票详情</h2>
            <div class="footer-note" id="modalSubtitle"></div>
          </div>
          <button id="modalCloseBtn" class="close-btn" aria-label="关闭">×</button>
        </div>
        <div class="mini-grid" id="modalSummaryGrid"></div>
        <div id="modalTrendChart" class="detail-chart" style="margin-top:16px;"></div>
        <div class="spark-caption" id="modalTrendCaption"></div>
        <section class="grid-dual" style="margin-top:16px;">
          <article class="mini-card">
            <strong>判断依据</strong>
            <ul id="modalRationale"></ul>
          </article>
          <article class="mini-card">
            <strong>路径对比</strong>
            <ul id="modalPathCompare"></ul>
          </article>
        </section>
      </div>
    </div>
  </main>
  <script>
    const INITIAL_DATA = {initial_json};
    const API_PATH = {api_json};
    const AUTO_REFRESH_MS = {refresh_ms};
    let autoRefreshTimer = null;
    let currentPayload = INITIAL_DATA;

    function escapeHtml(value) {{
      return String(value ?? "").replace(/[&<>"']/g, ch => ({{"&":"&amp;","<":"&lt;",">":"&gt;","\\"":"&quot;","'":"&#39;"}})[ch]);
    }}
    function fmtPct(value, digits = 2) {{
      if (value === null || value === undefined || Number.isNaN(Number(value))) return "n/a";
      return (Number(value) * 100).toFixed(digits) + "%";
    }}
    function fmtNum(value, digits = 2) {{
      if (value === null || value === undefined || Number.isNaN(Number(value))) return "n/a";
      return Number(value).toLocaleString(undefined, {{ minimumFractionDigits: digits, maximumFractionDigits: digits }});
    }}
    function fmtMoney(value) {{
      if (value === null || value === undefined || Number.isNaN(Number(value))) return "n/a";
      return "$" + Number(value).toLocaleString(undefined, {{ minimumFractionDigits: 2, maximumFractionDigits: 2 }});
    }}
    function statusClass(value) {{
      const lowered = String(value ?? "").toLowerCase();
      if (["ok", "matched", "active", "eligible_for_small_capital_go_live", "submitted"].includes(lowered)) return "good";
      if (["pending", "idle"].includes(lowered)) return "neutral";
      if (["degraded", "not_ready", "blocked", "error", "fail"].includes(lowered)) return "bad";
      return "neutral";
    }}
    function ratingClass(value) {{
      const lowered = String(value ?? "").toUpperCase();
      if (["BUY", "OVERWEIGHT"].includes(lowered)) return "good";
      if (["SELL", "UNDERWEIGHT"].includes(lowered)) return "bad";
      return "neutral";
    }}
    function buildPolyline(points, width, height, accessor) {{
      if (!points || points.length === 0) return "";
      const values = points.map(accessor).filter(v => Number.isFinite(v));
      if (!values.length) return "";
      const min = Math.min(...values);
      const max = Math.max(...values);
      const span = Math.max(max - min, 1e-9);
      return points.map((item, idx) => {{
        const x = (idx / Math.max(points.length - 1, 1)) * width;
        const y = height - ((accessor(item) - min) / span) * height;
        return `${{x.toFixed(2)}},${{y.toFixed(2)}}`;
      }}).join(" ");
    }}
    function renderNavChart(points) {{
      const root = document.getElementById("navChart");
      if (!points || !points.length) {{
        root.innerHTML = "<p class='subtle'>暂无 NAV 曲线数据</p>";
        document.getElementById("navCaption").textContent = "";
        return;
      }}
      const width = 760;
      const height = 220;
      const polyline = buildPolyline(points, width, height, item => Number(item.nav || 0));
      const first = points[0];
      const last = points[points.length - 1];
      root.innerHTML = `
        <svg viewBox="0 0 ${{width}} ${{height + 24}}" width="100%" height="100%" preserveAspectRatio="none">
          <defs>
            <linearGradient id="navFill" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stop-color="rgba(32,72,111,0.28)" />
              <stop offset="100%" stop-color="rgba(32,72,111,0.02)" />
            </linearGradient>
          </defs>
          <polyline fill="none" stroke="#20486f" stroke-width="3" points="${{polyline}}" />
        </svg>
      `;
      document.getElementById("navCaption").textContent =
        `样本区间 ${{first.date}} -> ${{last.date}}，NAV ${{fmtMoney(first.nav)}} -> ${{fmtMoney(last.nav)}}`;
    }}
    function renderDetailChart(points) {{
      const root = document.getElementById("modalTrendChart");
      if (!points || !points.length) {{
        root.innerHTML = "<p class='subtle'>暂无单股票趋势数据</p>";
        document.getElementById("modalTrendCaption").textContent = "";
        return;
      }}
      const width = 920;
      const height = 230;
      const polyline = buildPolyline(points, width, height, item => Number(item.close || 0));
      const highs = points.map(item => Number(item.high || item.close || 0));
      const lows = points.map(item => Number(item.low || item.close || 0));
      const last = points[points.length - 1];
      root.innerHTML = `
        <svg viewBox="0 0 ${{width}} ${{height + 24}}" width="100%" height="100%" preserveAspectRatio="none">
          <polyline fill="none" stroke="#20486f" stroke-width="3" points="${{polyline}}" />
        </svg>
      `;
      document.getElementById("modalTrendCaption").textContent =
        `最近 ${{points.length}} 个交易日，收盘 ${{fmtMoney(last.close)}}，区间高低 ${{fmtMoney(Math.max(...highs))}} / ${{fmtMoney(Math.min(...lows))}}`;
    }}
    function renderBarRows(containerId, items, labelKey, valueKey, formatter) {{
      const root = document.getElementById(containerId);
      const max = Math.max(...items.map(item => Math.abs(Number(item[valueKey] || 0))), 1);
      root.innerHTML = items.length ? items.map(item => {{
        const value = Number(item[valueKey] || 0);
        const pct = Math.abs(value) / max * 100;
        const cls = value > 0 ? "good" : (value < 0 ? "bad" : "neutral");
        return `
          <div class="bar-row">
            <div>${{escapeHtml(item[labelKey])}}</div>
            <div class="track"><span class="bar ${{cls}}" style="width:${{pct.toFixed(1)}}%"></span></div>
            <div>${{formatter(value)}}</div>
          </div>
        `;
      }}).join("") : "<p class='subtle'>暂无数据</p>";
    }}
    function renderRatingDistribution(ratingCounts) {{
      const order = ["BUY", "OVERWEIGHT", "HOLD", "UNDERWEIGHT", "SELL"];
      const total = Object.values(ratingCounts || {{}}).reduce((a, b) => a + Number(b || 0), 0) || 1;
      const root = document.getElementById("ratingDist");
      root.innerHTML = order.map(label => {{
        const count = Number((ratingCounts || {{}})[label] || 0);
        const pct = count / total * 100;
        return `
          <div class="dist-row">
            <div>${{label}}</div>
            <div class="track"><span class="bar ${{ratingClass(label)}}" style="width:${{pct.toFixed(1)}}%"></span></div>
            <div>${{count}}</div>
          </div>
        `;
      }}).join("");
    }}
    function render(data) {{
      currentPayload = data;
      document.title = `TradingAgents 动态看盘面板 - ${{data.trade_date || "n/a"}}`;
      document.getElementById("timestampLabel").textContent =
        `最近载入: ${{data.generated_at_utc || "n/a"}}`;
      document.getElementById("timestampLabel").textContent +=
        autoRefreshTimer ? ` | 自动刷新开启，每 ${{Math.max(1, AUTO_REFRESH_MS / 1000)}}s 轮询` : " | 自动刷新关闭";
      const banner = document.getElementById("serviceBanner");
      if (data.dashboard_service_error) {{
        banner.style.display = "block";
        banner.innerHTML = `<strong>数据降级显示</strong><div class="footer-note">${{escapeHtml(data.dashboard_service_error)}}</div>`;
      }} else {{
        banner.style.display = "none";
        banner.innerHTML = "";
      }}

      const statusItems = [
        ["自动化健康", data.automation_health],
        ["Go-Live 状态", data.go_live_status],
        ["审批状态", data.approval_status],
        ["对账状态", (((data.live_smoke || {{}}).reconciliation_summary || {{}}).status)],
        ["目标对账", ((((data.live_smoke || {{}}).reconciliation_summary || {{}}).projected_target_difference || {{}}).status)],
        ["Shadow", (((data.ops_status || {{}}).shadow || {{}}).status)],
        ["Live Regression", (((data.ops_status || {{}}).live_path_regression || {{}}).status)],
      ];
      document.getElementById("statusGrid").innerHTML = statusItems.map(([label, value]) => `
        <div class="status-pill ${{statusClass(value)}}">
          <span>${{escapeHtml(label)}}</span>
          <strong>${{escapeHtml(value ?? "n/a")}}</strong>
        </div>
      `).join("");

      const perf = data.paper_performance || {{}};
      const metrics = [
        ["关注股票", String((data.watchlist_summary || {{}}).ticker_count ?? "n/a"), "当前 watchlist 覆盖股票数"],
        ["可执行标的", String(((data.watchlist_summary || {{}}).actionable_tickers || []).length), "当前轮次存在动作建议的股票数"],
        ["纸面收益", fmtPct(perf.total_return), "历史 batch 样本总收益"],
        ["Sharpe", fmtNum(perf.sharpe), "当前纸面样本风险调整收益"],
        ["严格一致率", fmtPct((data.live_path_regression_summary || {{}}).exact_rating_agreement_rate), "优化 live 路径与严格参考路径评级一致率"],
        ["Fallback 占比", fmtPct(data.fallback_ratio), "当前纸面样本 fallback 信号占比"],
      ];
      document.getElementById("metricsGrid").innerHTML = metrics.map(([title, value, note]) => `
        <article class="metric-card">
          <div class="metric-title">${{escapeHtml(title)}}</div>
          <div class="metric-value">${{escapeHtml(value)}}</div>
          <div class="metric-note">${{escapeHtml(note)}}</div>
        </article>
      `).join("");

      const insights = data.ticker_insights || [];
      document.getElementById("watchlistBody").innerHTML = insights.map(item => `
        <tr>
          <td class="ticker">${{escapeHtml(item.ticker)}}</td>
          <td>${{fmtMoney(item.price)}}</td>
          <td class="${{statusClass((item.change_pct || 0) > 0 ? "ok" : ((item.change_pct || 0) < 0 ? "blocked" : "pending"))}}">${{fmtPct(item.change_pct)}}</td>
          <td><span class="badge ${{ratingClass(item.rating)}}">${{escapeHtml(item.rating)}}</span></td>
          <td>${{fmtPct(item.confidence)}}</td>
          <td>${{escapeHtml(item.entry_timing)}}</td>
          <td>${{escapeHtml(item.source)}}</td>
              <td>${{item.target_weight_hint == null ? "n/a" : fmtPct(item.target_weight_hint)}}</td>
              <td>${{escapeHtml(item.order_side || "no_action")}}</td>
              <td>${{item.order_quantity_hint == null ? "n/a" : fmtNum(item.order_quantity_hint, 4)}}</td>
              <td><button class="link-btn" data-open-ticker="${{escapeHtml(item.ticker)}}">查看</button></td>
            </tr>
      `).join("");

      renderRatingDistribution((data.watchlist_summary || {{}}).rating_counts || {{}});
      renderBarRows("slowestBars", (data.watchlist_summary || {{}}).slowest_tickers || [], "ticker", "total_duration_seconds", value => `${{Number(value).toFixed(3)}}s`);
      renderNavChart(data.nav_curve || []);

      const mainline = data.mainline_status || {{}};
      document.getElementById("summaryMiniGrid").innerHTML = [
        ["关注股票", (data.focus_tickers || []).join(", ") || "n/a"],
        ["可执行标的", (((data.watchlist_summary || {{}}).actionable_tickers || []).join(", ") || "无")],
        ["无动作标的", (((data.watchlist_summary || {{}}).no_action_tickers || []).join(", ") || "无")],
        ["信号来源", Object.entries((data.watchlist_summary || {{}}).source_counts || {{}}).map(([k,v]) => `${{k}}=${{v}}`).join(", ") || "n/a"],
        ["主线状态", `${{mainline.status || "n/a"}} / ${{mainline.current_phase || "n/a"}}`],
        ["主线候选", `${{mainline.selected_candidate_label || "n/a"}} / ready=${{mainline.selected_candidate_comparison_mainline_ready ?? "n/a"}}`],
        ["主线就绪名单", ((mainline.mainline_ready_candidate_labels || []).join(", ") || "无")],
      ].map(([title, value]) => `
        <div class="mini-card">
          <strong>${{escapeHtml(title)}}</strong>
          <span>${{escapeHtml(value)}}</span>
        </div>
      `).join("");

      document.getElementById("performanceGrid").innerHTML = [
        ["样本天数", (data.nav_curve || []).length || (data.paper_completed_count ?? "n/a")],
        ["总收益", fmtPct(perf.total_return)],
        ["超额收益", fmtPct(perf.excess_total_return)],
        ["Sharpe", fmtNum(perf.sharpe)],
        ["最大回撤", fmtPct(Math.abs(Number(perf.max_drawdown || 0)))],
        ["年化波动", fmtPct(perf.annualized_volatility)],
        ["方向一致率", fmtPct((data.live_path_regression_summary || {{}}).direction_agreement_rate)],
        ["可比较样本", String((data.live_path_regression_summary || {{}}).comparable_cases ?? "n/a")],
      ].map(([title, value]) => `
        <div class="mini-card">
          <strong>${{escapeHtml(title)}}</strong>
          <span>${{escapeHtml(value)}}</span>
        </div>
      `).join("");

      const learning = data.learning_monitor || {{}};
      const champion = learning.champion || {{}};
      const challenger = learning.challenger || {{}};
      const online = learning.online_metrics || {{}};
      const recentOnline = online.recent_30d || {{}};
      const currentRegime = data.current_market_regime || {{}};
      const learningControl = data.learning_control_state || {{}};
      const suppressorHistory = data.learning_suppressor_history_summary || {{}};
      const currentSuppressors = data.learning_suppressor_summary || {{}};
      const killSwitch = data.kill_switch_state || {{}};
      const liveModeOverride = data.live_mode_override || {{}};
      document.getElementById("learningGrid").innerHTML = [
        ["经验样本", String(((learning.experience_summary || {{}}).total_experiences) ?? "n/a")],
        ["已标注样本", String(((learning.experience_summary || {{}}).labeled_experiences) ?? "n/a")],
        ["当前 Regime", currentRegime.regime_key || "n/a"],
        ["自动降级", liveModeOverride.active ? (liveModeOverride.mode || "active") : "inactive"],
        ["Kill-Switch", killSwitch.active ? "active" : "inactive"],
        ["风险缩放", fmtNum(learningControl.risk_scale, 3)],
        ["当轮压制数", String(currentSuppressors.suppressed_count ?? "n/a")],
        ["连续压制天数", String(suppressorHistory.consecutive_heavy_days ?? "n/a")],
        ["当前Regime连续压制", String(((suppressorHistory.current_regime_summary || {{}}).consecutive_heavy_days) ?? "n/a")],
        ["Champion 分数", fmtNum(((champion.validation_summary || {{}}).score), 3)],
        ["Challenger 分数", fmtNum(((challenger.validation_summary || {{}}).score), 3)],
        ["Champion Regimes", ((champion.available_regimes || []).join(", ") || "n/a")],
        ["学习 Horizons", ((champion.horizons || []).join(", ") || "n/a")],
        ["主 Horizon", champion.primary_horizon_days ?? "n/a"],
        ["近期胜率", fmtPct(recentOnline.win_rate)],
        ["趋势捕获率", fmtPct(recentOnline.trend_capture_rate)],
        ["假突破率", fmtPct(recentOnline.false_breakout_rate)],
        ["近期平均前瞻收益", fmtPct(recentOnline.avg_forward_return)],
      ].map(([title, value]) => `
        <div class="mini-card">
          <strong>${{escapeHtml(title)}}</strong>
          <span>${{escapeHtml(value)}}</span>
        </div>
      `).join("");

      const regimeItems = Object.entries((((champion.validation_summary || {{}}).per_regime) || {{}})).map(([key, payload]) => ({{
        regime: key,
        score: Number(payload.score || 0),
      }}));
      renderBarRows("learningRegimeBars", regimeItems, "regime", "score", value => fmtNum(value, 3));
      const learningAlerts = online.alerts || [];
      document.getElementById("learningAlerts").innerHTML = learningAlerts.length
        ? learningAlerts.map(item => `<li><span class="badge ${{statusClass(item.severity === "high" ? "blocked" : "pending")}}">${{escapeHtml(item.severity)}}</span> ${{escapeHtml(item.message)}}</li>`).join("")
        : "<li>近期没有学习告警</li>";
      const learningHistory = data.learning_history || [];
      document.getElementById("learningHistoryList").innerHTML = learningHistory.length
        ? learningHistory.slice().reverse().map(item => `<li>${{escapeHtml(item.generated_at_utc || "n/a")}} | trade_date=${{escapeHtml(item.trade_date || "n/a")}} | risk_scale=${{escapeHtml((item.learning_control_state || {{}}).risk_scale ?? "n/a")}} | kill_switch=${{escapeHtml((item.kill_switch_state || {{}}).active ? "active" : "inactive")}} | alerts=${{escapeHtml(item.alert_count ?? 0)}}</li>`).join("")
        : "<li>暂无学习历史</li>";

      const checks = (((data.go_live_package || {{}}).readiness_report || {{}}).checks || []);
      document.getElementById("readinessBody").innerHTML = checks.map(item => `
        <tr>
          <td>${{escapeHtml(item.name)}}</td>
          <td><span class="badge ${{statusClass(item.passed ? "ok" : "blocked")}}">${{item.passed ? "pass" : "fail"}}</span></td>
          <td>${{escapeHtml(item.observed)}}</td>
          <td>${{escapeHtml(item.comparator)}} ${{escapeHtml(item.threshold)}}</td>
          <td>${{escapeHtml(item.message)}}</td>
        </tr>
      `).join("");

      const remediation = ((data.go_live_package || {{}}).remediation_plan || []);
      document.getElementById("remediationList").innerHTML = remediation.length ? remediation.map(item => `
        <li><span class="badge ${{statusClass(item.priority === "high" ? "blocked" : "pending")}}">${{escapeHtml(item.priority)}}</span> ${{escapeHtml(item.action)}}</li>
      `).join("") : "<li>当前没有 remediation 项</li>";

      const ops = data.ops_status || {{}};
      document.getElementById("opsNote").textContent =
        `trade_date=${{data.trade_date || "n/a"}} | blockers=${{(ops.blockers || []).length}} | warnings=${{(ops.warnings || []).length}}`;

      document.getElementById("tickerInsights").innerHTML = insights.map(item => {{
        const meta = item.metadata || {{}};
        const exec = meta.execution_profile || {{}};
        const stages = exec.analyst_stages || {{}};
        const stageSummary = Object.entries(stages).map(([name, payload]) => `${{name}}=${{Number(payload.duration_seconds || 0).toFixed(3)}}s`).join(", ");
        return `
          <article class="ticker-card">
            <div class="ticker-header">
              <h3>${{escapeHtml(item.ticker)}}</h3>
              <span class="badge ${{ratingClass(item.rating)}}">${{escapeHtml(item.rating)}}</span>
            </div>
            <div class="ticker-meta">
              <span>置信度: ${{fmtPct(item.confidence)}}</span>
              <span>现价: ${{fmtMoney(item.price)}}</span>
              <span>日变动: ${{fmtPct(item.change_pct)}}</span>
              <span>来源: ${{escapeHtml(item.source)}}</span>
              <span>总耗时: ${{exec.total_duration_seconds != null ? Number(exec.total_duration_seconds).toFixed(3) + "s" : "n/a"}}</span>
            </div>
            <div class="footer-note">阶段耗时: ${{escapeHtml(stageSummary || "n/a")}}</div>
            <ul>${{(item.rationale || []).map(line => `<li>${{escapeHtml(line)}}</li>`).join("")}}</ul>
          </article>
        `;
      }}).join("");

      document.getElementById("blockersList").innerHTML = (ops.blockers || []).length ? (ops.blockers || []).map(item => `<li>${{escapeHtml(item)}}</li>`).join("") : "<li>无 blocker</li>";
      document.getElementById("warningsList").innerHTML = (ops.warnings || []).length ? (ops.warnings || []).map(item => `<li>${{escapeHtml(item)}}</li>`).join("") : "<li>无 warning</li>";
      document.getElementById("notesList").innerHTML = (ops.notes || []).length ? (ops.notes || []).map(item => `<li>${{escapeHtml(item)}}</li>`).join("") : "<li>无备注</li>";
      document.getElementById("artifactList").innerHTML = Object.entries(data.artifact_paths || {{}}).map(([key, value]) => `<li>${{escapeHtml(key)}}: ${{escapeHtml(value)}}</li>`).join("");
    }}
    function renderTickerModal(detail) {{
      document.getElementById("modalTitle").textContent = `${{detail.ticker}} 详情`;
      document.getElementById("modalSubtitle").textContent = `trade_date=${{detail.trade_date || "n/a"}}`;
      const signal = detail.signal || {{}};
      const market = detail.market || {{}};
      document.getElementById("modalSummaryGrid").innerHTML = [
        ["评级", signal.rating],
        ["置信度", fmtPct(signal.confidence)],
        ["入场时机", signal.entry_timing],
        ["来源", signal.source],
        ["现价", fmtMoney(market.price)],
        ["5日收益", fmtPct(market.five_day_return)],
        ["20日高点", fmtMoney(market.twenty_day_high)],
        ["20日低点", fmtMoney(market.twenty_day_low)],
      ].map(([title, value]) => `
        <div class="mini-card">
          <strong>${{escapeHtml(title)}}</strong>
          <span>${{escapeHtml(value ?? "n/a")}}</span>
        </div>
      `).join("");
      renderDetailChart(detail.trend_points || []);
      if (detail.trend_error) {{
        document.getElementById("modalTrendCaption").textContent =
          `走势图状态: ${{escapeHtml(detail.trend_error)}}`;
      }}
      document.getElementById("modalRationale").innerHTML =
        (detail.rationale || []).map(line => `<li>${{escapeHtml(line)}}</li>`).join("") || "<li>暂无判断依据</li>";
      const compare = detail.optimized_reference || {{}};
      document.getElementById("modalPathCompare").innerHTML = [
        ["优化 live", (compare.optimized || {{}}).thesis],
        ["严格参考", (compare.reference || {{}}).thesis],
      ].map(([label, value]) => `<li><strong>${{escapeHtml(label)}}</strong>: ${{escapeHtml(value || "n/a")}}</li>`).join("");
      document.getElementById("tickerModal").classList.add("visible");
      document.getElementById("tickerModal").setAttribute("aria-hidden", "false");
    }}
    function closeTickerModal() {{
      document.getElementById("tickerModal").classList.remove("visible");
      document.getElementById("tickerModal").setAttribute("aria-hidden", "true");
    }}
    async function openTickerModal(ticker) {{
      try {{
        let detail = null;
        if (API_PATH) {{
          const res = await fetch(`/api/ticker-detail.json?ticker=${{encodeURIComponent(ticker)}}&_ts=` + Date.now());
          if (res.ok) {{
            detail = await res.json();
          }}
        }}
        if (!detail) {{
          const found = (currentPayload.ticker_insights || []).find(item => item.ticker === ticker);
          detail = {{
            ticker,
            trade_date: currentPayload.trade_date,
            signal: found || {{}},
            market: found || {{}},
            rationale: found?.rationale || [],
            optimized_reference: found?.optimized_reference || {{}},
            trend_points: [],
          }};
        }}
        renderTickerModal(detail);
      }} catch (err) {{
        console.error(err);
      }}
    }}
    async function fetchLatest() {{
      if (!API_PATH) return INITIAL_DATA;
      const res = await fetch(API_PATH + "?_ts=" + Date.now());
      if (!res.ok) throw new Error("dashboard fetch failed: " + res.status);
      return await res.json();
    }}
    async function refreshDashboard() {{
      try {{
        const data = await fetchLatest();
        render(data);
      }} catch (err) {{
        console.error(err);
      }}
    }}
    document.getElementById("refreshBtn").addEventListener("click", refreshDashboard);
    document.getElementById("watchlistBody").addEventListener("click", event => {{
      const button = event.target.closest("[data-open-ticker]");
      if (!button) return;
      openTickerModal(button.getAttribute("data-open-ticker"));
    }});
    document.getElementById("modalCloseBtn").addEventListener("click", closeTickerModal);
    document.getElementById("tickerModal").addEventListener("click", event => {{
      if (event.target.id === "tickerModal") closeTickerModal();
    }});
    document.getElementById("toggleAutoBtn").addEventListener("click", () => {{
      const button = document.getElementById("toggleAutoBtn");
      if (autoRefreshTimer) {{
        clearInterval(autoRefreshTimer);
        autoRefreshTimer = null;
        button.textContent = "开启自动刷新";
        return;
      }}
      const interval = AUTO_REFRESH_MS || 30000;
      autoRefreshTimer = setInterval(refreshDashboard, interval);
      button.textContent = "关闭自动刷新";
      refreshDashboard();
    }});
    render(INITIAL_DATA);
    if (API_PATH) refreshDashboard();
  </script>
</body>
</html>
"""


def build_user_dashboard(
    *,
    output_dir: Path,
    live_smoke_result_path: Path | None = None,
    batch_summary_path: Path | None = None,
    go_live_package_path: Path | None = None,
    ops_status_path: Path | None = None,
    live_path_regression_path: Path | None = None,
) -> dict[str, str]:
    payload = _safe_dashboard_payload(
        lambda: build_user_dashboard_payload(
            live_smoke_result_path=live_smoke_result_path,
            batch_summary_path=batch_summary_path,
            go_live_package_path=go_live_package_path,
            ops_status_path=ops_status_path,
            live_path_regression_path=live_path_regression_path,
        )
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    html_path = output_dir / "index.html"
    data_path = output_dir / "dashboard_data.json"
    html_path.write_text(_html_template(payload), encoding="utf-8")
    data_path.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    return {
        "html_path": str(html_path),
        "data_path": str(data_path),
    }


def serve_user_dashboard(
    *,
    host: str,
    port: int,
    live_smoke_result_path: Path | None = None,
    batch_summary_path: Path | None = None,
    go_live_package_path: Path | None = None,
    ops_status_path: Path | None = None,
    live_path_regression_path: Path | None = None,
    auto_refresh_seconds: int = 30,
) -> None:
    def _payload() -> dict:
        return build_user_dashboard_payload(
            live_smoke_result_path=live_smoke_result_path,
            batch_summary_path=batch_summary_path,
            go_live_package_path=go_live_package_path,
            ops_status_path=ops_status_path,
            live_path_regression_path=live_path_regression_path,
        )

    state = {
        "last_payload": _safe_dashboard_payload(_payload),
    }

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, _format, *_args):
            return

        def _write_bytes(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path in {"/", "/index.html"}:
                state["last_payload"] = _safe_dashboard_payload(_payload, previous_payload=state["last_payload"])
                body = _html_template(
                    state["last_payload"],
                    api_path="/api/dashboard.json",
                    auto_refresh_seconds=auto_refresh_seconds,
                ).encode("utf-8")
                self._write_bytes(200, body, "text/html; charset=utf-8")
                return
            if parsed.path == "/api/dashboard.json":
                state["last_payload"] = _safe_dashboard_payload(_payload, previous_payload=state["last_payload"])
                payload = state["last_payload"]
                body = json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")
                self._write_bytes(200, body, "application/json; charset=utf-8")
                return
            if parsed.path == "/api/ticker-detail.json":
                state["last_payload"] = _safe_dashboard_payload(_payload, previous_payload=state["last_payload"])
                ticker = str((parse_qs(parsed.query).get("ticker") or [""])[0]).strip().upper()
                payload = build_ticker_detail_payload(
                    base_payload=state["last_payload"],
                    ticker=ticker,
                )
                body = json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")
                self._write_bytes(200, body, "application/json; charset=utf-8")
                return
            if parsed.path == "/healthz":
                body = json.dumps({"ok": True, "query": parse_qs(parsed.query)}).encode("utf-8")
                self._write_bytes(200, body, "application/json; charset=utf-8")
                return
            self._write_bytes(404, b"not found", "text/plain; charset=utf-8")

    server = ThreadingHTTPServer((host, port), _Handler)
    try:
        server.serve_forever()
    finally:
        server.server_close()
