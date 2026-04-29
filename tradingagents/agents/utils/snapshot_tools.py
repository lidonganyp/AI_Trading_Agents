from __future__ import annotations

from datetime import datetime, timezone
from io import StringIO
import json
import hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import yfinance as yf
from langchain_core.tools import tool

from tradingagents.agents.utils.compact_json import compact_json_dumps
from tradingagents.agents.utils.tool_compaction import (
    compact_fundamentals_output,
    compact_news_output,
    compact_statement_output,
)
from tradingagents.dataflows import create_historical_data_provider
from tradingagents.dataflows.config import get_config
from tradingagents.dataflows.config import get_historical_data_provider
from tradingagents.dataflows.interface import route_to_vendor
from tradingagents.dataflows.stockstats_utils import yf_retry
from tradingagents.dataflows.yfinance_news import (
    get_global_news_yfinance,
    get_news_yfinance,
)


def _historical_provider():
    return get_historical_data_provider()


def _snapshot_cache_dir(kind: str) -> Path:
    config = get_config()
    cache_root = Path(config.get("data_cache_dir", "dataflows/data_cache")) / "snapshots" / kind
    cache_root.mkdir(parents=True, exist_ok=True)
    return cache_root


def _snapshot_cache_path(kind: str, key: dict) -> Path:
    digest = hashlib.sha1(
        json.dumps(key, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return _snapshot_cache_dir(kind) / f"{digest}.json"


def _read_snapshot_cache(kind: str, key: dict, *, ttl_seconds: int | None) -> dict | None:
    path = _snapshot_cache_path(kind, key)
    if not path.exists():
        return None
    if ttl_seconds is not None:
        age = datetime.now(timezone.utc).timestamp() - path.stat().st_mtime
        if age > ttl_seconds:
            return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _with_snapshot_meta(payload: dict, *, kind: str, cache_status: str) -> dict:
    enriched = dict(payload)
    enriched["snapshot_meta"] = {
        "kind": kind,
        "cache_status": cache_status,
        "source": kind,
    }
    return enriched


def _get_cached_snapshot(
    kind: str,
    key: dict,
    *,
    ttl_seconds: int | None,
    builder,
) -> dict:
    cached = _read_snapshot_cache(kind, key, ttl_seconds=ttl_seconds)
    if cached is not None:
        return _with_snapshot_meta(cached, kind=kind, cache_status="hit")

    stale = _read_snapshot_cache(kind, key, ttl_seconds=None)
    try:
        payload = builder()
    except Exception:
        if stale is not None:
            return _with_snapshot_meta(stale, kind=kind, cache_status="stale_fallback")
        raise

    if payload.get("status") == "ok":
        _write_snapshot_cache(kind, key, payload)
    return _with_snapshot_meta(payload, kind=kind, cache_status="fresh")


def _write_snapshot_cache(kind: str, key: dict, payload: dict) -> None:
    path = _snapshot_cache_path(kind, key)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def _should_use_historical_fast_path(curr_date: str) -> bool:
    try:
        return datetime.strptime(curr_date, "%Y-%m-%d").date() < datetime.now(timezone.utc).date()
    except ValueError:
        return False


def _historical_provider_for_date(curr_date: str, *, allow_current_date: bool = False):
    provider = _historical_provider()
    if provider is not None:
        return provider
    if not allow_current_date and not _should_use_historical_fast_path(curr_date):
        return None

    config = dict(get_config())
    config["historical_mode"] = True
    return create_historical_data_provider(config=config)


def _normalize_price_frame(frame: pd.DataFrame) -> pd.DataFrame:
    columns = {column.lower(): column for column in frame.columns}
    date_col = columns.get("date") or columns.get("timestamp")
    open_col = columns.get("open")
    high_col = columns.get("high")
    low_col = columns.get("low")
    close_col = columns.get("close")
    volume_col = columns.get("volume")
    if not date_col or not close_col:
        raise ValueError("price frame missing date/close columns")

    normalized = pd.DataFrame(
        {
            "date": pd.to_datetime(frame[date_col]),
            "open": pd.to_numeric(frame[open_col], errors="coerce") if open_col else None,
            "high": pd.to_numeric(frame[high_col], errors="coerce") if high_col else None,
            "low": pd.to_numeric(frame[low_col], errors="coerce") if low_col else None,
            "close": pd.to_numeric(frame[close_col], errors="coerce"),
            "volume": pd.to_numeric(frame[volume_col], errors="coerce") if volume_col else None,
        }
    )
    return normalized.dropna(subset=["date", "close"]).sort_values("date").reset_index(drop=True)


def _load_price_frame(symbol: str, curr_date: str, look_back_days: int) -> pd.DataFrame:
    provider = _historical_provider_for_date(curr_date)
    if provider is not None:
        return provider.get_bars_until(
            symbol,
            curr_date,
            lookback_days=max(look_back_days, 260),
        ).copy()

    end_dt = datetime.strptime(curr_date, "%Y-%m-%d")
    start_dt = end_dt - pd.Timedelta(days=max(look_back_days, 260))
    raw = route_to_vendor(
        "get_stock_data",
        symbol,
        start_dt.strftime("%Y-%m-%d"),
        curr_date,
    )
    frame = pd.read_csv(StringIO(raw), comment="#")
    return _normalize_price_frame(frame)


def _market_snapshot_payload(symbol: str, curr_date: str, look_back_days: int) -> dict:
    frame = _load_price_frame(symbol, curr_date, look_back_days)
    if frame.empty:
        return {"status": "error", "message": f"no market data for {symbol}"}

    close = frame["close"]
    high = frame["high"] if "high" in frame else pd.Series(dtype=float)
    low = frame["low"] if "low" in frame else pd.Series(dtype=float)
    volume = frame["volume"] if "volume" in frame else pd.Series(dtype=float)

    ema12 = close.ewm(span=12, adjust=False, min_periods=12).mean()
    ema26 = close.ewm(span=26, adjust=False, min_periods=26).mean()
    macd = ema12 - ema26
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    avg_loss = loss.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rs = avg_gain / avg_loss.replace(0, pd.NA)
    middle = close.rolling(window=20, min_periods=20).mean()
    std = close.rolling(window=20, min_periods=20).std()
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    latest = frame.iloc[-1]
    recent = frame.tail(5)
    lookback_slice = frame.tail(min(len(frame), max(look_back_days, 20)))

    return {
        "status": "ok",
        "symbol": symbol.upper(),
        "latest_bar": {
            "date": latest["date"].strftime("%Y-%m-%d"),
            "open": _float(latest.get("open")),
            "high": _float(latest.get("high")),
            "low": _float(latest.get("low")),
            "close": _float(latest.get("close")),
            "volume": _float(latest.get("volume")),
        },
        "derived_indicators": {
            "close_10_ema": _float(close.ewm(span=10, adjust=False, min_periods=10).mean().iloc[-1]),
            "close_50_sma": _float(close.rolling(window=50, min_periods=50).mean().iloc[-1]),
            "close_200_sma": _float(close.rolling(window=200, min_periods=200).mean().iloc[-1]),
            "macd": _float(macd.iloc[-1]),
            "rsi": _float((100 - (100 / (1 + rs))).iloc[-1]),
            "boll_ub": _float((middle + (2 * std)).iloc[-1]),
            "boll_lb": _float((middle - (2 * std)).iloc[-1]),
            "atr": _float(tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().iloc[-1]),
            "vwma": _float(
                (
                    (close * volume).rolling(window=20, min_periods=20).sum()
                    / volume.rolling(window=20, min_periods=20).sum()
                ).iloc[-1]
            ),
        },
        "window_stats": {
            "return_pct": _pct(lookback_slice["close"].iloc[0], lookback_slice["close"].iloc[-1]),
            "high": _float(lookback_slice["high"].max()),
            "low": _float(lookback_slice["low"].min()),
            "avg_volume": _float(lookback_slice["volume"].mean()),
        },
        "recent_closes": [
            {"date": row["date"].strftime("%Y-%m-%d"), "close": _float(row["close"])}
            for _, row in recent.iterrows()
        ],
    }


def _get_market_snapshot_payload(
    symbol: str,
    curr_date: str,
    look_back_days: int,
) -> dict:
    historical = _should_use_historical_fast_path(curr_date)
    cache_key = {
        "symbol": symbol.upper(),
        "curr_date": curr_date,
        "look_back_days": int(look_back_days),
    }
    return _get_cached_snapshot(
        "market",
        cache_key,
        ttl_seconds=None if historical else int(get_config().get("market_snapshot_cache_ttl_seconds", 900)),
        builder=lambda: _market_snapshot_payload(symbol, curr_date, look_back_days),
    )


def _load_company_news_payload(ticker: str, curr_date: str, look_back_days: int, limit: int) -> dict:
    provider = _historical_provider()
    if provider is not None:
        start_dt = (datetime.strptime(curr_date, "%Y-%m-%d") - pd.Timedelta(days=look_back_days)).strftime("%Y-%m-%d")
        items = provider.get_news_items(ticker, start_dt, curr_date, limit=limit)
        return {
            "status": "ok",
            "article_count": len(items),
            "articles": [
                {
                    "title": item.title[:180],
                    "published_at": item.published_at.strftime("%Y-%m-%d %H:%M:%S"),
                    "source": item.source,
                    "summary": item.summary[:240],
                    "link": item.url,
                }
                for item in items
            ],
        }

    start_dt = (datetime.strptime(curr_date, "%Y-%m-%d") - pd.Timedelta(days=look_back_days)).strftime("%Y-%m-%d")
    raw_payload = route_to_vendor("get_news", ticker, start_dt, curr_date, limit)
    filtered_payload = _filter_company_news_vendor_payload(raw_payload, ticker=ticker, limit=limit)
    return json.loads(
        compact_news_output(filtered_payload)
    )


def _load_macro_news_payload(curr_date: str, look_back_days: int, limit: int) -> dict:
    provider = _historical_provider()
    if provider is not None:
        items = provider.get_global_news_items(curr_date, lookback_days=look_back_days, limit=limit)
        return {
            "status": "ok",
            "article_count": len(items),
            "articles": [
                {
                    "title": item.title[:180],
                    "published_at": item.published_at.strftime("%Y-%m-%d %H:%M:%S"),
                    "source": item.source,
                    "summary": item.summary[:240],
                    "link": item.url,
                }
                for item in items
            ],
        }

    return json.loads(
        compact_news_output(route_to_vendor("get_global_news", curr_date, look_back_days, limit))
    )


def _filter_company_news_vendor_payload(raw_payload, *, ticker: str, limit: int) -> str:
    if not isinstance(raw_payload, str):
        return raw_payload

    try:
        parsed = json.loads(raw_payload)
    except Exception:
        return raw_payload

    feed = parsed.get("feed")
    if not isinstance(feed, list):
        return raw_payload

    normalized_ticker = ticker.strip().upper()
    matched: list[tuple[float, dict]] = []
    saw_ticker_sentiment = False
    for item in feed:
        sentiments = item.get("ticker_sentiment") or []
        if sentiments:
            saw_ticker_sentiment = True
        target_entry = next(
            (
                entry
                for entry in sentiments
                if str(entry.get("ticker", "")).strip().upper() == normalized_ticker
            ),
            None,
        )
        if target_entry is None:
            continue
        try:
            relevance = float(target_entry.get("relevance_score", 0.0) or 0.0)
        except Exception:
            relevance = 0.0
        matched.append((relevance, item))

    if saw_ticker_sentiment:
        matched.sort(key=lambda item: item[0], reverse=True)
        min_relevance = float(get_config().get("company_news_min_relevance_score", 0.65))
        filtered = [item for relevance, item in matched if relevance >= min_relevance]
        selected = filtered or [item for _relevance, item in matched]
        parsed["feed"] = selected[: max(1, int(limit))]
        return json.dumps(parsed)

    parsed["feed"] = feed[: max(1, int(limit))]
    return json.dumps(parsed)


def _company_news_cache_key(
    ticker: str,
    curr_date: str,
    look_back_days: int,
    limit: int,
) -> dict:
    return {
        "ticker": ticker.upper(),
        "curr_date": curr_date,
        "look_back_days": int(look_back_days),
        "limit": int(limit),
    }


def _group_company_news_vendor_payload(
    raw_payload,
    *,
    tickers: list[str],
    limit: int,
) -> dict[str, dict]:
    if not isinstance(raw_payload, str):
        return {}

    try:
        parsed = json.loads(raw_payload)
    except Exception:
        return {}

    feed = parsed.get("feed")
    if not isinstance(feed, list):
        return {}

    watched = {ticker.strip().upper() for ticker in tickers if ticker.strip()}
    min_relevance = float(get_config().get("company_news_min_relevance_score", 0.65))
    grouped: dict[str, list[tuple[float, dict]]] = {ticker: [] for ticker in watched}
    for item in feed:
        sentiments = item.get("ticker_sentiment") or []
        if not isinstance(sentiments, list):
            continue
        for entry in sentiments:
            ticker = str(entry.get("ticker", "")).strip().upper()
            if ticker not in watched:
                continue
            try:
                relevance = float(entry.get("relevance_score", 0.0) or 0.0)
            except Exception:
                relevance = 0.0
            if relevance < min_relevance:
                continue
            grouped[ticker].append((relevance, item))

    payloads: dict[str, dict] = {}
    for ticker, entries in grouped.items():
        entries.sort(key=lambda item: item[0], reverse=True)
        limited_feed = [item for _relevance, item in entries[: max(1, int(limit))]]
        payloads[ticker] = json.loads(compact_news_output(json.dumps({"feed": limited_feed})))
    return payloads


def _prefetch_company_news_pool(
    *,
    tickers: list[str],
    curr_date: str,
    look_back_days: int,
    limit: int,
) -> dict:
    normalized_tickers = [ticker.strip().upper() for ticker in tickers if ticker.strip()]
    uncovered = list(dict.fromkeys(normalized_tickers))
    requested_tickers: list[str] = []
    populated_tickers: set[str] = set()
    request_count = 0

    while uncovered:
        seed_ticker = uncovered.pop(0)
        requested_tickers.append(seed_ticker)
        request_count += 1
        start_dt = (datetime.strptime(curr_date, "%Y-%m-%d") - pd.Timedelta(days=look_back_days)).strftime("%Y-%m-%d")
        pool_limit = min(50, max(int(limit), int(limit) * max(1, len(normalized_tickers))))
        raw_payload = route_to_vendor("get_news", seed_ticker, start_dt, curr_date, pool_limit)
        grouped_payloads = _group_company_news_vendor_payload(
            raw_payload,
            tickers=normalized_tickers,
            limit=limit,
        )

        for ticker, payload in grouped_payloads.items():
            _write_snapshot_cache(
                "company_news",
                _company_news_cache_key(ticker, curr_date, look_back_days, limit),
                payload,
            )
            if payload.get("article_count", 0) > 0:
                populated_tickers.add(ticker)

        uncovered = [ticker for ticker in uncovered if ticker not in populated_tickers]

        if request_count >= len(normalized_tickers):
            break

    return {
        "requested_tickers": requested_tickers,
        "request_count": request_count,
        "populated_tickers": sorted(populated_tickers),
    }


def _get_company_news_snapshot_payload(
    ticker: str,
    curr_date: str,
    look_back_days: int,
    limit: int,
) -> dict:
    historical = _should_use_historical_fast_path(curr_date)
    return _get_cached_snapshot(
        "company_news",
        {
            "ticker": ticker.upper(),
            "curr_date": curr_date,
            "look_back_days": int(look_back_days),
            "limit": int(limit),
        },
        ttl_seconds=None if historical else int(get_config().get("news_snapshot_cache_ttl_seconds", 900)),
        builder=lambda: _load_company_news_payload(ticker, curr_date, look_back_days, limit),
    )


def _get_macro_news_snapshot_payload(
    curr_date: str,
    look_back_days: int,
    limit: int,
) -> dict:
    historical = _should_use_historical_fast_path(curr_date)
    return _get_cached_snapshot(
        "macro_news",
        {
            "curr_date": curr_date,
            "look_back_days": int(look_back_days),
            "limit": int(limit),
        },
        ttl_seconds=None if historical else int(get_config().get("news_snapshot_cache_ttl_seconds", 900)),
        builder=lambda: _load_macro_news_payload(curr_date, look_back_days, limit),
    )


def _load_combined_news_payload(ticker: str, curr_date: str, look_back_days: int, limit: int) -> dict:
    with ThreadPoolExecutor(max_workers=2) as executor:
        company_future = executor.submit(
            _get_company_news_snapshot_payload,
            ticker,
            curr_date,
            look_back_days,
            limit,
        )
        macro_future = executor.submit(
            _get_macro_news_snapshot_payload,
            curr_date,
            look_back_days,
            limit,
        )
        return {
            "status": "ok",
            "company_news": company_future.result(),
            "macro_news": macro_future.result(),
        }


def _derive_macro_news_from_company_snapshot(company_snapshot: dict, *, limit: int) -> dict:
    articles = list((company_snapshot or {}).get("articles", []))
    keywords = (
        "market",
        "economy",
        "macro",
        "inflation",
        "rate",
        "fed",
        "yield",
        "tariff",
        "supply",
        "demand",
        "regulation",
        "policy",
    )
    derived = []
    for item in articles:
        haystack = f"{item.get('title', '')} {item.get('summary', '')}".lower()
        if any(keyword in haystack for keyword in keywords):
            derived.append(dict(item))

    if not derived:
        derived = [dict(item) for item in articles[: min(2, len(articles))]]

    return {
        "status": "ok",
        "article_count": len(derived[:limit]),
        "articles": derived[:limit],
        "snapshot_meta": {
            "kind": "macro_news",
            "cache_status": "derived_from_company_news",
            "source": "company_news",
        },
    }


def _build_current_combined_news_payload(
    ticker: str,
    curr_date: str,
    look_back_days: int,
    limit: int,
) -> dict:
    company_snapshot = _get_company_news_snapshot_payload(
        ticker,
        curr_date,
        look_back_days,
        limit,
    )
    if get_config().get("enable_current_date_independent_macro_news", False):
        macro_snapshot = _get_macro_news_snapshot_payload(
            curr_date,
            look_back_days,
            limit,
        )
    else:
        macro_snapshot = _derive_macro_news_from_company_snapshot(
            company_snapshot,
            limit=limit,
        )
    return {
        "status": "ok",
        "company_news": company_snapshot,
        "macro_news": macro_snapshot,
    }


def _load_fundamental_bundle(ticker: str, curr_date: str) -> dict:
    config = get_config()
    provider = None
    if config.get("sec_api_user_agent"):
        provider = _historical_provider_for_date(curr_date, allow_current_date=True)
    else:
        provider = _historical_provider()
    if provider is not None:
        overview = provider.get_fundamentals_snapshot(ticker, curr_date)
        balance = provider.get_statement_snapshot(ticker, curr_date, "balance_sheet")
        cashflow = provider.get_statement_snapshot(ticker, curr_date, "cashflow")
        income = provider.get_statement_snapshot(ticker, curr_date, "income_statement")
        return {
            "status": "ok",
            "overview": overview,
            "balance_sheet": balance,
            "cashflow": cashflow,
            "income_statement": income,
        }

    fast_payload = _load_yfinance_fundamental_bundle(ticker)
    if fast_payload.get("status") == "ok":
        return fast_payload

    return {
        "status": "ok",
        "overview": json.loads(compact_fundamentals_output(route_to_vendor("get_fundamentals", ticker, curr_date))),
        "balance_sheet": json.loads(compact_statement_output(route_to_vendor("get_balance_sheet", ticker, "quarterly", curr_date))),
        "cashflow": json.loads(compact_statement_output(route_to_vendor("get_cashflow", ticker, "quarterly", curr_date))),
        "income_statement": json.loads(compact_statement_output(route_to_vendor("get_income_statement", ticker, "quarterly", curr_date))),
    }


def _load_yfinance_fundamental_bundle(ticker: str) -> dict:
    try:
        ticker_obj = yf.Ticker(ticker.upper())
        info = yf_retry(lambda: ticker_obj.info)
        balance_sheet = yf_retry(lambda: ticker_obj.quarterly_balance_sheet)
        cashflow = yf_retry(lambda: ticker_obj.quarterly_cashflow)
        income_statement = yf_retry(lambda: ticker_obj.quarterly_income_stmt)

        overview_payload = {
            "status": "ok",
            "metrics": {
                key: value
                for key, value in {
                    "Name": info.get("longName"),
                    "Sector": info.get("sector"),
                    "Industry": info.get("industry"),
                    "Market Cap": info.get("marketCap"),
                    "PE Ratio (TTM)": info.get("trailingPE"),
                    "Forward PE": info.get("forwardPE"),
                    "Revenue (TTM)": info.get("totalRevenue"),
                    "EBITDA": info.get("ebitda"),
                    "Profit Margin": info.get("profitMargins"),
                    "Operating Margin": info.get("operatingMargins"),
                    "Return on Equity": info.get("returnOnEquity"),
                    "Debt to Equity": info.get("debtToEquity"),
                    "Current Ratio": info.get("currentRatio"),
                    "Free Cash Flow": info.get("freeCashflow"),
                }.items()
                if value is not None
            },
        }

        def _frame_payload(frame: pd.DataFrame) -> dict:
            if frame is None or frame.empty:
                return {"status": "error", "message": "no statement data"}
            return json.loads(compact_statement_output(frame.to_csv()))

        return {
            "status": "ok",
            "overview": overview_payload,
            "balance_sheet": _frame_payload(balance_sheet),
            "cashflow": _frame_payload(cashflow),
            "income_statement": _frame_payload(income_statement),
        }
    except Exception as exc:
        return {"status": "error", "message": f"yfinance_fundamentals_failed: {exc}"}


def _get_fundamentals_snapshot_payload(
    ticker: str,
    curr_date: str,
) -> dict:
    historical = _should_use_historical_fast_path(curr_date)
    return _get_cached_snapshot(
        "fundamentals",
        {
            "ticker": ticker.upper(),
            "curr_date": curr_date,
            "sec_api_user_agent": bool(get_config().get("sec_api_user_agent")),
        },
        ttl_seconds=None if historical else int(get_config().get("fundamentals_snapshot_cache_ttl_seconds", 3600)),
        builder=lambda: _load_fundamental_bundle(ticker, curr_date),
    )


def prefetch_snapshot_dependencies(
    *,
    tickers: list[str],
    curr_date: str,
    analysts: list[str],
    market_look_back_days: int = 120,
    news_look_back_days: int = 7,
    news_limit: int = 8,
    max_workers: int = 8,
) -> dict:
    normalized_tickers = [ticker.strip().upper() for ticker in tickers if ticker.strip()]
    normalized_tickers = list(dict.fromkeys(normalized_tickers))
    normalized_analysts = {str(item).strip().lower() for item in analysts if str(item).strip()}
    if not normalized_tickers or not normalized_analysts:
        return {
            "enabled": False,
            "task_count": 0,
            "completed_count": 0,
            "error_count": 0,
            "errors": {},
            "duration_seconds": 0.0,
        }

    phase1_tasks: dict[str, callable] = {}
    phase2_tasks: dict[str, callable] = {}
    current_date_mode = not _should_use_historical_fast_path(curr_date)
    if "news" in normalized_analysts and (
        not current_date_mode or get_config().get("enable_current_date_independent_macro_news", False)
    ):
        phase1_tasks[f"macro_news:{curr_date}:{news_look_back_days}:{news_limit}"] = lambda: _get_macro_news_snapshot_payload(
            curr_date,
            news_look_back_days,
            news_limit,
        )

    for ticker in normalized_tickers:
        if "market" in normalized_analysts:
            phase1_tasks[f"market:{ticker}"] = lambda ticker=ticker: _get_market_snapshot_payload(
                ticker,
                curr_date,
                market_look_back_days,
            )
        if "fundamentals" in normalized_analysts:
            phase1_tasks[f"fundamentals:{ticker}"] = lambda ticker=ticker: _get_fundamentals_snapshot_payload(
                ticker,
                curr_date,
            )
        if current_date_mode and len(normalized_tickers) > 1 and ("social" in normalized_analysts or "news" in normalized_analysts):
            continue
        if "social" in normalized_analysts or "news" in normalized_analysts:
            phase1_tasks[f"company_news:{ticker}"] = lambda ticker=ticker: _get_company_news_snapshot_payload(
                ticker,
                curr_date,
                news_look_back_days,
                news_limit,
            )
        if "news" in normalized_analysts:
            phase2_tasks[f"combined_news:{ticker}"] = lambda ticker=ticker: get_combined_news_snapshot.invoke(
                {
                    "ticker": ticker,
                    "curr_date": curr_date,
                    "look_back_days": news_look_back_days,
                    "limit": news_limit,
                }
            )

    if current_date_mode and len(normalized_tickers) > 1 and ("social" in normalized_analysts or "news" in normalized_analysts):
        phase1_tasks[f"company_news_pool:{curr_date}"] = lambda: _prefetch_company_news_pool(
            tickers=normalized_tickers,
            curr_date=curr_date,
            look_back_days=news_look_back_days,
            limit=news_limit,
        )

    started = datetime.now(timezone.utc).timestamp()
    phase1_summary = _run_prefetch_tasks(phase1_tasks, max_workers=max_workers)
    phase2_summary = _run_prefetch_tasks(phase2_tasks, max_workers=max_workers)
    errors = dict(phase1_summary["errors"])
    errors.update(phase2_summary["errors"])

    return {
        "enabled": True,
        "task_count": len(phase1_tasks) + len(phase2_tasks),
        "completed_count": phase1_summary["completed_count"] + phase2_summary["completed_count"],
        "error_count": len(errors),
        "errors": errors,
        "duration_seconds": round(datetime.now(timezone.utc).timestamp() - started, 6),
        "phase1": phase1_summary,
        "phase2": phase2_summary,
    }


def _run_prefetch_tasks(tasks: dict[str, callable], *, max_workers: int) -> dict:
    if not tasks:
        return {
            "task_count": 0,
            "completed_count": 0,
            "error_count": 0,
            "errors": {},
            "duration_seconds": 0.0,
        }

    started = datetime.now(timezone.utc).timestamp()
    errors: dict[str, str] = {}
    completed = 0
    worker_count = max(1, min(int(max_workers), len(tasks)))
    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        futures = {executor.submit(task): key for key, task in tasks.items()}
        for future, key in list(futures.items()):
            try:
                future.result()
                completed += 1
            except Exception as exc:
                errors[key] = str(exc)
    return {
        "task_count": len(tasks),
        "completed_count": completed,
        "error_count": len(errors),
        "errors": errors,
        "duration_seconds": round(datetime.now(timezone.utc).timestamp() - started, 6),
    }


@tool
def get_market_snapshot(
    symbol: str,
    curr_date: str,
    look_back_days: int = 90,
) -> str:
    """Return one compact market snapshot with bars and common indicators."""
    payload = _get_market_snapshot_payload(symbol, curr_date, look_back_days)
    return compact_json_dumps(payload)


@tool
def get_company_news_snapshot(
    ticker: str,
    curr_date: str,
    look_back_days: int = 7,
    limit: int = 8,
) -> str:
    """Return one compact company-news snapshot for sentiment work."""
    payload = _get_company_news_snapshot_payload(
        ticker,
        curr_date,
        look_back_days,
        limit,
    )
    return compact_json_dumps(payload)


@tool
def get_combined_news_snapshot(
    ticker: str,
    curr_date: str,
    look_back_days: int = 7,
    limit: int = 8,
) -> str:
    """Return one compact bundle of company and macro news."""
    historical = _should_use_historical_fast_path(curr_date)
    payload = _get_cached_snapshot(
        "combined_news",
        {
            "ticker": ticker.upper(),
            "curr_date": curr_date,
            "look_back_days": int(look_back_days),
            "limit": int(limit),
        },
        ttl_seconds=None if historical else int(get_config().get("news_snapshot_cache_ttl_seconds", 900)),
        builder=lambda: (
            _load_combined_news_payload(ticker, curr_date, look_back_days, limit)
            if historical
            else _build_current_combined_news_payload(ticker, curr_date, look_back_days, limit)
        ),
    )
    return compact_json_dumps(payload)


@tool
def get_fundamentals_snapshot_bundle(
    ticker: str,
    curr_date: str,
) -> str:
    """Return one compact bundle of overview and statement snapshots."""
    payload = _get_fundamentals_snapshot_payload(ticker, curr_date)
    return compact_json_dumps(payload)


def _float(value) -> float | None:
    try:
        if value is None or pd.isna(value):
            return None
        return round(float(value), 6)
    except Exception:
        return None


def _pct(start_value, end_value) -> float | None:
    start_num = _float(start_value)
    end_num = _float(end_value)
    if start_num in (None, 0.0) or end_num is None:
        return None
    return round(((end_num / start_num) - 1.0) * 100.0, 4)
