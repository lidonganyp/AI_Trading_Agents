import os
import threading
from datetime import datetime
from io import StringIO

import pandas as pd

from .alpha_vantage_common import AlphaVantageRateLimitError, _make_api_request
from .config import get_config

_CACHE_LOCK = threading.Lock()


def get_daily_stock_cache_path(symbol: str) -> str:
    config = get_config()
    os.makedirs(config["data_cache_dir"], exist_ok=True)
    return os.path.join(
        config["data_cache_dir"],
        f"{symbol.upper()}-AlphaVantage-daily-full.csv",
    )


def load_daily_stock_data(symbol: str, *, refresh_if_stale: bool = True) -> pd.DataFrame:
    """Load full daily OHLCV data from cache or Alpha Vantage free endpoint."""
    cache_path = get_daily_stock_cache_path(symbol)

    with _CACHE_LOCK:
        if os.path.exists(cache_path):
            data = pd.read_csv(cache_path, parse_dates=["Date"])
            data = _normalize_daily_stock_frame(data)
            if refresh_if_stale and not _cache_refreshed_today(cache_path):
                data = _refresh_cached_daily_stock_data(symbol, cache_path, existing=data)
        else:
            data = _refresh_cached_daily_stock_data(symbol, cache_path, existing=None)

    return data.sort_values("Date").reset_index(drop=True)


def _cache_refreshed_today(cache_path: str) -> bool:
    modified_at = datetime.fromtimestamp(os.path.getmtime(cache_path))
    return modified_at.date() == datetime.utcnow().date()


def _normalize_daily_stock_frame(data: pd.DataFrame) -> pd.DataFrame:
    frame = data.rename(
        columns={
            "timestamp": "Date",
            "open": "Open",
            "high": "High",
            "low": "Low",
            "close": "Close",
            "volume": "Volume",
        }
    ).copy()
    frame["Date"] = pd.to_datetime(frame["Date"])
    return frame.sort_values("Date").drop_duplicates(subset=["Date"]).reset_index(drop=True)


def _fetch_daily_stock_frame(symbol: str, *, outputsize: str) -> pd.DataFrame:
    response = _make_api_request(
        "TIME_SERIES_DAILY",
        {
            "symbol": symbol.upper(),
            "outputsize": outputsize,
            "datatype": "csv",
        },
    )
    return _normalize_daily_stock_frame(pd.read_csv(StringIO(response)))


def _refresh_cached_daily_stock_data(
    symbol: str,
    cache_path: str,
    *,
    existing: pd.DataFrame | None,
) -> pd.DataFrame:
    try:
        if existing is None or existing.empty:
            try:
                refreshed = _fetch_daily_stock_frame(symbol, outputsize="full")
            except ValueError as exc:
                message = str(exc).lower()
                if "premium" in message or "outputsize=full" in message:
                    refreshed = _fetch_daily_stock_frame(symbol, outputsize="compact")
                else:
                    raise
        else:
            refreshed = _fetch_daily_stock_frame(symbol, outputsize="compact")
            refreshed = pd.concat([existing, refreshed], ignore_index=True)
    except (AlphaVantageRateLimitError, ValueError):
        if existing is None:
            raise
        refreshed = existing

    refreshed = _normalize_daily_stock_frame(refreshed)
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    refreshed.to_csv(cache_path, index=False)
    return refreshed

def get_stock(
    symbol: str,
    start_date: str,
    end_date: str
) -> str:
    """
    Returns raw daily OHLCV values, adjusted close values, and historical split/dividend events
    filtered to the specified date range.

    Args:
        symbol: The name of the equity. For example: symbol=IBM
        start_date: Start date in yyyy-mm-dd format
        end_date: End date in yyyy-mm-dd format

    Returns:
        CSV string containing the daily adjusted time series data filtered to the date range.
    """
    start_dt = datetime.strptime(start_date, "%Y-%m-%d")
    end_dt = datetime.strptime(end_date, "%Y-%m-%d")

    data = load_daily_stock_data(symbol)
    filtered = data[(data["Date"] >= start_dt) & (data["Date"] <= end_dt)].copy()
    filtered = filtered.rename(
        columns={
            "Date": "timestamp",
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Volume": "volume",
        }
    )
    filtered["timestamp"] = filtered["timestamp"].dt.strftime("%Y-%m-%d")

    return filtered.to_csv(index=False)
