from __future__ import annotations

from datetime import datetime

import pandas as pd
from stockstats import wrap

from .config import get_config, get_historical_data_provider


INDICATOR_DESCRIPTIONS = {
    "close_50_sma": "50 SMA: medium-term trend indicator.",
    "close_200_sma": "200 SMA: long-term trend benchmark.",
    "close_10_ema": "10 EMA: responsive short-term average.",
    "macd": "MACD: momentum via differences of EMAs.",
    "macds": "MACD Signal: EMA smoothing of the MACD line.",
    "macdh": "MACD Histogram: gap between MACD and its signal.",
    "rsi": "RSI: momentum measure for overbought/oversold conditions.",
    "boll": "Bollinger Middle: 20 SMA basis for Bollinger Bands.",
    "boll_ub": "Bollinger Upper Band: breakout or overbought reference.",
    "boll_lb": "Bollinger Lower Band: oversold reference.",
    "atr": "ATR: average true range volatility measure.",
    "vwma": "VWMA: moving average weighted by volume.",
    "mfi": "MFI: momentum indicator using price and volume.",
}


def historical_mode_enabled() -> bool:
    return bool(get_config().get("historical_mode"))


def get_safe_historical_provider():
    provider = get_historical_data_provider()
    if provider is None:
        raise RuntimeError(
            "Historical mode is enabled but no HistoricalDataProvider is configured."
        )
    return provider


def format_bars_as_csv(symbol: str, start_date: str, end_date: str) -> str:
    provider = get_safe_historical_provider()
    bars = provider.get_daily_bars(symbol, start_date, end_date)
    if bars.empty:
        return f"No historical data found for symbol '{symbol}' between {start_date} and {end_date}"

    frame = bars.rename(
        columns={
            "date": "Date",
            "open": "Open",
            "high": "High",
            "low": "Low",
            "close": "Close",
            "volume": "Volume",
        }
    ).copy()
    frame["Date"] = frame["Date"].dt.strftime("%Y-%m-%d")
    header = f"# Historical stock data for {symbol.upper()} from {start_date} to {end_date}\n"
    header += f"# Total records: {len(frame)}\n\n"
    return header + frame.to_csv(index=False)


def format_news_items(symbol: str, start_date: str, end_date: str) -> str:
    provider = get_safe_historical_provider()
    items = provider.get_news_items(symbol, start_date, end_date)
    if not items:
        return f"No historical news found for {symbol} between {start_date} and {end_date}"

    lines = [f"## {symbol.upper()} News, from {start_date} to {end_date}:", ""]
    for item in items:
        lines.append(f"### {item.title} (source: {item.source})")
        lines.append(f"Published: {item.published_at.strftime('%Y-%m-%d %H:%M:%S')}")
        if item.summary:
            lines.append(item.summary)
        if item.url:
            lines.append(f"Link: {item.url}")
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def format_global_news_items(curr_date: str, look_back_days: int, limit: int) -> str:
    provider = get_safe_historical_provider()
    items = provider.get_global_news_items(curr_date, lookback_days=look_back_days, limit=limit)
    if not items:
        return f"No global historical news found for {curr_date}"

    start_date = (
        pd.Timestamp(datetime.strptime(curr_date, "%Y-%m-%d")) - pd.Timedelta(days=look_back_days)
    ).strftime("%Y-%m-%d")
    lines = [f"## Global Market News, from {start_date} to {curr_date}:", ""]
    for item in items:
        lines.append(f"### {item.title} (source: {item.source})")
        lines.append(f"Published: {item.published_at.strftime('%Y-%m-%d %H:%M:%S')}")
        if item.summary:
            lines.append(item.summary)
        if item.url:
            lines.append(f"Link: {item.url}")
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def format_fundamentals_snapshot(symbol: str, curr_date: str) -> str:
    provider = get_safe_historical_provider()
    snapshot = provider.get_fundamentals_snapshot(symbol, curr_date)
    metrics = snapshot.get("metrics", {})
    filing = snapshot.get("filing") or {}

    lines = [
        f"# Point-in-time fundamentals for {snapshot.get('ticker', symbol.upper())}",
        f"As of date: {snapshot.get('as_of_date', curr_date)}",
    ]
    if snapshot.get("company_name"):
        lines.append(f"Company: {snapshot['company_name']}")
    if snapshot.get("cik"):
        lines.append(f"CIK: {snapshot['cik']}")
    if filing:
        lines.append(f"Latest filing available: {filing.get('form')} filed {filing.get('filed')}")
        if filing.get("report_date"):
            lines.append(f"Reporting period end: {filing.get('report_date')}")
    lines.append("")

    if not metrics:
        lines.append("No point-in-time metrics were available.")
    else:
        for key, value in sorted(metrics.items()):
            lines.append(f"{key}: {value}")
    return "\n".join(lines)


def format_statement_snapshot(symbol: str, curr_date: str, statement_type: str) -> str:
    provider = get_safe_historical_provider()
    snapshot = provider.get_statement_snapshot(symbol, curr_date, statement_type)
    title_map = {
        "balance_sheet": "Point-in-time balance sheet summary",
        "cashflow": "Point-in-time cash flow summary",
        "income_statement": "Point-in-time income statement summary",
    }
    lines = [
        f"# {title_map.get(statement_type, statement_type)} for {snapshot.get('ticker', symbol.upper())}",
        f"As of date: {snapshot.get('as_of_date', curr_date)}",
    ]
    filing = snapshot.get("filing") or {}
    if filing:
        lines.append(f"Latest filing available: {filing.get('form')} filed {filing.get('filed')}")
    lines.append("")
    metrics = snapshot.get("metrics", {})
    if not metrics:
        lines.append("No point-in-time metrics were available.")
    else:
        for key, value in sorted(metrics.items()):
            lines.append(f"{key}: {value}")
    return "\n".join(lines)


def unsupported_historical_statement_message(statement_name: str, symbol: str, curr_date: str) -> str:
    return (
        f"Point-in-time {statement_name} data is not safely available for {symbol.upper()} "
        f"on {curr_date} in historical mode. Use get_fundamentals instead."
    )


def format_indicator_values(symbol: str, indicator: str, curr_date: str, look_back_days: int) -> str:
    provider = get_safe_historical_provider()
    history_lookback = max(look_back_days, 252)
    bars = provider.get_bars_until(symbol, curr_date, lookback_days=history_lookback)
    if bars.empty:
        return f"No historical price data found for {symbol} up to {curr_date}"

    frame = bars.rename(
        columns={
            "date": "Date",
            "open": "Open",
            "high": "High",
            "low": "Low",
            "close": "Close",
            "volume": "Volume",
        }
    ).copy()
    frame["Date"] = pd.to_datetime(frame["Date"])
    stock = wrap(frame)
    stock["Date"] = stock["Date"].dt.strftime("%Y-%m-%d")
    stock[indicator]

    end_dt = pd.Timestamp(datetime.strptime(curr_date, "%Y-%m-%d"))
    start_dt = end_dt - pd.Timedelta(days=look_back_days)
    lines = []
    current_dt = end_dt
    while current_dt >= start_dt:
        date_str = current_dt.strftime("%Y-%m-%d")
        row = stock[stock["Date"] == date_str]
        if row.empty:
            lines.append(f"{date_str}: N/A: Not a trading day (weekend or holiday)")
        else:
            value = row.iloc[0][indicator]
            if pd.isna(value):
                value = "N/A"
            lines.append(f"{date_str}: {value}")
        current_dt -= pd.Timedelta(days=1)

    description = INDICATOR_DESCRIPTIONS.get(indicator, "No description available.")
    return (
        f"## {indicator} values from {start_dt.strftime('%Y-%m-%d')} to {curr_date}:\n\n"
        + "\n".join(lines)
        + "\n\n"
        + description
    )
