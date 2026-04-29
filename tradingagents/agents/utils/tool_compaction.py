from __future__ import annotations

import json
import re
from io import StringIO
from typing import Any

import pandas as pd

from .compact_json import compact_json_dumps


def _error_payload(raw: str) -> str:
    return compact_json_dumps({"status": "error", "message": raw.strip()})


def _is_error_text(raw: str) -> bool:
    lowered = raw.strip().lower()
    return lowered.startswith("error") or lowered.startswith("no ")


def compact_stock_data_output(raw: str) -> str:
    if not raw or _is_error_text(raw):
        return _error_payload(raw or "empty stock data response")

    try:
        frame = pd.read_csv(StringIO(raw), comment="#")
        if frame.empty:
            return _error_payload("empty stock data response")

        columns = {column.lower(): column for column in frame.columns}
        date_col = columns.get("date") or columns.get("timestamp")
        open_col = columns.get("open")
        high_col = columns.get("high")
        low_col = columns.get("low")
        close_col = columns.get("close")
        volume_col = columns.get("volume")
        if not date_col or not close_col:
            return _error_payload("unable to parse stock data columns")

        frame[date_col] = pd.to_datetime(frame[date_col])
        frame = frame.sort_values(date_col).reset_index(drop=True)
        latest = frame.iloc[-1]
        first = frame.iloc[0]
        recent = frame[[date_col, close_col]].tail(5)

        payload = {
            "status": "ok",
            "bar_count": int(len(frame)),
            "period": {
                "start": first[date_col].strftime("%Y-%m-%d"),
                "end": latest[date_col].strftime("%Y-%m-%d"),
            },
            "latest_bar": {
                "date": latest[date_col].strftime("%Y-%m-%d"),
                "open": _float_or_none(latest.get(open_col)) if open_col else None,
                "high": _float_or_none(latest.get(high_col)) if high_col else None,
                "low": _float_or_none(latest.get(low_col)) if low_col else None,
                "close": _float_or_none(latest.get(close_col)),
                "volume": _float_or_none(latest.get(volume_col)) if volume_col else None,
            },
            "window_stats": {
                "return_pct": _safe_pct(first.get(close_col), latest.get(close_col)),
                "high": _series_stat(frame.get(high_col) if high_col else None, "max"),
                "low": _series_stat(frame.get(low_col) if low_col else None, "min"),
                "avg_volume": _series_stat(frame.get(volume_col) if volume_col else None, "mean"),
            },
            "recent_closes": [
                {
                    "date": row[date_col].strftime("%Y-%m-%d"),
                    "close": _float_or_none(row[close_col]),
                }
                for _, row in recent.iterrows()
            ],
        }
        return compact_json_dumps(payload)
    except Exception as exc:
        return _error_payload(f"stock_data_parse_failed: {exc}")


def compact_indicator_output(raw: str) -> str:
    if not raw or _is_error_text(raw):
        return _error_payload(raw or "empty indicator response")

    blocks = [block.strip() for block in re.split(r"\n\s*\n(?=## )", raw.strip()) if block.strip()]
    payloads = []
    for block in blocks:
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        header = lines[0] if lines else ""
        match = re.match(r"##\s+([a-zA-Z0-9_]+)\s+values\s+from\s+(\d{4}-\d{2}-\d{2})\s+to\s+(\d{4}-\d{2}-\d{2})", header)
        indicator = match.group(1) if match else "unknown"
        start_date = match.group(2) if match else None
        end_date = match.group(3) if match else None
        values = []
        for line in lines[1:]:
            if not re.match(r"\d{4}-\d{2}-\d{2}:", line):
                continue
            date_str, value_str = line.split(":", 1)
            value_str = value_str.strip()
            value = None if value_str.startswith("N/A") else _float_or_none(value_str)
            values.append({"date": date_str, "value": value})
        latest = next((item for item in reversed(values) if item["value"] is not None), None)
        payloads.append(
            {
                "indicator": indicator,
                "period": {"start": start_date, "end": end_date},
                "latest": latest,
                "recent": values[-5:],
            }
        )

    return compact_json_dumps(payloads[0] if len(payloads) == 1 else payloads)


def compact_news_output(raw: str) -> str:
    if not raw or _is_error_text(raw):
        return _error_payload(raw or "empty news response")

    try:
        payload = json.loads(raw)
        feed = payload.get("feed", [])
        articles = []
        for item in feed[:8]:
            articles.append(
                {
                    "title": str(item.get("title", ""))[:180],
                    "published_at": item.get("time_published"),
                    "source": item.get("source"),
                    "summary": str(item.get("summary", ""))[:240],
                    "sentiment": item.get("overall_sentiment_label"),
                }
            )
        return compact_json_dumps({"status": "ok", "article_count": len(feed), "articles": articles})
    except Exception:
        pass

    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    articles = []
    current: dict[str, Any] | None = None
    for line in lines:
        if line.startswith("### "):
            if current:
                articles.append(current)
            title, source = _split_title_source(line[4:])
            current = {"title": title, "source": source, "summary": "", "link": None}
        elif current is not None and line.startswith("Published:"):
            current["published_at"] = line.removeprefix("Published:").strip()
        elif current is not None and line.startswith("Link:"):
            current["link"] = line.removeprefix("Link:").strip()
        elif current is not None:
            summary = (current.get("summary") or "").strip()
            current["summary"] = (summary + " " + line).strip()[:240]
    if current:
        articles.append(current)

    return compact_json_dumps(
        {"status": "ok", "article_count": len(articles), "articles": articles[:8]}
    )


def compact_fundamentals_output(raw: str) -> str:
    if not raw or _is_error_text(raw):
        return _error_payload(raw or "empty fundamentals response")

    try:
        payload = json.loads(raw)
        selected = {}
        for key in (
            "Symbol",
            "Name",
            "Sector",
            "Industry",
            "MarketCapitalization",
            "PERatio",
            "PEGRatio",
            "ProfitMargin",
            "OperatingMarginTTM",
            "ReturnOnEquityTTM",
            "RevenueTTM",
            "EBITDA",
            "DilutedEPSTTM",
            "AnalystTargetPrice",
            "52WeekHigh",
            "52WeekLow",
        ):
            value = payload.get(key)
            if value not in (None, "", "None"):
                selected[key] = value
        return compact_json_dumps({"status": "ok", "metrics": selected})
    except Exception:
        pass

    metrics = _parse_key_value_lines(raw)
    return compact_json_dumps({"status": "ok", "metrics": metrics})


def compact_statement_output(raw: str) -> str:
    if not raw or _is_error_text(raw):
        return _error_payload(raw or "empty statement response")

    try:
        payload = json.loads(raw)
        report = None
        if isinstance(payload.get("quarterlyReports"), list) and payload["quarterlyReports"]:
            report = payload["quarterlyReports"][0]
        elif isinstance(payload.get("annualReports"), list) and payload["annualReports"]:
            report = payload["annualReports"][0]
        if isinstance(report, dict):
            selected = {
                key: value
                for key, value in report.items()
                if key in {
                    "fiscalDateEnding",
                    "reportedCurrency",
                    "totalAssets",
                    "totalLiabilities",
                    "totalShareholderEquity",
                    "cashAndCashEquivalentsAtCarryingValue",
                    "operatingCashflow",
                    "cashflowFromInvestment",
                    "cashflowFromFinancing",
                    "netIncome",
                    "totalRevenue",
                    "grossProfit",
                    "operatingIncome",
                }
                and value not in (None, "", "None")
            }
            return compact_json_dumps({"status": "ok", "statement": selected})
    except Exception:
        pass

    try:
        frame = pd.read_csv(StringIO(raw), comment="#", index_col=0)
        if not frame.empty:
            first_col = frame.columns[0]
            top_items = {}
            for index, value in frame[first_col].head(12).items():
                if pd.notna(value):
                    top_items[str(index)] = _float_or_none(value)
            return compact_json_dumps({"status": "ok", "statement": top_items})
    except Exception:
        pass

    metrics = _parse_key_value_lines(raw)
    return compact_json_dumps({"status": "ok", "statement": metrics})


def _parse_key_value_lines(raw: str) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or ":" not in stripped:
            continue
        key, value = stripped.split(":", 1)
        key = key.strip()
        value = value.strip()
        if not key or not value:
            continue
        metrics[key] = _float_or_none(value) if _looks_numeric(value) else value[:120]
        if len(metrics) >= 16:
            break
    return metrics


def _split_title_source(text: str) -> tuple[str, str | None]:
    match = re.match(r"(.+?)\s+\(source:\s*(.+?)\)$", text)
    if not match:
        return text[:180], None
    return match.group(1)[:180], match.group(2)[:80]


def _looks_numeric(value: str) -> bool:
    return bool(re.fullmatch(r"-?\d+(?:\.\d+)?(?:e[+-]?\d+)?", value.strip(), re.IGNORECASE))


def _float_or_none(value: Any) -> float | None:
    try:
        if value is None or (isinstance(value, float) and pd.isna(value)):
            return None
        return round(float(value), 6)
    except Exception:
        return None


def _safe_pct(start: Any, end: Any) -> float | None:
    start_value = _float_or_none(start)
    end_value = _float_or_none(end)
    if start_value in (None, 0.0) or end_value is None:
        return None
    return round(((end_value / start_value) - 1.0) * 100.0, 4)


def _series_stat(series: Any, method: str) -> float | None:
    if series is None:
        return None
    try:
        numeric = pd.to_numeric(series, errors="coerce").dropna()
        if numeric.empty:
            return None
        value = getattr(numeric, method)()
        return round(float(value), 6)
    except Exception:
        return None
