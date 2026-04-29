from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from typing import Callable, Optional

import pandas as pd
import yfinance as yf

from .alpha_vantage_news import get_global_news as get_alpha_vantage_global_news
from .alpha_vantage_news import get_news as get_alpha_vantage_news
from .alpha_vantage_stock import load_daily_stock_data
from .config import get_config
from .sec_edgar import SECEdgarClient, SECEdgarError

HISTORICAL_CACHE_SCHEMA_VERSION = 1


class HistoricalDataProviderError(RuntimeError):
    """Raised when point-in-time historical data cannot be safely provided."""


@dataclass(frozen=True)
class NewsItem:
    title: str
    published_at: datetime
    source: str
    summary: str
    url: str
    ticker: Optional[str] = None


class HistoricalDataProvider:
    """Normalized point-in-time data access for backtests and paper trading."""

    def __init__(
        self,
        config: Optional[dict] = None,
        *,
        price_loader: Optional[Callable[[str, str], pd.DataFrame]] = None,
        news_loader: Optional[Callable[[str, str, str], str]] = None,
        global_news_loader: Optional[Callable[[str, int, int], str]] = None,
        actions_loader: Optional[Callable[[str], pd.DataFrame]] = None,
        fundamentals_loader: Optional[Callable[[str, str], dict]] = None,
        sec_client: Optional[SECEdgarClient] = None,
    ) -> None:
        self.config = config.copy() if config else get_config()
        self._price_loader = price_loader
        self._news_loader = news_loader
        self._global_news_loader = global_news_loader
        self._actions_loader = actions_loader
        self._fundamentals_loader = fundamentals_loader
        self._sec_client = sec_client

        if self._price_loader is not None:
            self.price_vendor = "custom"
        else:
            self.price_vendor = self._select_vendor(
                category="core_stock_apis",
                supported_vendors={"alpha_vantage", "yfinance"},
            )

        if self._news_loader is not None or self._global_news_loader is not None:
            self.news_vendor = "custom"
        else:
            self.news_vendor = self._select_news_vendor()
        self.news_cache_vendor = self._select_news_vendor()

    def get_daily_bars(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
    ) -> pd.DataFrame:
        """Return normalized daily bars for the inclusive date range."""
        start_ts = self._parse_date(start_date)
        end_ts = self._parse_date(end_date)
        if end_ts < start_ts:
            raise ValueError("end_date must be on or after start_date")

        data = self._load_price_history(symbol, start_date, end_date)
        if data.empty:
            return self._empty_bars()

        normalized = self._normalize_price_data(data)
        filtered = normalized[
            (normalized["date"] >= start_ts) & (normalized["date"] <= end_ts)
        ].copy()
        return filtered.reset_index(drop=True)

    def get_bars_until(
        self,
        symbol: str,
        as_of_date: str,
        *,
        lookback_days: int,
    ) -> pd.DataFrame:
        """Return only bars available on or before the specified date."""
        if lookback_days < 0:
            raise ValueError("lookback_days must be non-negative")

        as_of_ts = self._parse_date(as_of_date)
        start_ts = as_of_ts - pd.Timedelta(days=lookback_days)
        return self.get_daily_bars(
            symbol,
            start_ts.strftime("%Y-%m-%d"),
            as_of_ts.strftime("%Y-%m-%d"),
        )

    def get_latest_bar_on_or_before(self, symbol: str, as_of_date: str) -> pd.Series:
        """Return the latest available daily bar up to the specified date."""
        bars = self.get_bars_until(symbol, as_of_date, lookback_days=10)
        if bars.empty:
            raise HistoricalDataProviderError(
                f"No daily bar found for {symbol} on or before {as_of_date}."
        )
        return bars.iloc[-1]

    def get_next_bar_after(
        self,
        symbol: str,
        after_date: str,
        *,
        max_lookahead_days: int = 10,
    ) -> pd.Series:
        """Return the next available trading bar after the specified date."""
        if max_lookahead_days <= 0:
            raise ValueError("max_lookahead_days must be positive")

        after_ts = self._parse_date(after_date)
        end_ts = after_ts + pd.Timedelta(days=max_lookahead_days)
        bars = self.get_daily_bars(
            symbol,
            (after_ts + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
            end_ts.strftime("%Y-%m-%d"),
        )
        if bars.empty:
            raise HistoricalDataProviderError(
                f"No trading bar found for {symbol} after {after_date} within {max_lookahead_days} days."
            )
        return bars.iloc[0]

    def get_news_items(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
        *,
        limit: Optional[int] = None,
    ) -> list[NewsItem]:
        """Return ticker-specific news filtered by publication timestamp."""
        start_ts = self._parse_date(start_date)
        end_ts = self._parse_date(end_date) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
        payload = self._load_news(symbol, start_date, end_date)
        items = self._parse_alpha_vantage_news_payload(payload, default_ticker=symbol)
        filtered = [
            item for item in items
            if start_ts <= pd.Timestamp(item.published_at) <= end_ts
        ]
        filtered.sort(key=lambda item: item.published_at)
        if limit is not None:
            return filtered[:limit]
        return filtered

    def get_global_news_items(
        self,
        as_of_date: str,
        *,
        lookback_days: int = 7,
        limit: int = 50,
    ) -> list[NewsItem]:
        """Return macro/global news filtered to the historical lookback window."""
        if lookback_days < 0:
            raise ValueError("lookback_days must be non-negative")

        payload = self._load_global_news(as_of_date, lookback_days, limit)
        items = self._parse_alpha_vantage_news_payload(payload, default_ticker=None)
        start_ts = self._parse_date(as_of_date) - pd.Timedelta(days=lookback_days)
        end_ts = self._parse_date(as_of_date) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
        filtered = [
            item for item in items
            if start_ts <= pd.Timestamp(item.published_at) <= end_ts
        ]
        filtered.sort(key=lambda item: item.published_at)
        return filtered[:limit]

    def get_corporate_actions(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
    ) -> pd.DataFrame:
        """Return normalized dividend/split events for the requested range."""
        if self._actions_loader is not None:
            actions = self._actions_loader(symbol)
        elif self.price_vendor == "yfinance":
            actions = yf.Ticker(symbol.upper()).actions
        else:
            raise HistoricalDataProviderError(
                "Corporate action history is only supported for yfinance-backed historical data."
            )

        if actions is None or len(actions) == 0:
            return pd.DataFrame(columns=["date", "dividend", "split"])

        frame = actions.reset_index().copy()
        if "Date" not in frame.columns:
            date_col = frame.columns[0]
            frame = frame.rename(columns={date_col: "Date"})
        frame["Date"] = pd.to_datetime(frame["Date"]).dt.tz_localize(None)
        frame = frame.rename(columns={"Date": "date", "Dividends": "dividend", "Stock Splits": "split"})
        for column in ("dividend", "split"):
            if column not in frame.columns:
                frame[column] = 0.0
        start_ts = self._parse_date(start_date)
        end_ts = self._parse_date(end_date)
        filtered = frame[(frame["date"] >= start_ts) & (frame["date"] <= end_ts)].copy()
        return filtered[["date", "dividend", "split"]].sort_values("date").reset_index(drop=True)

    def get_trading_status(
        self,
        symbol: str,
        as_of_date: str,
        *,
        max_inactive_business_days: int = 5,
        delisting_suspected_business_days: int = 20,
    ) -> dict[str, str | bool | None]:
        """Estimate whether the symbol appears tradable as of the requested date."""
        try:
            latest_bar = self.get_bars_until(symbol, as_of_date, lookback_days=3650).iloc[-1]
        except HistoricalDataProviderError:
            return {
                "symbol": symbol.upper(),
                "status": "no_history",
                "is_active": False,
                "last_trade_date": None,
            }
        except IndexError:
            return {
                "symbol": symbol.upper(),
                "status": "no_history",
                "is_active": False,
                "last_trade_date": None,
            }

        latest_trade_date = pd.Timestamp(latest_bar["date"]).strftime("%Y-%m-%d")
        as_of_ts = self._parse_date(as_of_date)
        latest_ts = pd.Timestamp(latest_bar["date"])
        business_day_gap = max(len(pd.bdate_range(latest_ts, as_of_ts)) - 1, 0)
        is_active = business_day_gap <= max_inactive_business_days
        status = "active" if is_active else "inactive"
        if not is_active and business_day_gap >= delisting_suspected_business_days:
            try:
                self.get_next_bar_after(
                    symbol,
                    as_of_date,
                    max_lookahead_days=delisting_suspected_business_days * 3,
                )
                status = "halt_suspected"
            except HistoricalDataProviderError:
                status = "delisting_suspected"
        return {
            "symbol": symbol.upper(),
            "status": status,
            "is_active": status == "active",
            "last_trade_date": latest_trade_date,
        }

    def get_fundamentals_snapshot(self, symbol: str, as_of_date: str) -> dict:
        """Return a filing-date-aware fundamentals snapshot when a safe source is available."""
        if self._fundamentals_loader is not None:
            return self._fundamentals_loader(symbol, as_of_date)

        try:
            client = self._sec_client or SECEdgarClient()
            snapshot = client.get_fundamentals_snapshot(symbol, as_of_date)
            return snapshot.to_dict()
        except SECEdgarError as exc:
            raise HistoricalDataProviderError(str(exc)) from exc

    def get_statement_snapshot(self, symbol: str, as_of_date: str, statement_type: str) -> dict:
        """Return a point-in-time statement summary when a safe source is available."""
        try:
            client = self._sec_client or SECEdgarClient()
            snapshot = client.get_statement_snapshot(symbol, as_of_date, statement_type)
            return snapshot.to_dict()
        except SECEdgarError as exc:
            raise HistoricalDataProviderError(str(exc)) from exc

    def _select_vendor(self, category: str, supported_vendors: set[str]) -> str:
        vendor_config = self.config.get("data_vendors", {}).get(category, "")
        preferred_vendors = [item.strip() for item in vendor_config.split(",") if item.strip()]

        for vendor in preferred_vendors:
            if vendor in supported_vendors:
                if vendor == "alpha_vantage" and not self._has_alpha_vantage_key():
                    continue
                return vendor

        available = ", ".join(sorted(supported_vendors))
        raise HistoricalDataProviderError(
            f"No supported vendor configured for historical category '{category}'. "
            f"Supported point-in-time vendors: {available}."
        )

    def _select_news_vendor(self) -> str:
        preferred_vendors = self._get_configured_vendors("news_data")
        if "alpha_vantage" in preferred_vendors and self._has_alpha_vantage_key():
            return "alpha_vantage"
        if preferred_vendors:
            return preferred_vendors[0]
        return "alpha_vantage"

    def _get_configured_vendors(self, category: str) -> list[str]:
        vendor_config = self.config.get("data_vendors", {}).get(category, "")
        return [item.strip() for item in vendor_config.split(",") if item.strip()]

    def _load_price_history(self, symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
        if self._price_loader is not None:
            return self._price_loader(symbol, end_date)

        if self.price_vendor == "alpha_vantage":
            refresh_if_stale = self._parse_date(end_date).date() >= datetime.now(timezone.utc).date()
            return load_daily_stock_data(symbol, refresh_if_stale=refresh_if_stale)
        if self.price_vendor == "yfinance":
            return self._load_yfinance_price_history(symbol, start_date, end_date)
        raise HistoricalDataProviderError(
            f"Unsupported historical price vendor: {self.price_vendor}"
        )

    def _load_news(self, symbol: str, start_date: str, end_date: str) -> str:
        source = "alpha_vantage_news" if self.news_cache_vendor == "alpha_vantage" else "historical_news"
        if self._news_loader is not None:
            cache_name = f"news-{symbol.upper()}-{start_date}-{end_date}.json"
            return self._load_or_cache_json_payload(
                cache_name=cache_name,
                source=source,
                fetch=lambda: self._news_loader(symbol, start_date, end_date),
                metadata={
                    "symbol": symbol.upper(),
                    "start_date": start_date,
                    "end_date": end_date,
                },
            )
        if self.news_vendor != "alpha_vantage":
            raise HistoricalDataProviderError(
                "Only Alpha Vantage is supported for point-in-time historical news."
            )
        cache_name = f"news-{symbol.upper()}-{start_date}-{end_date}.json"
        return self._load_or_cache_json_payload(
            cache_name=cache_name,
            source=source,
            fetch=lambda: get_alpha_vantage_news(symbol, start_date, end_date),
            metadata={
                "symbol": symbol.upper(),
                "start_date": start_date,
                "end_date": end_date,
            },
        )

    def _load_global_news(self, as_of_date: str, lookback_days: int, limit: int) -> str:
        source = "alpha_vantage_news" if self.news_cache_vendor == "alpha_vantage" else "historical_news"
        if self._global_news_loader is not None:
            cache_name = f"global-news-{as_of_date}-{lookback_days}-{limit}.json"
            return self._load_or_cache_json_payload(
                cache_name=cache_name,
                source=source,
                fetch=lambda: self._global_news_loader(as_of_date, lookback_days, limit),
                metadata={
                    "as_of_date": as_of_date,
                    "lookback_days": lookback_days,
                    "limit": limit,
                },
            )
        if self.news_vendor != "alpha_vantage":
            raise HistoricalDataProviderError(
                "Only Alpha Vantage is supported for point-in-time historical news."
            )
        cache_name = f"global-news-{as_of_date}-{lookback_days}-{limit}.json"
        return self._load_or_cache_json_payload(
            cache_name=cache_name,
            source=source,
            fetch=lambda: get_alpha_vantage_global_news(as_of_date, look_back_days=lookback_days, limit=limit),
            metadata={
                "as_of_date": as_of_date,
                "lookback_days": lookback_days,
                "limit": limit,
            },
        )

    @staticmethod
    def _parse_date(value: str) -> pd.Timestamp:
        return pd.Timestamp(datetime.strptime(value, "%Y-%m-%d"))

    def _load_yfinance_price_history(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
    ) -> pd.DataFrame:
        cache_path, metadata_path = self._get_price_cache_paths(symbol, vendor="yfinance")

        cached = pd.DataFrame()
        if os.path.exists(cache_path):
            cached = pd.read_csv(cache_path, parse_dates=["Date"])

        requested_start = self._parse_date(start_date)
        requested_end = self._parse_date(end_date)

        if cached.empty:
            merged = self._download_yfinance_price_range(symbol, requested_start, requested_end)
        else:
            cached["Date"] = pd.to_datetime(cached["Date"]).dt.tz_localize(None)
            cached = cached.sort_values("Date").reset_index(drop=True)

            cached_start = cached["Date"].min()
            cached_end = cached["Date"].max()
            merged = cached

            if requested_start < cached_start:
                left = self._download_yfinance_price_range(
                    symbol,
                    requested_start,
                    cached_start - pd.Timedelta(days=1),
                )
                merged = pd.concat([left, merged], ignore_index=True)

            if requested_end > cached_end:
                right = self._download_yfinance_price_range(
                    symbol,
                    cached_end + pd.Timedelta(days=1),
                    requested_end,
                )
                merged = pd.concat([merged, right], ignore_index=True)

        if merged.empty:
            return pd.DataFrame()

        merged["Date"] = pd.to_datetime(merged["Date"]).dt.tz_localize(None)
        merged = merged.drop_duplicates(subset=["Date"]).sort_values("Date").reset_index(drop=True)
        merged.to_csv(cache_path, index=False)
        self._write_price_cache_metadata(
            metadata_path=metadata_path,
            symbol=symbol,
            vendor="yfinance",
            data=merged,
        )
        return merged

    def _download_yfinance_price_range(
        self,
        symbol: str,
        start_date: pd.Timestamp,
        end_date: pd.Timestamp,
    ) -> pd.DataFrame:
        if end_date < start_date:
            return pd.DataFrame()

        end_exclusive = (end_date + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        data = yf.download(
            symbol,
            start=start_date.strftime("%Y-%m-%d"),
            end=end_exclusive,
            multi_level_index=False,
            progress=False,
            auto_adjust=True,
        )
        if data.empty:
            return pd.DataFrame()
        return data.reset_index()

    def _get_price_cache_paths(self, symbol: str, *, vendor: str) -> tuple[str, str]:
        cache_dir = os.path.join(
            self.config.get("data_cache_dir", "dataflows/data_cache"),
            "historical",
            vendor,
        )
        os.makedirs(cache_dir, exist_ok=True)
        safe_symbol = symbol.upper().replace("/", "_")
        csv_path = os.path.join(cache_dir, f"{safe_symbol}-daily.csv")
        metadata_path = os.path.join(cache_dir, f"{safe_symbol}-daily.meta.json")
        return csv_path, metadata_path

    def _get_history_cache_dir(self, source: str) -> str:
        cache_dir = os.path.join(
            self.config.get("data_cache_dir", "dataflows/data_cache"),
            "historical",
            source,
        )
        os.makedirs(cache_dir, exist_ok=True)
        return cache_dir

    def _load_or_cache_json_payload(
        self,
        *,
        cache_name: str,
        source: str,
        fetch: Callable[[], str],
        metadata: dict,
    ) -> str:
        cache_dir = self._get_history_cache_dir(source)
        cache_path = os.path.join(cache_dir, cache_name)
        metadata_path = f"{cache_path}.meta.json"

        if os.path.exists(cache_path):
            with open(cache_path, "r", encoding="utf-8") as handle:
                return handle.read()

        payload = fetch()
        with open(cache_path, "w", encoding="utf-8") as handle:
            handle.write(payload)
        with open(metadata_path, "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "schema_version": HISTORICAL_CACHE_SCHEMA_VERSION,
                    "source": source,
                    "cache_file": os.path.basename(cache_path),
                    "fetched_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    **metadata,
                },
                handle,
                indent=2,
                sort_keys=True,
            )
        return payload

    def _write_price_cache_metadata(
        self,
        *,
        metadata_path: str,
        symbol: str,
        vendor: str,
        data: pd.DataFrame,
    ) -> None:
        payload = {
            "schema_version": HISTORICAL_CACHE_SCHEMA_VERSION,
            "dataset_type": "daily_bars",
            "symbol": symbol.upper(),
            "vendor": vendor,
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "start_date": data["Date"].min().strftime("%Y-%m-%d"),
            "end_date": data["Date"].max().strftime("%Y-%m-%d"),
            "record_count": int(len(data)),
        }
        with open(metadata_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)

    @staticmethod
    def _empty_bars() -> pd.DataFrame:
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])

    @staticmethod
    def _normalize_price_data(data: pd.DataFrame) -> pd.DataFrame:
        if data.empty:
            return HistoricalDataProvider._empty_bars()

        normalized = data.copy()
        rename_map = {
            "Date": "date",
            "timestamp": "date",
            "Open": "open",
            "open": "open",
            "High": "high",
            "high": "high",
            "Low": "low",
            "low": "low",
            "Close": "close",
            "close": "close",
            "Volume": "volume",
            "volume": "volume",
        }
        normalized = normalized.rename(columns=rename_map)

        required = ["date", "open", "high", "low", "close", "volume"]
        missing = [column for column in required if column not in normalized.columns]
        if missing:
            raise HistoricalDataProviderError(
                f"Historical price data is missing required columns: {missing}"
            )

        normalized["date"] = pd.to_datetime(normalized["date"]).dt.tz_localize(None)
        normalized = normalized.sort_values("date")
        return normalized[required].reset_index(drop=True)

    @staticmethod
    def _parse_alpha_vantage_news_payload(
        payload: str | dict,
        *,
        default_ticker: Optional[str],
    ) -> list[NewsItem]:
        if isinstance(payload, str):
            payload = payload.strip()
            if not payload:
                return []
            data = json.loads(payload)
        else:
            data = payload

        feed = data.get("feed", [])
        items: list[NewsItem] = []
        for article in feed:
            published_raw = article.get("time_published")
            if not published_raw:
                continue

            published_at = datetime.strptime(published_raw, "%Y%m%dT%H%M%S")
            source = article.get("source", "Unknown")
            title = article.get("title", "No title")
            summary = article.get("summary", "")
            url = article.get("url", "")

            ticker = default_ticker
            ticker_sentiment = article.get("ticker_sentiment") or []
            if not ticker and ticker_sentiment:
                ticker = ticker_sentiment[0].get("ticker")

            items.append(
                NewsItem(
                    title=title,
                    published_at=published_at,
                    source=source,
                    summary=summary,
                    url=url,
                    ticker=ticker,
                )
            )

        return items

    @staticmethod
    def _has_alpha_vantage_key() -> bool:
        return bool(os.getenv("ALPHA_VANTAGE_API_KEY"))


def create_historical_data_provider(config: Optional[dict] = None) -> HistoricalDataProvider:
    """Factory for the normalized historical data provider."""
    return HistoricalDataProvider(config=config)
