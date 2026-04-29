from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Callable

import yfinance as yf


class LiveMarketDataFeed(ABC):
    """Read-only market data feed abstraction for shadow-live monitoring."""

    @abstractmethod
    def get_quotes(self, tickers: list[str]) -> dict[str, dict]:
        raise NotImplementedError


class YFinanceLiveMarketDataFeed(LiveMarketDataFeed):
    def __init__(self, quote_loader: Callable[[str], dict] | None = None) -> None:
        self._quote_loader = quote_loader or self._default_quote_loader

    def get_quotes(self, tickers: list[str]) -> dict[str, dict]:
        quotes: dict[str, dict] = {}
        for ticker in tickers:
            symbol = ticker.strip().upper()
            if not symbol:
                continue
            raw = self._quote_loader(symbol)
            quotes[symbol] = self._normalize_quote(symbol, raw)
        return quotes

    @staticmethod
    def _default_quote_loader(symbol: str) -> dict:
        ticker = yf.Ticker(symbol)
        info = {}
        try:
            info = dict(getattr(ticker, "fast_info", {}) or {})
        except Exception:
            info = {}

        if not info:
            history = ticker.history(period="5d", interval="1d")
            if history.empty:
                raise ValueError(f"No live quote data available for {symbol}")
            latest = history.iloc[-1]
            return {
                "lastPrice": float(latest["Close"]),
                "open": float(latest["Open"]),
                "previousClose": float(history.iloc[-2]["Close"]) if len(history) > 1 else float(latest["Close"]),
            }
        return info

    @staticmethod
    def _normalize_quote(symbol: str, raw: dict) -> dict:
        price = raw.get("lastPrice") or raw.get("regularMarketPrice") or raw.get("currentPrice")
        open_price = raw.get("open") or raw.get("regularMarketOpen")
        previous_close = raw.get("previousClose") or raw.get("regularMarketPreviousClose")

        if price is None:
            raise ValueError(f"Unable to normalize live quote for {symbol}: missing price")

        return {
            "symbol": symbol,
            "price": float(price),
            "open": None if open_price is None else float(open_price),
            "previous_close": None if previous_close is None else float(previous_close),
            "as_of_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
