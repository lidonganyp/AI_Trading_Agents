from __future__ import annotations

import os
from typing import Optional

import requests

from .market_data import LiveMarketDataFeed


class AlpacaLiveMarketDataFeed(LiveMarketDataFeed):
    """Live quote adapter backed by Alpaca market data snapshots."""

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        secret_key: Optional[str] = None,
        base_url: str = "https://data.alpaca.markets",
        session: Optional[requests.Session] = None,
    ) -> None:
        self.api_key = api_key or os.getenv("APCA_API_KEY_ID")
        self.secret_key = secret_key or os.getenv("APCA_API_SECRET_KEY")
        if not self.api_key or not self.secret_key:
            raise ValueError("Alpaca market data feed requires APCA_API_KEY_ID and APCA_API_SECRET_KEY.")

        self.base_url = base_url.rstrip("/")
        self.session = session or requests.Session()
        self.session.headers.update(
            {
                "APCA-API-KEY-ID": self.api_key,
                "APCA-API-SECRET-KEY": self.secret_key,
                "Accept": "application/json",
            }
        )

    def get_quotes(self, tickers: list[str]) -> dict[str, dict]:
        symbols = [ticker.strip().upper() for ticker in tickers if ticker.strip()]
        if not symbols:
            return {}

        response = self.session.get(
            f"{self.base_url}/v2/stocks/snapshots",
            params={"symbols": ",".join(symbols)},
            timeout=30,
        )
        response.raise_for_status()
        payload = response.json()

        snapshots = payload.get("snapshots", payload)
        quotes: dict[str, dict] = {}
        for symbol in symbols:
            snapshot = snapshots.get(symbol)
            if not snapshot:
                continue

            minute_bar = snapshot.get("minuteBar") or {}
            daily_bar = snapshot.get("dailyBar") or {}
            latest_trade = snapshot.get("latestTrade") or {}
            previous_daily_bar = snapshot.get("prevDailyBar") or {}

            price = (
                latest_trade.get("p")
                or minute_bar.get("c")
                or daily_bar.get("c")
                or previous_daily_bar.get("c")
            )
            if price is None:
                continue

            quotes[symbol] = {
                "symbol": symbol,
                "price": float(price),
                "open": (
                    float(daily_bar["o"])
                    if daily_bar.get("o") is not None
                    else (float(minute_bar["o"]) if minute_bar.get("o") is not None else None)
                ),
                "previous_close": (
                    float(previous_daily_bar["c"])
                    if previous_daily_bar.get("c") is not None
                    else None
                ),
            }

        return quotes
