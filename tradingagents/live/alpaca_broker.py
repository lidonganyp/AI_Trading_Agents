from __future__ import annotations

import os
from typing import Optional

import requests

from .alpaca_common import normalize_alpaca_trading_base_url
from .broker_interface import ReadOnlyBrokerAdapter


class AlpacaReadOnlyBroker(ReadOnlyBrokerAdapter):
    """Read-only Alpaca adapter backed by `/v2/account` and `/v2/positions`."""

    def __init__(
        self,
        *,
        api_key: str,
        secret_key: str,
        paper: bool = True,
        base_url: Optional[str] = None,
        session: Optional[requests.Session] = None,
    ) -> None:
        resolved_api_key = api_key or os.getenv("APCA_API_KEY_ID")
        resolved_secret_key = secret_key or os.getenv("APCA_API_SECRET_KEY")
        if not resolved_api_key or not resolved_secret_key:
            raise ValueError(
                "Alpaca read-only broker requires APCA_API_KEY_ID and APCA_API_SECRET_KEY."
            )

        self.base_url = normalize_alpaca_trading_base_url(
            base_url or ("https://paper-api.alpaca.markets" if paper else "https://api.alpaca.markets")
        )
        self.session = session or requests.Session()
        self.session.headers.update(
            {
                "APCA-API-KEY-ID": resolved_api_key,
                "APCA-API-SECRET-KEY": resolved_secret_key,
                "Accept": "application/json",
            }
        )

    def get_account_snapshot(self) -> dict:
        payload = self._get_json("/v2/account")
        equity = float(payload.get("equity", payload.get("portfolio_value", 0.0)) or 0.0)
        cash = float(payload.get("cash", 0.0) or 0.0)
        market_value = float(payload.get("long_market_value", max(equity - cash, 0.0)) or 0.0)
        return {
            "account_number": payload.get("account_number"),
            "status": payload.get("status"),
            "cash": cash,
            "market_value": market_value,
            "nav": float(payload.get("portfolio_value", equity) or equity),
            "realized_pnl": 0.0,
            "unrealized_pnl": 0.0,
            "buying_power": float(payload.get("buying_power", 0.0) or 0.0),
            "daytrade_count": int(payload.get("daytrade_count", 0) or 0),
            "trading_blocked": bool(payload.get("trading_blocked", False)),
        }

    def get_positions(self) -> list[dict]:
        payload = self._get_json("/v2/positions")
        positions = []
        for item in payload:
            positions.append(
                {
                    "ticker": item.get("symbol"),
                    "quantity": float(item.get("qty", 0.0) or 0.0),
                    "average_cost": float(item.get("avg_entry_price", 0.0) or 0.0),
                    "last_price": float(item.get("current_price", 0.0) or 0.0),
                    "market_value": float(item.get("market_value", 0.0) or 0.0),
                    "unrealized_pnl": float(item.get("unrealized_pl", 0.0) or 0.0),
                    "side": item.get("side"),
                    "exchange": item.get("exchange"),
                    "asset_class": item.get("asset_class"),
                }
            )
        return positions

    def _get_json(self, path: str):
        response = self.session.get(f"{self.base_url}{path}", timeout=30)
        response.raise_for_status()
        return response.json()
