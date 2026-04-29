from __future__ import annotations

from dataclasses import asdict, dataclass

from tradingagents.portfolio import AccountState, Position


@dataclass(frozen=True)
class AccountStateSyncReport:
    broker_nav: float
    internal_nav: float
    nav_diff: float
    broker_market_value: float
    internal_market_value: float
    market_value_diff: float
    missing_price_tickers: list[str]

    def to_dict(self) -> dict:
        return asdict(self)


def build_account_state_from_broker_snapshot(
    snapshot: dict,
    positions: list[dict],
    *,
    quotes: dict[str, dict] | None = None,
    holding_days_by_ticker: dict[str, int] | None = None,
    position_metadata_by_ticker: dict[str, dict] | None = None,
    as_of: str | None = None,
) -> tuple[AccountState, AccountStateSyncReport]:
    """Convert a broker snapshot into the internal long-only AccountState model."""
    cash = float(snapshot.get("cash", 0.0) or 0.0)
    if cash < 0:
        raise ValueError("Negative broker cash is not supported by the current live account model.")

    quotes = quotes or {}
    holding_days_by_ticker = {
        ticker.strip().upper(): int(days)
        for ticker, days in (holding_days_by_ticker or {}).items()
    }
    position_metadata_by_ticker = {
        ticker.strip().upper(): dict(metadata or {})
        for ticker, metadata in (position_metadata_by_ticker or {}).items()
    }

    internal_positions: dict[str, Position] = {}
    missing_price_tickers: list[str] = []
    for item in positions:
        ticker = str(item.get("ticker", "")).strip().upper()
        if not ticker:
            continue

        quantity = float(item.get("quantity", 0.0) or 0.0)
        if quantity < 0:
            raise ValueError(f"Negative quantity is not supported for live sync: {ticker}")

        side = str(item.get("side", "")).strip().lower()
        if side == "short":
            raise ValueError(f"Short positions are not supported by the current live sync path: {ticker}")

        last_price = None
        if ticker in quotes and quotes[ticker].get("price") is not None:
            last_price = float(quotes[ticker]["price"])
        elif item.get("last_price") is not None:
            last_price = float(item["last_price"])
        else:
            missing_price_tickers.append(ticker)

        holding_days = holding_days_by_ticker.get(
            ticker,
            int(item.get("holding_days", 0) or 0),
        )

        merged_metadata = dict(item.get("metadata", {}) or {})
        merged_metadata.update(dict(position_metadata_by_ticker.get(ticker, {}) or {}))

        internal_positions[ticker] = Position(
            ticker=ticker,
            quantity=quantity,
            average_cost=float(item.get("average_cost", 0.0) or 0.0),
            last_price=last_price,
            opened_at=item.get("opened_at"),
            holding_days=holding_days,
            metadata=merged_metadata,
        )

    account = AccountState(
        cash=cash,
        positions=internal_positions,
        realized_pnl=float(snapshot.get("realized_pnl", 0.0) or 0.0),
        fees_paid=float(snapshot.get("fees_paid", 0.0) or 0.0),
        last_updated=as_of or snapshot.get("last_updated"),
    )

    report = AccountStateSyncReport(
        broker_nav=float(snapshot.get("nav", account.nav) or account.nav),
        internal_nav=float(account.nav),
        nav_diff=float(account.nav) - float(snapshot.get("nav", account.nav) or account.nav),
        broker_market_value=float(snapshot.get("market_value", account.market_value) or account.market_value),
        internal_market_value=float(account.market_value),
        market_value_diff=float(account.market_value) - float(snapshot.get("market_value", account.market_value) or account.market_value),
        missing_price_tickers=sorted(missing_price_tickers),
    )
    return account, report
