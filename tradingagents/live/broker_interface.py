from __future__ import annotations

from abc import ABC, abstractmethod

from tradingagents.portfolio import AccountState


class ReadOnlyBrokerAdapter(ABC):
    """Read-only broker interface for live-account inspection."""

    @abstractmethod
    def get_account_snapshot(self) -> dict:
        raise NotImplementedError

    @abstractmethod
    def get_positions(self) -> list[dict]:
        raise NotImplementedError


class AccountStateReadOnlyBroker(ReadOnlyBrokerAdapter):
    """Simple read-only adapter backed by the internal AccountState model."""

    def __init__(self, account: AccountState) -> None:
        self.account = account

    def get_account_snapshot(self) -> dict:
        return {
            "cash": self.account.cash,
            "market_value": self.account.market_value,
            "nav": self.account.nav,
            "realized_pnl": self.account.realized_pnl,
            "unrealized_pnl": self.account.unrealized_pnl,
            "fees_paid": self.account.fees_paid,
            "last_updated": self.account.last_updated,
        }

    def get_positions(self) -> list[dict]:
        return [
            {
                "ticker": position.ticker,
                "quantity": position.quantity,
                "average_cost": position.average_cost,
                "last_price": position.last_price,
                "holding_days": position.holding_days,
            }
            for position in self.account.positions.values()
        ]
