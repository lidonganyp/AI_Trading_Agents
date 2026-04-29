from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional
from uuid import uuid4

from tradingagents.signals import EntryTiming, OrderSide, Signal


class PortfolioValidationError(ValueError):
    """Raised when portfolio simulation models receive invalid state."""


class OrderType(str, Enum):
    MARKET = "market"
    LIMIT = "limit"


class OrderStatus(str, Enum):
    PENDING = "pending"
    FILLED = "filled"
    PARTIALLY_FILLED = "partially_filled"
    REJECTED = "rejected"
    CANCELLED = "cancelled"


@dataclass(frozen=True)
class Fill:
    ticker: str
    side: OrderSide
    quantity: float
    price: float
    timestamp: str
    fees: float = 0.0
    slippage_bps: int = 0
    order_id: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        ticker = self.ticker.strip().upper()
        if not ticker:
            raise PortfolioValidationError("Fill ticker must be non-empty.")
        object.__setattr__(self, "ticker", ticker)

        if self.quantity <= 0:
            raise PortfolioValidationError("Fill quantity must be positive.")
        if self.price <= 0:
            raise PortfolioValidationError("Fill price must be positive.")
        if self.fees < 0:
            raise PortfolioValidationError("Fill fees must be non-negative.")
        if self.slippage_bps < 0:
            raise PortfolioValidationError("Fill slippage_bps must be non-negative.")


@dataclass
class Order:
    ticker: str
    side: OrderSide
    quantity: float
    created_at: str
    order_type: OrderType = OrderType.MARKET
    limit_price: Optional[float] = None
    entry_timing: EntryTiming = EntryTiming.NEXT_OPEN
    signal: Optional[Signal] = None
    status: OrderStatus = OrderStatus.PENDING
    filled_quantity: float = 0.0
    id: str = field(default_factory=lambda: uuid4().hex)
    rejection_reason: Optional[str] = None

    def __post_init__(self) -> None:
        self.ticker = self.ticker.strip().upper()
        if not self.ticker:
            raise PortfolioValidationError("Order ticker must be non-empty.")
        if self.quantity < 0:
            raise PortfolioValidationError("Order quantity must be non-negative.")
        if self.quantity == 0 and self.status not in {OrderStatus.REJECTED, OrderStatus.CANCELLED}:
            raise PortfolioValidationError("Order quantity must be positive.")
        if self.limit_price is not None and self.limit_price <= 0:
            raise PortfolioValidationError("Order limit_price must be positive when provided.")
        if self.filled_quantity < 0 or self.filled_quantity > self.quantity:
            raise PortfolioValidationError("Order filled_quantity must be between 0 and quantity.")

    @property
    def remaining_quantity(self) -> float:
        return max(self.quantity - self.filled_quantity, 0.0)


@dataclass
class Position:
    ticker: str
    quantity: float = 0.0
    average_cost: float = 0.0
    last_price: Optional[float] = None
    opened_at: Optional[str] = None
    holding_days: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.ticker = self.ticker.strip().upper()
        if not self.ticker:
            raise PortfolioValidationError("Position ticker must be non-empty.")
        if self.average_cost < 0:
            raise PortfolioValidationError("Position average_cost must be non-negative.")
        if self.last_price is not None and self.last_price < 0:
            raise PortfolioValidationError("Position last_price must be non-negative.")
        if self.holding_days < 0:
            raise PortfolioValidationError("Position holding_days must be non-negative.")

    @property
    def market_value(self) -> float:
        if self.last_price is None:
            return 0.0
        return self.quantity * self.last_price

    @property
    def unrealized_pnl(self) -> float:
        if self.last_price is None:
            return 0.0
        return (self.last_price - self.average_cost) * self.quantity

    def apply_fill(self, fill: Fill) -> float:
        if fill.ticker != self.ticker:
            raise PortfolioValidationError("Fill ticker does not match position ticker.")

        self.last_price = fill.price
        signed_fill_quantity = fill.quantity if fill.side == OrderSide.BUY else -fill.quantity
        previous_quantity = float(self.quantity)
        new_quantity = previous_quantity + signed_fill_quantity

        if previous_quantity == 0 or (previous_quantity > 0 and signed_fill_quantity > 0) or (
            previous_quantity < 0 and signed_fill_quantity < 0
        ):
            gross_cost = self.average_cost * abs(previous_quantity)
            net_new_cost = (
                fill.price * fill.quantity + fill.fees
                if signed_fill_quantity > 0
                else fill.price * fill.quantity - fill.fees
            )
            self.quantity = new_quantity
            self.average_cost = 0.0 if abs(self.quantity) <= 1e-12 else (gross_cost + net_new_cost) / abs(self.quantity)
            if previous_quantity == 0:
                self.opened_at = fill.timestamp
                self.holding_days = 0
                if fill.metadata:
                    self.metadata = dict(fill.metadata)
            return 0.0

        closing_quantity = min(abs(previous_quantity), abs(signed_fill_quantity))
        realized = (
            (fill.price - self.average_cost) * closing_quantity
            if previous_quantity > 0
            else (self.average_cost - fill.price) * closing_quantity
        ) - fill.fees
        self.quantity = new_quantity

        if abs(self.quantity) <= 1e-12:
            self.quantity = 0.0
            self.average_cost = 0.0
            self.holding_days = 0
            self.metadata = {}
            return realized

        if (previous_quantity > 0 > self.quantity) or (previous_quantity < 0 < self.quantity):
            self.average_cost = fill.price
            self.opened_at = fill.timestamp
            self.holding_days = 0
            if fill.metadata:
                self.metadata = dict(fill.metadata)
        return realized


@dataclass
class AccountState:
    cash: float
    positions: dict[str, Position] = field(default_factory=dict)
    realized_pnl: float = 0.0
    fees_paid: float = 0.0
    last_updated: Optional[str] = None

    def __post_init__(self) -> None:
        if self.cash < 0:
            raise PortfolioValidationError("Account cash cannot be negative at initialization.")

    @property
    def market_value(self) -> float:
        return sum(position.market_value for position in self.positions.values())

    @property
    def unrealized_pnl(self) -> float:
        return sum(position.unrealized_pnl for position in self.positions.values())

    @property
    def nav(self) -> float:
        return self.cash + self.market_value

    def apply_fill(self, fill: Fill) -> float:
        ticker = fill.ticker.upper()
        position = self.positions.get(ticker)
        if position is None:
            position = Position(ticker=ticker)
            self.positions[ticker] = position

        gross_notional = fill.price * fill.quantity
        if fill.side == OrderSide.BUY:
            total_cash_out = gross_notional + fill.fees
            if total_cash_out > self.cash:
                raise PortfolioValidationError(
                    f"Insufficient cash to buy {fill.quantity} shares of {ticker}."
                )
            self.cash -= total_cash_out
        else:
            self.cash += gross_notional - fill.fees

        realized = position.apply_fill(fill)
        self.realized_pnl += realized
        self.fees_paid += fill.fees
        self.last_updated = fill.timestamp

        if position.quantity == 0:
            self.positions.pop(ticker, None)

        return realized

    def mark_to_market(self, prices: dict[str, float], *, as_of: Optional[str] = None) -> None:
        for ticker, price in prices.items():
            upper_ticker = ticker.strip().upper()
            if upper_ticker in self.positions:
                if price <= 0:
                    raise PortfolioValidationError("Mark price must be positive.")
                self.positions[upper_ticker].last_price = price
        if as_of is not None:
            self.last_updated = as_of

    def increment_holding_days(self) -> None:
        for position in self.positions.values():
            position.holding_days += 1
