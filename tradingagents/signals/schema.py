from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Optional


class SignalValidationError(ValueError):
    """Raised when a structured signal payload fails validation."""


class SignalRating(str, Enum):
    BUY = "BUY"
    OVERWEIGHT = "OVERWEIGHT"
    HOLD = "HOLD"
    UNDERWEIGHT = "UNDERWEIGHT"
    SELL = "SELL"


class EntryTiming(str, Enum):
    NEXT_OPEN = "next_open"
    NEXT_CLOSE = "next_close"
    NO_ACTION = "no_action"


class OrderSide(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


@dataclass(frozen=True)
class Signal:
    ticker: str
    rating: SignalRating
    confidence: float
    entry_timing: EntryTiming = EntryTiming.NEXT_OPEN
    target_weight_hint: Optional[float] = None
    holding_horizon_days: Optional[int] = None
    stop_loss_pct: Optional[float] = None
    take_profit_pct: Optional[float] = None
    thesis: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        ticker = self.ticker.strip().upper()
        if not ticker:
            raise SignalValidationError("Signal ticker must be non-empty.")
        object.__setattr__(self, "ticker", ticker)

        if not 0.0 <= self.confidence <= 1.0:
            raise SignalValidationError("Signal confidence must be between 0.0 and 1.0.")

        if self.target_weight_hint is not None and not 0.0 <= self.target_weight_hint <= 1.0:
            raise SignalValidationError("Signal target_weight_hint must be between 0.0 and 1.0.")

        if self.holding_horizon_days is not None and self.holding_horizon_days <= 0:
            raise SignalValidationError("Signal holding_horizon_days must be a positive integer.")

        if self.stop_loss_pct is not None and not 0.0 < self.stop_loss_pct < 1.0:
            raise SignalValidationError("Signal stop_loss_pct must be between 0.0 and 1.0.")

        if self.take_profit_pct is not None and self.take_profit_pct <= 0.0:
            raise SignalValidationError("Signal take_profit_pct must be positive.")

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "Signal":
        try:
            rating = payload["rating"]
            entry_timing = payload.get("entry_timing", EntryTiming.NEXT_OPEN.value)
            return cls(
                ticker=payload["ticker"],
                rating=SignalRating(str(rating).upper()),
                confidence=float(payload["confidence"]),
                entry_timing=EntryTiming(str(entry_timing).lower()),
                target_weight_hint=(
                    None
                    if payload.get("target_weight_hint") is None
                    else float(payload["target_weight_hint"])
                ),
                holding_horizon_days=(
                    None
                    if payload.get("holding_horizon_days") is None
                    else int(payload["holding_horizon_days"])
                ),
                stop_loss_pct=(
                    None
                    if payload.get("stop_loss_pct") is None
                    else float(payload["stop_loss_pct"])
                ),
                take_profit_pct=(
                    None
                    if payload.get("take_profit_pct") is None
                    else float(payload["take_profit_pct"])
                ),
                thesis=str(payload.get("thesis", "")),
                metadata=dict(payload.get("metadata", {})),
            )
        except KeyError as exc:
            raise SignalValidationError(f"Signal payload is missing required field: {exc.args[0]}") from exc
        except (TypeError, ValueError) as exc:
            raise SignalValidationError(f"Invalid signal payload: {exc}") from exc

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["rating"] = self.rating.value
        payload["entry_timing"] = self.entry_timing.value
        return payload


@dataclass(frozen=True)
class PortfolioTarget:
    ticker: str
    target_weight: float
    signal: Signal
    max_position_weight: Optional[float] = None

    def __post_init__(self) -> None:
        ticker = self.ticker.strip().upper()
        if not ticker:
            raise SignalValidationError("PortfolioTarget ticker must be non-empty.")
        object.__setattr__(self, "ticker", ticker)

        if not -1.0 <= self.target_weight <= 1.0:
            raise SignalValidationError("PortfolioTarget target_weight must be between -1.0 and 1.0.")

        if self.max_position_weight is not None and not 0.0 < self.max_position_weight <= 1.0:
            raise SignalValidationError("PortfolioTarget max_position_weight must be between 0.0 and 1.0.")


@dataclass(frozen=True)
class OrderIntent:
    ticker: str
    side: OrderSide
    target_weight: float
    entry_timing: EntryTiming
    signal: Signal
    quantity_hint: Optional[float] = None
    max_slippage_bps: Optional[int] = None

    def __post_init__(self) -> None:
        ticker = self.ticker.strip().upper()
        if not ticker:
            raise SignalValidationError("OrderIntent ticker must be non-empty.")
        object.__setattr__(self, "ticker", ticker)

        if not -1.0 <= self.target_weight <= 1.0:
            raise SignalValidationError("OrderIntent target_weight must be between -1.0 and 1.0.")

        if self.quantity_hint is not None and self.quantity_hint <= 0:
            raise SignalValidationError("OrderIntent quantity_hint must be positive.")

        if self.max_slippage_bps is not None and self.max_slippage_bps < 0:
            raise SignalValidationError("OrderIntent max_slippage_bps must be non-negative.")
