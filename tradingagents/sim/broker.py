from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from tradingagents.portfolio import AccountState, Fill, Order, OrderStatus, OrderType, PortfolioValidationError
from tradingagents.signals import EntryTiming, OrderIntent, OrderSide, SignalRating


class BrokerExecutionError(RuntimeError):
    """Raised when the simulated broker cannot execute an order intent safely."""


@dataclass(frozen=True)
class BrokerConfig:
    default_slippage_bps: int = 10
    fee_per_order: float = 0.0
    fee_bps: float = 0.0
    allow_fractional_shares: bool = True
    min_quantity: float = 0.0001


@dataclass(frozen=True)
class ExecutionResult:
    order: Order
    fill: Fill | None
    reason: str | None = None


class SimulatedBroker:
    """Execute rebalance intents against supplied prices with simple cost models."""

    def __init__(self, config: BrokerConfig | None = None) -> None:
        self.config = config or BrokerConfig()

    def execute_rebalance(
        self,
        account: AccountState,
        intents: list[OrderIntent],
        execution_prices: dict[str, Any],
        *,
        timestamp: str,
    ) -> list[ExecutionResult]:
        results: list[ExecutionResult] = []
        for intent in intents:
            requested_quantity = self._requested_quantity(intent)
            price = self._resolve_price(intent, execution_prices)
            if price is None:
                order = self._build_rejected_order(
                    intent,
                    timestamp,
                    quantity=requested_quantity,
                    rejection_reason="missing_execution_price",
                )
                results.append(ExecutionResult(order=order, fill=None, reason=order.rejection_reason))
                continue

            quantity = requested_quantity
            if quantity < self.config.min_quantity:
                order = self._build_rejected_order(
                    intent,
                    timestamp,
                    quantity=quantity,
                    rejection_reason="quantity_below_minimum",
                )
                results.append(ExecutionResult(order=order, fill=None, reason=order.rejection_reason))
                continue

            order = self._build_order(intent, timestamp, quantity)

            slippage_bps = (
                intent.max_slippage_bps
                if intent.max_slippage_bps is not None
                else self.config.default_slippage_bps
            )
            execution_price = self._apply_slippage(price, intent.side, slippage_bps)
            fees = self.config.fee_per_order + (execution_price * quantity * self.config.fee_bps / 10000.0)

            fill = Fill(
                ticker=intent.ticker,
                side=intent.side,
                quantity=quantity,
                price=execution_price,
                timestamp=timestamp,
                fees=fees,
                slippage_bps=slippage_bps,
                order_id=order.id,
                metadata=self._fill_metadata(intent),
            )

            try:
                account.apply_fill(fill)
            except PortfolioValidationError as exc:
                order.status = OrderStatus.REJECTED
                order.rejection_reason = str(exc)
                results.append(ExecutionResult(order=order, fill=None, reason=order.rejection_reason))
                continue

            order.status = OrderStatus.FILLED
            order.filled_quantity = quantity
            results.append(ExecutionResult(order=order, fill=fill))

        return results

    def _build_order(self, intent: OrderIntent, timestamp: str, quantity: float) -> Order:
        return Order(
            ticker=intent.ticker,
            side=intent.side,
            quantity=quantity,
            created_at=timestamp,
            order_type=OrderType.MARKET,
            entry_timing=intent.entry_timing,
            signal=intent.signal,
        )

    def _build_rejected_order(
        self,
        intent: OrderIntent,
        timestamp: str,
        *,
        quantity: float,
        rejection_reason: str,
    ) -> Order:
        return Order(
            ticker=intent.ticker,
            side=intent.side,
            quantity=max(quantity, 0.0),
            created_at=timestamp,
            order_type=OrderType.MARKET,
            entry_timing=intent.entry_timing,
            signal=intent.signal,
            status=OrderStatus.REJECTED,
            rejection_reason=rejection_reason,
        )

    def _requested_quantity(self, intent: OrderIntent) -> float:
        quantity = float(intent.quantity_hint or 0.0)
        if not self.config.allow_fractional_shares:
            quantity = float(int(quantity))
        return quantity

    @staticmethod
    def _fill_metadata(intent: OrderIntent) -> dict[str, Any]:
        signal = intent.signal
        metadata = dict(signal.metadata or {})
        adaptive_candidate_context = dict(metadata.get("adaptive_candidate_context", {}) or {})
        adaptive_universe = dict(metadata.get("adaptive_universe", {}) or {})
        adaptive_override = dict(metadata.get("adaptive_external_override", {}) or {})
        cross_sectional = dict(metadata.get("cross_sectional_selection", {}) or {})
        source = str(metadata.get("source", "") or "").strip().lower()
        adaptive_external_entry = bool(
            adaptive_candidate_context.get("selected_external")
            or adaptive_universe.get("selected_external")
            or adaptive_override.get("applied")
            or cross_sectional.get("adaptive_external")
        ) and signal.rating in {SignalRating.BUY, SignalRating.OVERWEIGHT}
        cross_sectional_exit_profile = dict(cross_sectional.get("exit_profile", {}) or {})
        cross_sectional_entry = bool(cross_sectional.get("promoted")) and signal.rating in {
            SignalRating.BUY,
            SignalRating.OVERWEIGHT,
        }
        return {
            "source": source,
            "signal_id": metadata.get("signal_id"),
            "adaptive_external_entry": adaptive_external_entry,
            "cross_sectional_entry": cross_sectional_entry,
            "cross_sectional_position_action_hint": (
                cross_sectional.get("position_action_hint") or metadata.get("position_action_hint")
            ),
            "cross_sectional_holding_horizon_days": cross_sectional_exit_profile.get(
                "holding_horizon_days"
            ),
            "cross_sectional_stop_loss_pct": cross_sectional_exit_profile.get("stop_loss_pct"),
            "cross_sectional_take_profit_pct": cross_sectional_exit_profile.get("take_profit_pct"),
            "probe_entry": str(metadata.get("position_action_hint", "") or "").strip().lower() == "probe",
            "signal_holding_horizon_days": signal.holding_horizon_days,
            "signal_stop_loss_pct": signal.stop_loss_pct,
            "signal_take_profit_pct": signal.take_profit_pct,
            "is_hedge_position": source == "inverse_etf_hedge",
            "position_action_hint": metadata.get("position_action_hint"),
            "opened_signal_rating": signal.rating.value,
        }

    @staticmethod
    def _apply_slippage(price: float, side: OrderSide, slippage_bps: int) -> float:
        slippage_multiplier = slippage_bps / 10000.0
        if side == OrderSide.BUY:
            return price * (1.0 + slippage_multiplier)
        return price * (1.0 - slippage_multiplier)

    def _resolve_price(self, intent: OrderIntent, execution_prices: dict[str, Any]) -> float | None:
        raw_price = execution_prices.get(intent.ticker)
        if raw_price is None:
            return None

        if isinstance(raw_price, (int, float)):
            return float(raw_price)

        if not isinstance(raw_price, dict):
            raise BrokerExecutionError(
                f"Unsupported execution price payload for {intent.ticker}: {type(raw_price)}"
            )

        if intent.entry_timing == EntryTiming.NEXT_OPEN:
            candidate = raw_price.get("open")
        elif intent.entry_timing == EntryTiming.NEXT_CLOSE:
            candidate = raw_price.get("close")
        else:
            candidate = raw_price.get("close") or raw_price.get("open")

        if candidate is None:
            return None
        return float(candidate)
