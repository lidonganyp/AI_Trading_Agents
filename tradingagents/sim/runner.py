from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

from tradingagents.portfolio import AccountState
from tradingagents.portfolio.allocator import DeterministicAllocator
from tradingagents.signals import OrderIntent, PortfolioTarget, Signal
from tradingagents.sim.broker import ExecutionResult, SimulatedBroker
from tradingagents.storage import SnapshotStore


@dataclass(frozen=True)
class SimulationStepResult:
    trade_date: str
    signal_count: int
    target_count: int
    intent_count: int
    execution_count: int
    nav: float


class TradingSimulationRunner:
    """Reusable orchestration for daily backtests and paper trading."""

    def __init__(
        self,
        account: AccountState,
        *,
        allocator: DeterministicAllocator,
        broker: SimulatedBroker,
        snapshot_store: SnapshotStore | None = None,
    ) -> None:
        self.account = account
        self.allocator = allocator
        self.broker = broker
        self.snapshot_store = snapshot_store

    def run_schedule(
        self,
        trade_dates: Iterable[str],
        *,
        signal_provider: Callable[[str], list[Signal]],
        decision_price_provider: Callable[[str], dict[str, float]],
        execution_price_provider: Callable[[str], dict],
        timestamp_provider: Callable[[str], str] | None = None,
    ) -> list[SimulationStepResult]:
        results: list[SimulationStepResult] = []

        for trade_date in trade_dates:
            step_result, _ = self.run_day(
                trade_date,
                signal_provider=signal_provider,
                decision_price_provider=decision_price_provider,
                execution_price_provider=execution_price_provider,
                timestamp_provider=timestamp_provider,
            )
            results.append(step_result)

        return results

    def run_day(
        self,
        trade_date: str,
        *,
        signal_provider: Callable[[str], list[Signal]],
        decision_price_provider: Callable[[str], dict[str, float]],
        execution_price_provider: Callable[[str], dict],
        timestamp_provider: Callable[[str], str] | None = None,
        precomputed_targets: list[PortfolioTarget] | None = None,
        precomputed_intents: list[OrderIntent] | None = None,
    ) -> tuple[SimulationStepResult, list[ExecutionResult]]:
        decision_prices = decision_price_provider(trade_date)
        self.account.mark_to_market(decision_prices, as_of=trade_date)

        signals = signal_provider(trade_date)
        current_weights = self._current_weights(decision_prices)
        targets = (
            precomputed_targets
            if precomputed_targets is not None
            else self.allocator.generate_targets(signals, current_weights=current_weights)
        )
        intents = (
            precomputed_intents
            if precomputed_intents is not None
            else self.allocator.generate_rebalance_intents(
                self.account,
                targets,
                prices=decision_prices,
            )
        )

        execution_timestamp = (
            timestamp_provider(trade_date)
            if timestamp_provider is not None
            else f"{trade_date}T09:30:00Z"
        )
        execution_price_payload = execution_price_provider(trade_date)
        execution_results = self.broker.execute_rebalance(
            self.account,
            intents,
            execution_price_payload,
            timestamp=execution_timestamp,
        )

        post_trade_prices = self._execution_prices_to_marks(execution_price_payload)
        if post_trade_prices:
            self.account.mark_to_market(post_trade_prices, as_of=trade_date)

        self.account.increment_holding_days()
        if self.snapshot_store is not None:
            self.snapshot_store.write_account_snapshot(trade_date, self.account)

        return (
            SimulationStepResult(
                trade_date=trade_date,
                signal_count=len(signals),
                target_count=len(targets),
                intent_count=len(intents),
                execution_count=sum(1 for result in execution_results if result.fill is not None),
                nav=self.account.nav,
            ),
            execution_results,
        )

    def _current_weights(self, prices: dict[str, float]) -> dict[str, float]:
        nav = self.account.nav
        if nav <= 0:
            return {}

        weights: dict[str, float] = {}
        for ticker, position in self.account.positions.items():
            reference_price = position.last_price
            if reference_price is None:
                reference_price = prices.get(ticker)
            if reference_price is None or reference_price <= 0:
                continue
            weights[ticker] = (position.quantity * reference_price) / nav
        return weights

    @staticmethod
    def _execution_prices_to_marks(execution_prices: dict) -> dict[str, float]:
        marks: dict[str, float] = {}
        for ticker, value in execution_prices.items():
            if isinstance(value, (int, float)):
                marks[ticker] = float(value)
            elif isinstance(value, dict):
                if value.get("close") is not None:
                    marks[ticker] = float(value["close"])
                elif value.get("open") is not None:
                    marks[ticker] = float(value["open"])
        return marks
