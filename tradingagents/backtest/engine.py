from __future__ import annotations

from dataclasses import dataclass

from tradingagents.dataflows import HistoricalDataProvider
from tradingagents.signals import Signal
from tradingagents.sim import SimulationStepResult, TradingSimulationRunner


@dataclass(frozen=True)
class BacktestRunResult:
    step_results: list[SimulationStepResult]
    benchmark_curve: list[dict]


class HistoricalBacktestEngine:
    """Backtest runner that sources prices through the point-in-time data provider."""

    def __init__(
        self,
        historical_provider: HistoricalDataProvider,
        runner: TradingSimulationRunner,
    ) -> None:
        self.historical_provider = historical_provider
        self.runner = runner

    def run_dates(
        self,
        trade_dates: list[str],
        *,
        tickers: list[str],
        signal_provider,
        benchmark_ticker: str | None = None,
    ) -> BacktestRunResult:
        def decision_price_provider(trade_date: str) -> dict[str, float]:
            prices: dict[str, float] = {}
            for ticker in tickers:
                bar = self.historical_provider.get_latest_bar_on_or_before(ticker, trade_date)
                prices[ticker.upper()] = float(bar["close"])
            return prices

        def execution_price_provider(trade_date: str) -> dict[str, dict[str, float]]:
            prices: dict[str, dict[str, float]] = {}
            for ticker in tickers:
                bar = self.historical_provider.get_next_bar_after(ticker, trade_date)
                prices[ticker.upper()] = {
                    "open": float(bar["open"]),
                    "close": float(bar["close"]),
                }
            return prices

        results = self.runner.run_schedule(
            trade_dates,
            signal_provider=signal_provider,
            decision_price_provider=decision_price_provider,
            execution_price_provider=execution_price_provider,
            timestamp_provider=lambda trade_date: f"{trade_date}T09:30:00Z",
        )

        benchmark_curve: list[dict] = []
        if benchmark_ticker is not None:
            for trade_date in trade_dates:
                bar = self.historical_provider.get_latest_bar_on_or_before(benchmark_ticker, trade_date)
                benchmark_curve.append(
                    {
                        "snapshot_date": trade_date,
                        "close": float(bar["close"]),
                    }
                )

        return BacktestRunResult(step_results=results, benchmark_curve=benchmark_curve)
