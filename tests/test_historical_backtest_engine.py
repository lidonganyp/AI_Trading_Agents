import unittest

import pandas as pd

from tradingagents.backtest import HistoricalBacktestEngine
from tradingagents.dataflows import HistoricalDataProvider
from tradingagents.portfolio import AccountState, AllocationConfig, DeterministicAllocator
from tradingagents.signals import Signal, SignalRating
from tradingagents.sim import BrokerConfig, SimulatedBroker, TradingSimulationRunner


def _engine_price_loader(symbol: str, _as_of_date: str) -> pd.DataFrame:
    rows = [
        {"Date": "2026-03-26", "Open": 99.0, "High": 101.0, "Low": 98.0, "Close": 100.0, "Volume": 1000},
        {"Date": "2026-03-27", "Open": 100.0, "High": 102.0, "Low": 99.5, "Close": 101.0, "Volume": 1200},
        {"Date": "2026-03-30", "Open": 102.0, "High": 103.0, "Low": 101.0, "Close": 102.5, "Volume": 1100},
    ]
    if symbol.upper() == "SPY":
        rows = [
            {"Date": "2026-03-26", "Open": 400.0, "High": 402.0, "Low": 399.0, "Close": 401.0, "Volume": 1000},
            {"Date": "2026-03-27", "Open": 401.0, "High": 403.0, "Low": 400.0, "Close": 402.0, "Volume": 1200},
            {"Date": "2026-03-30", "Open": 402.0, "High": 404.0, "Low": 401.0, "Close": 403.0, "Volume": 1100},
        ]
    return pd.DataFrame(rows)


class HistoricalBacktestEngineTests(unittest.TestCase):
    def test_run_dates_uses_historical_provider_for_decision_and_execution_prices(self):
        provider = HistoricalDataProvider(
            config={"data_vendors": {"core_stock_apis": "yfinance", "news_data": "yfinance"}},
            price_loader=_engine_price_loader,
            news_loader=lambda *_args: "{}",
        )
        runner = TradingSimulationRunner(
            AccountState(cash=10_000.0),
            allocator=DeterministicAllocator(
                AllocationConfig(
                    max_positions=5,
                    max_position_weight=0.2,
                    total_long_exposure=0.2,
                    min_confidence=0.5,
                )
            ),
            broker=SimulatedBroker(BrokerConfig(default_slippage_bps=0)),
            snapshot_store=None,
        )
        engine = HistoricalBacktestEngine(provider, runner)

        result = engine.run_dates(
            ["2026-03-27"],
            tickers=["NVDA"],
            signal_provider=lambda _date: [
                Signal(ticker="NVDA", rating=SignalRating.BUY, confidence=0.9, target_weight_hint=0.2)
            ],
            benchmark_ticker="SPY",
        )

        self.assertEqual(len(result.step_results), 1)
        self.assertEqual(result.step_results[0].execution_count, 1)
        self.assertEqual(len(result.benchmark_curve), 1)
        self.assertEqual(result.benchmark_curve[0]["close"], 402.0)


if __name__ == "__main__":
    unittest.main()
