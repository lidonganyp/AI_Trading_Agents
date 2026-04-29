import os
import tempfile
import unittest

from tradingagents.portfolio import AccountState, AllocationConfig, DeterministicAllocator
from tradingagents.signals import Signal, SignalRating
from tradingagents.sim import BrokerConfig, SimulatedBroker, TradingSimulationRunner
from tradingagents.storage import SnapshotStore


class TradingSimulationRunnerTests(unittest.TestCase):
    def test_run_schedule_executes_and_persists_snapshots(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            store = SnapshotStore(os.path.join(temp_dir, "snapshots.db"))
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
                broker=SimulatedBroker(BrokerConfig(default_slippage_bps=0, fee_per_order=0.0)),
                snapshot_store=store,
            )

            signal_map = {
                "2026-03-27": [Signal(ticker="NVDA", rating=SignalRating.BUY, confidence=0.9, target_weight_hint=0.2)],
                "2026-03-28": [Signal(ticker="NVDA", rating=SignalRating.HOLD, confidence=0.7)],
            }
            decision_prices = {
                "2026-03-27": {"NVDA": 100.0},
                "2026-03-28": {"NVDA": 102.0},
            }
            execution_prices = {
                "2026-03-27": {"NVDA": {"open": 100.0, "close": 101.0}},
                "2026-03-28": {"NVDA": {"open": 102.0, "close": 103.0}},
            }

            results = runner.run_schedule(
                ["2026-03-27", "2026-03-28"],
                signal_provider=lambda trade_date: signal_map[trade_date],
                decision_price_provider=lambda trade_date: decision_prices[trade_date],
                execution_price_provider=lambda trade_date: execution_prices[trade_date],
            )

            self.assertEqual(len(results), 2)
            self.assertGreater(results[0].execution_count, 0)
            self.assertGreater(results[1].nav, 0)

            equity_curve = store.load_equity_curve()
            self.assertEqual(len(equity_curve), 2)
            self.assertEqual(equity_curve[0]["snapshot_date"], "2026-03-27")


if __name__ == "__main__":
    unittest.main()
