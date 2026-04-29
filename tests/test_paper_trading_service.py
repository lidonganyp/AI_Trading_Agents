import os
import tempfile
import unittest
from unittest.mock import patch

from tradingagents.portfolio import AccountState, AllocationConfig, DeterministicAllocator
from tradingagents.signals import EntryTiming, OrderIntent, OrderSide, Signal, SignalRating
from tradingagents.sim import (
    BrokerConfig,
    MemoryNotifier,
    PaperTradingConfig,
    PaperTradingService,
    RunStateStore,
    SimulatedBroker,
    TradingSimulationRunner,
)
from tradingagents.storage import SnapshotStore


class PaperTradingServiceTests(unittest.TestCase):
    def _build_service(self, temp_dir: str):
        snapshot_store = SnapshotStore(os.path.join(temp_dir, "snapshots.db"))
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
            snapshot_store=snapshot_store,
        )
        notifier = MemoryNotifier()
        state_store = RunStateStore(os.path.join(temp_dir, "state", "paper_state.json"))
        config = PaperTradingConfig(
            name="demo",
            tickers=["NVDA"],
            starting_cash=10_000.0,
        )
        service = PaperTradingService(
            config,
            runner=runner,
            reports_dir=os.path.join(temp_dir, "reports"),
            state_store=state_store,
            notifier=notifier,
        )
        return service, notifier, state_store

    def test_run_day_writes_report_and_marks_completion(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            service, notifier, state_store = self._build_service(temp_dir)

            result = service.run_day(
                "2026-03-27",
                signal_provider=lambda _date: [
                    Signal(ticker="NVDA", rating=SignalRating.BUY, confidence=0.9, target_weight_hint=0.2)
                ],
                decision_price_provider=lambda _date: {"NVDA": 100.0},
                execution_price_provider=lambda _date: {"NVDA": {"open": 100.0, "close": 101.0}},
            )

            self.assertTrue(result.executed)
            self.assertTrue(os.path.exists(result.report_path))
            self.assertTrue(state_store.has_completed("2026-03-27"))
            self.assertTrue(any(level == "success" for level, _ in notifier.messages))
            self.assertGreater(result.signal_count, 0)
            self.assertGreater(result.target_count, 0)
            self.assertGreater(result.intent_count, 0)
            self.assertGreater(result.execution_count, 0)
            self.assertEqual(len(result.execution_records), result.execution_count)
            self.assertGreater(result.total_executed_notional, 0.0)
            self.assertIn("opening_nav", result.accounting_summary)
            self.assertIn("closing_nav", result.accounting_summary)

    def test_run_day_skips_completed_dates_unless_rerun_is_allowed(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            service, notifier, _state_store = self._build_service(temp_dir)
            kwargs = {
                "signal_provider": lambda _date: [
                    Signal(ticker="NVDA", rating=SignalRating.BUY, confidence=0.9, target_weight_hint=0.2)
                ],
                "decision_price_provider": lambda _date: {"NVDA": 100.0},
                "execution_price_provider": lambda _date: {"NVDA": {"open": 100.0, "close": 101.0}},
            }

            first = service.run_day("2026-03-27", **kwargs)
            second = service.run_day("2026-03-27", **kwargs)

            self.assertTrue(first.executed)
            self.assertFalse(second.executed)
            self.assertEqual(second.skipped_reason, "already_completed")
            self.assertTrue(any(level == "info" and "Skipping" in message for level, message in notifier.messages))

    def test_run_day_marks_failure_and_notifies(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            service, notifier, state_store = self._build_service(temp_dir)

            with self.assertRaises(RuntimeError):
                service.run_day(
                    "2026-03-27",
                    signal_provider=lambda _date: (_ for _ in ()).throw(RuntimeError("boom")),
                    decision_price_provider=lambda _date: {"NVDA": 100.0},
                    execution_price_provider=lambda _date: {"NVDA": {"open": 100.0}},
                )

            state = state_store.load()
            self.assertIn("2026-03-27", state.failed_dates)
            self.assertEqual(state.last_error, "boom")
            self.assertTrue(any(level == "error" for level, _ in notifier.messages))

    def test_run_day_removes_failed_snapshot_and_restores_account(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            service, _notifier, state_store = self._build_service(temp_dir)

            with patch(
                "tradingagents.sim.service.build_daily_report",
                side_effect=RuntimeError("report failed"),
            ):
                with self.assertRaises(RuntimeError):
                    service.run_day(
                        "2026-03-27",
                        signal_provider=lambda _date: [
                            Signal(
                                ticker="NVDA",
                                rating=SignalRating.BUY,
                                confidence=0.9,
                                target_weight_hint=0.2,
                            )
                        ],
                        decision_price_provider=lambda _date: {"NVDA": 100.0},
                        execution_price_provider=lambda _date: {
                            "NVDA": {"open": 100.0, "close": 101.0}
                        },
                    )

            state = state_store.load()
            restored = service.runner.snapshot_store.load_account_state("2026-03-27")
            self.assertIn("2026-03-27", state.failed_dates)
            self.assertIsNone(restored)
            self.assertEqual(service.runner.account.cash, 10_000.0)
            self.assertEqual(service.runner.account.positions, {})

    def test_run_day_honors_precomputed_intents_from_risk_layer(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            service, _notifier, _state_store = self._build_service(temp_dir)
            service.runner.account.apply_fill(
                __import__("tradingagents.portfolio", fromlist=["Fill"]).Fill(
                    ticker="NVDA",
                    side=OrderSide.BUY,
                    quantity=5,
                    price=100.0,
                    timestamp="2026-03-26T09:30:00Z",
                )
            )

            result = service.run_day(
                "2026-03-27",
                signal_provider=lambda _date: [
                    Signal(ticker="NVDA", rating=SignalRating.BUY, confidence=0.9, target_weight_hint=0.2)
                ],
                decision_price_provider=lambda _date: {"NVDA": 90.0},
                execution_price_provider=lambda _date: {"NVDA": {"open": 90.0, "close": 90.0}},
                precomputed_targets=[],
                precomputed_intents=[
                    OrderIntent(
                        ticker="NVDA",
                        side=OrderSide.SELL,
                        target_weight=0.0,
                        entry_timing=EntryTiming.NEXT_OPEN,
                        signal=Signal(
                            ticker="NVDA",
                            rating=SignalRating.SELL,
                            confidence=1.0,
                            thesis="stop_loss",
                        ),
                        quantity_hint=5,
                    )
                ],
            )

            self.assertTrue(result.executed)
            self.assertNotIn("NVDA", service.runner.account.positions)

    def test_run_state_store_accepts_plain_filename_path(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            current = os.getcwd()
            try:
                os.chdir(temp_dir)
                state_store = RunStateStore("paper_state.json")
                state_store.mark_failed("2026-03-27", "boom")
                self.assertTrue(os.path.exists("paper_state.json"))
                self.assertIn("2026-03-27", state_store.load().failed_dates)
            finally:
                os.chdir(current)


if __name__ == "__main__":
    unittest.main()
