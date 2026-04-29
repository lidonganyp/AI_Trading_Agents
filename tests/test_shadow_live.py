import os
import tempfile
import unittest

from tradingagents.live import ShadowLiveMonitor
from tradingagents.signals import EntryTiming, OrderIntent, OrderSide, Signal, SignalRating
from tradingagents.storage import ShadowStore


class ShadowLiveTests(unittest.TestCase):
    def test_generate_proposals_and_measure_drift(self):
        monitor = ShadowLiveMonitor()
        intents = [
            OrderIntent(
                ticker="NVDA",
                side=OrderSide.BUY,
                target_weight=0.1,
                entry_timing=EntryTiming.NEXT_OPEN,
                signal=Signal(ticker="NVDA", rating=SignalRating.BUY, confidence=0.9),
                quantity_hint=5,
            ),
            OrderIntent(
                ticker="AAPL",
                side=OrderSide.SELL,
                target_weight=0.0,
                entry_timing=EntryTiming.NEXT_OPEN,
                signal=Signal(ticker="AAPL", rating=SignalRating.SELL, confidence=0.8),
                quantity_hint=3,
            ),
        ]

        proposals = monitor.generate_proposals(
            intents,
            {"NVDA": {"open": 100.0}, "AAPL": {"open": 200.0}},
            generated_at="2026-03-27T09:00:00Z",
        )
        drifts = monitor.measure_drift(
            proposals,
            {"NVDA": {"open": 101.0}, "AAPL": {"open": 198.0}},
            measured_at="2026-03-27T09:31:00Z",
        )

        self.assertEqual(len(proposals), 2)
        self.assertEqual(len(drifts), 2)
        self.assertGreater(drifts[0].adverse_drift_bps, 0)
        self.assertGreater(drifts[1].adverse_drift_bps, 0)

    def test_shadow_store_persists_proposals_and_drifts(self):
        monitor = ShadowLiveMonitor()
        intents = [
            OrderIntent(
                ticker="MSFT",
                side=OrderSide.BUY,
                target_weight=0.1,
                entry_timing=EntryTiming.NEXT_OPEN,
                signal=Signal(ticker="MSFT", rating=SignalRating.BUY, confidence=0.9),
                quantity_hint=2,
            )
        ]
        proposals = monitor.generate_proposals(
            intents,
            {"MSFT": {"open": 300.0}},
            generated_at="2026-03-27T09:00:00Z",
        )
        drifts = monitor.measure_drift(
            proposals,
            {"MSFT": {"open": 301.0}},
            measured_at="2026-03-27T09:31:00Z",
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            store = ShadowStore(os.path.join(temp_dir, "shadow.db"))
            store.write_proposals(proposals)
            store.write_drifts(drifts)

            self.assertEqual(len(store.load_proposals()), 1)
            self.assertEqual(len(store.load_drifts()), 1)
            self.assertEqual(store.load_drifts()[0]["generated_at"], "2026-03-27T09:00:00Z")


if __name__ == "__main__":
    unittest.main()
