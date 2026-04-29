import os
import tempfile
import unittest
from unittest.mock import patch

from tradingagents.live import ShadowLiveMonitor, ShadowLiveService, YFinanceLiveMarketDataFeed
from tradingagents.signals import EntryTiming, OrderIntent, OrderSide, Signal, SignalRating
from tradingagents.sim import MemoryNotifier
from tradingagents.storage import ShadowStore


class ShadowLiveServiceTests(unittest.TestCase):
    def test_run_cycle_persists_proposals_and_drifts(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            feed = YFinanceLiveMarketDataFeed(
                quote_loader=lambda _symbol: {
                    "lastPrice": 101.0,
                    "open": 100.0,
                    "previousClose": 99.0,
                }
            )
            store = ShadowStore(os.path.join(temp_dir, "shadow.db"))
            notifier = MemoryNotifier()
            service = ShadowLiveService(
                market_data_feed=feed,
                monitor=ShadowLiveMonitor(),
                shadow_store=store,
                notifier=notifier,
            )
            intents = [
                OrderIntent(
                    ticker="NVDA",
                    side=OrderSide.BUY,
                    target_weight=0.1,
                    entry_timing=EntryTiming.NEXT_OPEN,
                    signal=Signal(ticker="NVDA", rating=SignalRating.BUY, confidence=0.9),
                    quantity_hint=5,
                )
            ]

            result, proposals, drifts = service.run_cycle(
                intents=intents,
                tickers=["NVDA"],
                generated_at="2026-03-27T09:00:00Z",
                measured_at="2026-03-27T09:31:00Z",
            )

            self.assertEqual(result.proposal_count, 1)
            self.assertEqual(result.drift_count, 1)
            self.assertEqual(len(proposals), 1)
            self.assertEqual(len(drifts), 1)
            self.assertEqual(len(store.load_proposals()), 1)
            self.assertEqual(len(store.load_drifts()), 1)
            self.assertTrue(any(level == "success" for level, _ in notifier.messages))

    def test_capture_and_measure_can_run_in_two_steps(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            feed = YFinanceLiveMarketDataFeed(
                quote_loader=lambda _symbol: {
                    "lastPrice": 102.0,
                    "open": 100.0,
                    "previousClose": 99.0,
                }
            )
            store = ShadowStore(os.path.join(temp_dir, "shadow.db"))
            service = ShadowLiveService(
                market_data_feed=feed,
                monitor=ShadowLiveMonitor(),
                shadow_store=store,
                notifier=MemoryNotifier(),
            )
            intents = [
                OrderIntent(
                    ticker="NVDA",
                    side=OrderSide.BUY,
                    target_weight=0.1,
                    entry_timing=EntryTiming.NEXT_OPEN,
                    signal=Signal(ticker="NVDA", rating=SignalRating.BUY, confidence=0.9),
                    quantity_hint=5,
                )
            ]

            result, proposals = service.capture_proposals(
                intents=intents,
                tickers=["NVDA"],
                generated_at="2026-03-27T09:00:00Z",
            )
            drifts = service.measure_saved_drifts(
                generated_at="2026-03-27T09:00:00Z",
                tickers=["NVDA"],
                measured_at="2026-03-27T09:31:00Z",
            )

            self.assertEqual(result.proposal_count, 1)
            self.assertEqual(len(proposals), 1)
            self.assertEqual(len(drifts), 1)

    def test_shadow_service_can_emit_sell_proposals_from_risk_forced_exit(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            feed = YFinanceLiveMarketDataFeed(
                quote_loader=lambda _symbol: {
                    "lastPrice": 100.0,
                    "open": 100.0,
                    "previousClose": 99.0,
                }
            )
            store = ShadowStore(os.path.join(temp_dir, "shadow.db"))
            service = ShadowLiveService(
                market_data_feed=feed,
                monitor=ShadowLiveMonitor(),
                shadow_store=store,
                notifier=MemoryNotifier(),
            )
            intents = [
                OrderIntent(
                    ticker="NVDA",
                    side=OrderSide.SELL,
                    target_weight=0.0,
                    entry_timing=EntryTiming.NEXT_OPEN,
                    signal=Signal(ticker="NVDA", rating=SignalRating.SELL, confidence=1.0),
                    quantity_hint=5,
                )
            ]

            result, proposals, _drifts = service.run_cycle(
                intents=intents,
                tickers=["NVDA"],
                generated_at="2026-03-27T09:00:00Z",
                measured_at="2026-03-27T09:31:00Z",
            )

            self.assertEqual(result.proposal_count, 1)
            self.assertEqual(proposals[0].side.value, "SELL")


if __name__ == "__main__":
    unittest.main()
